// aurora-local-patch: speaker-faces-board
//! Who has a face tile, and until when. Pure: the clock is the caller's.

use std::time::{Duration, Instant};

use uuid::Uuid;

/// A tile stays this long after its resident stops speaking.
const VOICE_HOLD: Duration = Duration::from_secs(3);
/// And this long after typing stops with no line said.
const TYPING_HOLD: Duration = Duration::from_secs(2);
/// Someone heard this recently is still speaking or typing.
const LIVE: Duration = Duration::from_millis(500);

/// What was heard of a resident.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Heard {
    /// Speaking in voice now.
    Voice,
    /// Typing in nearby chat now.
    Typing,
    /// Said a line of nearby chat, this many characters long.
    Line(usize),
}

/// How long a line of `chars` characters is read: 2 s and 60 ms a character,
/// between 3 and 12 s.
pub fn reading(chars: usize) -> Duration {
    Duration::from_millis((2000 + 60 * chars.min(1000) as u64).clamp(3000, 12_000))
}

struct Slot {
    id: Uuid,
    until: Instant,
    voice_until: Instant,
    live_until: Instant,
}

/// The tiles, the newest last.
#[derive(Default)]
pub struct Board {
    slots: Vec<Slot>,
    /// Added to every hold (Preferences › Chat › Speaker faces, extra time).
    pub extra: Duration,
}

impl Board {
    /// A resident was heard. When all `limit` tiles are taken, the one ending
    /// soonest gives way: a chat tile before a voice one, a voice tile only to
    /// a voice and once its resident has stopped. Someone still typing or
    /// speaking gives way only to a higher rank or a line, so that more
    /// speakers than tiles don't swap them every frame.
    pub fn hear(&mut self, id: Uuid, what: Heard, now: Instant, limit: usize) {
        let ongoing = !matches!(what, Heard::Line(_));
        let voice = what == Heard::Voice;
        let until = now
            + self.extra
            + match what {
                Heard::Voice => VOICE_HOLD,
                Heard::Typing => TYPING_HOLD,
                Heard::Line(chars) => reading(chars),
            };
        let live_until = if ongoing { now + LIVE } else { now };
        if let Some(slot) = self.slots.iter_mut().find(|s| s.id == id) {
            slot.until = slot.until.max(until);
            slot.live_until = live_until;
            if voice {
                slot.voice_until = until;
            }
            return;
        }
        if limit == 0 {
            return;
        }
        if self.slots.len() >= limit {
            let victim = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| {
                    let speaks = s.voice_until > now;
                    let live = s.live_until > now;
                    match (voice, speaks) {
                        (true, false) => true,
                        (false, true) => false,
                        _ => !ongoing || !live,
                    }
                })
                .min_by_key(|(_, s)| (s.voice_until > now, s.until))
                .map(|(i, _)| i);
            let Some(victim) = victim else {
                return;
            };
            self.slots.remove(victim);
        }
        self.slots.push(Slot {
            id,
            until,
            voice_until: if voice { until } else { now },
            live_until,
        });
    }

    /// Drop the tiles whose time is over or whose resident `keep` refuses,
    /// then the soonest ending ones past `limit`.
    pub fn prune(&mut self, now: Instant, limit: usize, keep: impl Fn(&Uuid) -> bool) {
        self.slots.retain(|s| s.until > now && keep(&s.id));
        while self.slots.len() > limit {
            let soonest = self.slots.iter().enumerate().min_by_key(|(_, s)| s.until).map(|(i, _)| i);
            self.slots.remove(soonest.unwrap_or_default());
        }
    }

    pub fn clear(&mut self) {
        self.slots.clear();
    }

    /// Who has a tile, the newest last.
    pub fn ids(&self) -> impl DoubleEndedIterator<Item = Uuid> + '_ {
        self.slots.iter().map(|s| s.id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn who(n: u128) -> Uuid {
        Uuid::from_u128(n)
    }

    fn ids(board: &Board) -> Vec<u128> {
        board.ids().map(|id| id.as_u128()).collect()
    }

    #[test]
    fn a_tile_lasts_the_reading_of_a_line_and_a_hold_after_a_voice() {
        let now = Instant::now();
        let after = |s: f32| now + Duration::from_secs_f32(s);
        let mut board = Board::default();
        board.hear(who(1), Heard::Line(0), now, 3);
        board.hear(who(2), Heard::Line(100), now, 3);
        board.hear(who(3), Heard::Voice, now, 3);
        board.prune(after(2.9), 3, |_| true);
        assert_eq!(ids(&board), [1, 2, 3]);
        board.prune(after(3.1), 3, |_| true);
        assert_eq!(ids(&board), [2]);
        board.prune(after(8.1), 3, |_| true);
        assert!(ids(&board).is_empty());
        assert_eq!(reading(1000), Duration::from_secs(12));
    }

    #[test]
    fn the_soonest_ending_gives_way_and_voice_outranks_chat() {
        let now = Instant::now();
        let mut board = Board::default();
        board.hear(who(1), Heard::Line(100), now, 2);
        board.hear(who(2), Heard::Line(10), now, 2);
        board.hear(who(3), Heard::Line(10), now, 2);
        assert_eq!(ids(&board), [1, 3]);
        board.hear(who(4), Heard::Voice, now, 2);
        board.hear(who(5), Heard::Voice, now, 2);
        assert_eq!(ids(&board), [4, 5]);
        // both still speaking: neither a third voice nor a line takes a tile
        board.hear(who(6), Heard::Voice, now, 2);
        board.hear(who(7), Heard::Line(500), now, 2);
        assert_eq!(ids(&board), [4, 5]);
    }
}
