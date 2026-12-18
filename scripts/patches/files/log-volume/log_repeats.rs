//! Log lines that say again what the log already says, kept out of the
//! info level (local patch set).
// aurora-local-patch: log-volume-module
//!
//! Some info lines are written for every event of a kind, and an avatar
//! whose attachments start and stop the same short animations a few times a
//! second gives thousands of them an hour, each one true and none of them
//! new. Two rules, one for each kind of line:
//!
//! - an **event** line names what it is about (the animations started and
//!   stopped, the prims that moved). It is written at info when one of
//!   them was not named in the last [`QUIET`], and at debug otherwise. A
//!   line that names nothing (no change) is never written at info;
//! - a **state** line gives values (a measured height). It is written at
//!   info when its text is not the one the site wrote last, and at debug
//!   otherwise.
//!
//! An info line ends with the number of lines held back at debug since the
//! site's last one, so a report shows that there was more. A site that only
//! repeats still writes one line every [`QUIET`]. Nothing but the level of
//! a line depends on this module.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

/// How long a thing stays said: named again sooner, it is a repeat.
pub const QUIET: Duration = Duration::from_secs(300);

/// Things remembered before those not named for [`QUIET`] are forgotten.
const KEEP: usize = 4096;

#[derive(Default)]
struct Site {
    /// When the site last wrote at info.
    told: Option<Instant>,
    /// Lines written at debug since.
    held: u32,
    /// The last text of a state line.
    text: Option<u64>,
}

/// What each site said, and when.
#[derive(Default)]
pub struct Repeats {
    /// (site, list, thing) hashed → when it was last named.
    seen: HashMap<u64, Instant>,
    sites: HashMap<&'static str, Site>,
}

impl Repeats {
    /// An event line of `site` about the things of `lists` (the place in
    /// `lists` counts: an animation stopped is not the same news as that
    /// animation started). `Some(held)` when the line is to be written at
    /// info, with the number of lines held back since the last one; None
    /// for a repeat.
    pub fn news<K: Hash>(&mut self, site: &'static str, lists: &[&[K]], now: Instant) -> Option<u32> {
        let mut named = false;
        let mut fresh = false;
        for (list, things) in lists.iter().enumerate() {
            for thing in *things {
                let mut hash = std::collections::hash_map::DefaultHasher::new();
                (site, list, thing).hash(&mut hash);
                // every naming counts: what keeps coming stays a repeat
                // until it has been away for the whole of QUIET
                let last = self.seen.insert(hash.finish(), now);
                fresh |= last.is_none_or(|at| now.saturating_duration_since(at) >= QUIET);
                named = true;
            }
        }
        if self.seen.len() > KEEP {
            self.seen.retain(|_, at| now.saturating_duration_since(*at) < QUIET);
        }
        let state = self.sites.entry(site).or_default();
        // a site that only repeats says so once a QUIET, with the count
        let due = state.held > 0 && state.told.is_none_or(|at| now.saturating_duration_since(at) >= QUIET);
        if fresh || named && due {
            state.told = Some(now);
            Some(std::mem::take(&mut state.held))
        } else {
            state.held = state.held.saturating_add(1);
            None
        }
    }

    /// A state line of `site`: `Some(held)` when `text` is not what the
    /// site wrote last, None when it is.
    pub fn changed(&mut self, site: &'static str, text: &str) -> Option<u32> {
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        text.hash(&mut hash);
        let text = Some(hash.finish());
        let state = self.sites.entry(site).or_default();
        if state.text == text {
            state.held = state.held.saturating_add(1);
            None
        } else {
            state.text = text;
            Some(std::mem::take(&mut state.held))
        }
    }
}

/// One memory for the process: the sites are in several modules and on
/// several threads (the estimate of the hover height runs on the jobs'
/// pool).
static REPEATS: parking_lot::Mutex<Option<Repeats>> = parking_lot::Mutex::new(None);

/// What an info line says of the lines held back before it.
pub fn held_note(held: u32) -> String {
    if held == 0 {
        String::new()
    } else {
        format!(" (+{held} repeats at debug level)")
    }
}

/// Writes an event line under `target` (the caller's `module_path!()`, so
/// the line keeps its module in the log): at info when it is news, at
/// debug when it repeats. `line` is called only if the level is written.
pub fn write<K: Hash>(target: &str, site: &'static str, lists: &[&[K]], line: impl FnOnce() -> String) {
    let news = REPEATS
        .lock()
        .get_or_insert_with(Repeats::default)
        .news(site, lists, Instant::now());
    match news {
        Some(held) => log::info!(target: target, "{}{}", line(), held_note(held)),
        None => log::debug!(target: target, "{}", line()),
    }
}

/// Writes a state line under `target`: at info when its text changed, at
/// debug when it is the site's last one again.
pub fn write_state(target: &str, site: &'static str, line: String) {
    let changed = REPEATS.lock().get_or_insert_with(Repeats::default).changed(site, &line);
    match changed {
        Some(held) => log::info!(target: target, "{line}{}", held_note(held)),
        None => log::debug!(target: target, "{line}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SITE: &str = "own animations";

    fn secs(s: f32) -> Duration {
        Duration::from_secs_f32(s)
    }

    /// An animation a script starts and stops once a second: its first
    /// start and its first stop are written, the cycles after them are
    /// not, and the next line that is news tells how many were held back.
    #[test]
    fn a_cycle_is_written_once_and_counted() {
        let mut r = Repeats::default();
        let t0 = Instant::now();
        let none: [u32; 0] = [];
        assert_eq!(r.news(SITE, &[&[7u32][..], &none], t0), Some(0), "first start");
        assert_eq!(
            r.news(SITE, &[&none[..], &[7]], t0 + secs(0.05)),
            Some(0),
            "first stop: its own news"
        );
        for cycle in 1..=100 {
            let at = t0 + secs(cycle as f32);
            assert_eq!(r.news(SITE, &[&[7u32][..], &none], at), None, "start {cycle}");
            assert_eq!(r.news(SITE, &[&none[..], &[7]], at + secs(0.05)), None, "stop {cycle}");
        }
        // another animation starts while the first still cycles
        assert_eq!(r.news(SITE, &[&[8u32][..], &none], t0 + secs(101.0)), Some(200));
        // one line with a repeat and a new thing is news as a whole
        assert_eq!(r.news(SITE, &[&[7u32, 9][..], &none], t0 + secs(102.0)), Some(0));
    }

    /// A line that names nothing reports no change: never at info, even
    /// when the site has been silent for long, and counted.
    #[test]
    fn a_line_about_nothing_is_never_news() {
        let mut r = Repeats::default();
        let t0 = Instant::now();
        let none: [u32; 0] = [];
        assert_eq!(r.news(SITE, &[&none[..], &none], t0), None);
        assert_eq!(r.news(SITE, &[&none[..], &none], t0 + QUIET * 3), None);
        assert_eq!(r.news(SITE, &[&[1u32][..]], t0 + QUIET * 3), Some(2));
    }

    /// What was away for the whole of QUIET is news again; what keeps
    /// coming is not, however long it lasts, but the site still writes one
    /// line every QUIET with the count.
    #[test]
    fn quiet_is_counted_from_the_last_naming() {
        let mut r = Repeats::default();
        let t0 = Instant::now();
        assert_eq!(r.news(SITE, &[&[1u32][..]], t0), Some(0));
        assert_eq!(r.news(SITE, &[&[1u32][..]], t0 + QUIET - secs(1.0)), None);
        // away for QUIET after that last naming
        assert_eq!(r.news(SITE, &[&[1u32][..]], t0 + QUIET * 2), Some(1));

        let mut r = Repeats::default();
        let mut written = Vec::new();
        for second in 0..=(QUIET.as_secs() * 3) {
            if let Some(held) = r.news(SITE, &[&[1u32][..]], t0 + Duration::from_secs(second)) {
                written.push((second, held));
            }
        }
        let q = QUIET.as_secs();
        assert_eq!(written, [(0, 0), (q, q as u32 - 1), (q * 2, q as u32 - 1), (q * 3, q as u32 - 1)]);
    }

    /// The site tells apart what shares the things' names.
    #[test]
    fn sites_do_not_share() {
        let mut r = Repeats::default();
        let t0 = Instant::now();
        assert_eq!(r.news(SITE, &[&[5u32][..]], t0), Some(0));
        assert_eq!(r.news(SITE, &[&[5u32][..]], t0), None);
        assert_eq!(r.news("shelter prims changing", &[&[5u32][..]], t0), Some(0), "another site");
    }

    /// The memory is bounded: past KEEP, what was not named for QUIET goes.
    #[test]
    fn old_things_are_forgotten() {
        let mut r = Repeats::default();
        let t0 = Instant::now();
        let old: Vec<u32> = (0..KEEP as u32).collect();
        assert_eq!(r.news(SITE, &[&old[..]], t0), Some(0));
        assert_eq!(r.seen.len(), KEEP);
        assert_eq!(r.news(SITE, &[&[u32::MAX][..]], t0 + QUIET), Some(0));
        assert_eq!(r.seen.len(), 1);
    }

    /// A state line is written when its text changes, a change back
    /// included, and held back while it stays.
    #[test]
    fn a_state_line_is_written_when_it_changes() {
        let mut r = Repeats::default();
        assert_eq!(r.changed("estimate", "raw 0.120 m"), Some(0));
        assert_eq!(r.changed("estimate", "raw 0.120 m"), None);
        assert_eq!(r.changed("estimate", "raw 0.120 m"), None);
        assert_eq!(r.changed("estimate", "raw 0.090 m"), Some(2));
        assert_eq!(r.changed("estimate", "raw 0.120 m"), Some(0), "back to the first value");
        assert_eq!(r.changed("standing model", "raw 0.120 m"), Some(0), "another site");
    }

    /// Two hours of an avatar whose attachment plays one short animation
    /// every second while its stands change every 30 s among five: 14,640
    /// lines before; after, the first line of each and one every QUIET.
    #[test]
    fn two_busy_hours_give_a_few_lines() {
        let mut r = Repeats::default();
        let t0 = Instant::now();
        let none: [u32; 0] = [];
        let (mut lines, mut info, mut held) = (0u32, 0u32, 0u32);
        let mut write = |news: Option<u32>| {
            lines += 1;
            if let Some(h) = news {
                info += 1;
                held += h;
            }
        };
        for second in 0..7200u32 {
            let at = t0 + Duration::from_secs(second as u64);
            write(r.news(SITE, &[&[1000u32][..], &none], at));
            write(r.news(SITE, &[&none[..], &[1000]], at + secs(0.05)));
            if second % 30 == 0 {
                let stand = second / 30 % 5;
                write(r.news(SITE, &[&[stand][..], &[(stand + 4) % 5]], at + secs(0.5)));
            }
        }
        assert_eq!(lines, 14_640);
        // the first of each (the cycle's start and stop, five stands) and
        // one line every QUIET while nothing else is news
        assert!((7..=7 + 7200 / QUIET.as_secs() as u32).contains(&info), "{info}");
        // every line is written or counted, but those after the last written
        let uncounted = lines - info - held;
        assert!(uncounted <= QUIET.as_secs() as u32 * 2 + 10, "{uncounted}");
    }

    #[test]
    fn the_note_tells_how_many_were_held_back() {
        assert_eq!(held_note(0), "");
        assert_eq!(held_note(57), " (+57 repeats at debug level)");
    }
}
