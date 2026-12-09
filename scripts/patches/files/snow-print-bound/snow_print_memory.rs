//! Aurora Weather: one print for one place. A print pressed again where
//! the same foot, body part or moving linkset already pressed one takes
//! that one's place in the region's list instead of being added to it.
//!
//! The list (`SnowTrails::prints`, 16,384 at most) is drawn whole into the
//! footprints' map, the deepest print kept where they meet. Every press
//! was added to it: a foot going back and forth (a dance step, a swinging
//! leg), a hand tapping the ground, a linkset a script keeps turning or
//! swaying (a tree in the wind) added the same prints at the same places
//! for as long as they moved. The list filled, the real footprints were
//! pushed out of it, and its drawing took the frame.
//!
//! The picture stays the same. A print is pressed exactly as before, and
//! what it replaces is only what it hides for good: a print of the same
//! shape at the same place (`same_place`, within `PLACE_NEAR`) that is no
//! deeper now. Prints fill in as snow falls (env.wgsl `vs_snow_print`: the
//! depth is the weight times exp(-snow fallen since / 240)), each at the
//! same rate, so the older of two is never deeper later if it is not
//! deeper now, and it leaves the list first: the map, which keeps the
//! deepest of them, shows the newer one alone as it showed both. An older
//! print that is still deeper stays (the lighter one pressed over it will
//! outlast it). The only difference is the place: the print removed lay
//! within 8 mm of the one that stands for it (twice `PLACE_NEAR`: both
//! within it of the first print pressed there), its centre, its size, its
//! height and its turn counted together: half a texel of the map at its
//! finest (1.56 cm at a 32 m reach, 3.1 cm at 64 m). The height is part of
//! the place because the shader reads it: where deep snow stands, a body
//! part or a prim presses down to its own underside, and a print is left
//! out more than 0.45 m over what the snow lies on.
//!
//! Each presser remembers its latest prints for this (bounded; they go with
//! the avatar or the linkset). The body parts' own memory
//! (`PartTrail::recent`) and every rule that decides when a print is
//! pressed are untouched.
//!
//! The counts of what was pressed, by what, go to the frame profile once a
//! second (`SnowTrails::report`), with what the renderer drew of it.
// aurora-local-patch: snow-print-bound-memory

use super::SnowTrails;
use glam::Vec2;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use uuid::Uuid;

/// Two prints are at the same place when their centres, sizes, heights and
/// headings differ by this much all told (m, `same_place`): a quarter of
/// the map's texel at its finest.
const PLACE_NEAR: f32 = 0.004;
/// The snow fallen that fills a print to 1/e of its depth (env.wgsl
/// `vs_snow_print`).
const FILLS_IN: f32 = 240.0;
/// The latest prints remembered: a foot's (its soles and their joins), a
/// body part's or a joint's, a moving linkset's (all its prims' together).
/// More than the places of a cycle: a foot swinging half a metre has some
/// 250 for its soles and four times as many for their joins, a tree of
/// fifty prims swaying 10 degrees some 175 a prim. One whose cycle has
/// more keeps adding prints, as before.
const FOOT_RECENT: usize = 2048;
const BODY_RECENT: usize = 256;
const LINKSET_RECENT: usize = 8192;

/// What presses prints: an avatar's foot (0 left, 1 right), one of its body
/// parts (`BODY`'s index), a joint between two (`JOINTS`' index), a moving
/// linkset (its root's id).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) enum Presser {
    Foot(Uuid, u8),
    Part(Uuid, u8),
    Joint(Uuid, u8),
    Linkset(Uuid),
}

impl Presser {
    /// A body part's key (`SnowTrails::parts`'): the parts first, then the
    /// joints, from `parts` on.
    pub(super) fn part(key: (Uuid, u8), parts: usize) -> Presser {
        match usize::from(key.1).checked_sub(parts) {
            Some(joint) => Presser::Joint(key.0, joint as u8),
            None => Presser::Part(key.0, key.1),
        }
    }

    fn remembers(self) -> usize {
        match self {
            Presser::Foot(..) => FOOT_RECENT,
            Presser::Part(..) | Presser::Joint(..) => BODY_RECENT,
            Presser::Linkset(_) => LINKSET_RECENT,
        }
    }
}

/// A print's half width (m), as env.wgsl `snow_trail_stamp` draws it: a
/// sole's (its width over its length 0), an oval's, a drag's capsule
/// (below 0).
fn half_width(print: &[f32; 8]) -> f32 {
    let (length, oval) = (print[3], print[7]);
    if oval == 0.0 { length * 0.42 } else { length * oval.abs() }
}

/// How far apart two prints are (m): their centres, their half lengths,
/// their half widths, their heights, and how far the end of the new one
/// swings out of the other when it is turned (a sole points one way; an
/// oval or a drag is the same turned half round, and a round one however
/// it is turned). Prints of two shapes are never at the same place.
fn apart(print: &[f32; 8], other: &[f32; 8]) -> f32 {
    let shape = |p: &[f32; 8]| p[7].partial_cmp(&0.0);
    if shape(print) != shape(other) || shape(print).is_none() {
        return f32::INFINITY;
    }
    let (along, other_along) = (Vec2::from_angle(print[2]), Vec2::from_angle(other[2]));
    let (wide, other_wide) = (half_width(print), half_width(other));
    let turned = if print[7] == 0.0 {
        print[3] * along.distance(other_along)
    } else {
        (print[3] - wide).abs() * along.perp_dot(other_along).abs()
    };
    Vec2::new(print[0], print[1]).distance(Vec2::new(other[0], other[1]))
        + (print[3] - other[3]).abs()
        + (wide - other_wide).abs()
        + (print[4] - other[4]).abs()
        + turned
}

/// Whether `print` lies where `other` does: its picture on the map is
/// `other`'s within `PLACE_NEAR`.
fn same_place(print: &[f32; 8], other: &[f32; 8]) -> bool {
    // (most are far: the cheap test first)
    (print[0] - other[0]).abs() <= PLACE_NEAR && apart(print, other) <= PLACE_NEAR
}

/// How deep `print` is pressed once `fallen` snow has fallen (0..1), as
/// `vs_snow_print` has it: its weight, filled in by the snow fallen since
/// it was pressed.
fn depth_now(print: &[f32; 8], fallen: f32) -> f32 {
    print[6].clamp(0.0, 1.0) * (-(fallen - print[5]).max(0.0) / FILLS_IN).exp()
}

/// Where `print` is in the region's list, looked for from `hint` down: the
/// list is in the order the prints were pressed (their snow fallen never
/// goes down), prints only leave it, so one is never farther from the
/// list's start than it was. None once it has left (buried, pushed out).
fn find(list: &[[f32; 8]], print: &[f32; 8], hint: usize) -> Option<usize> {
    let mut i = hint.min(list.len().checked_sub(1)?);
    loop {
        if list[i] == *print {
            return Some(i);
        }
        if list[i][5] < print[5] || i == 0 {
            return None;
        }
        i -= 1;
    }
}

/// A print remembered: the first one pressed at its place (the place the
/// later ones are compared with: compared with each other in turn, they
/// could creep away from it), the one that stands there now (never
/// shallower than the one before it), and where that one was in the list at
/// most.
#[derive(Clone, Copy, Debug)]
struct Entry {
    place: [f32; 8],
    print: [f32; 8],
    hint: usize,
}

/// What was pressed since the last report, by what.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Counts {
    feet: u64,
    joins: u64,
    body: u64,
    joints: u64,
    objects: u64,
    /// Prints that left the list because a new one took their place.
    replaced: u64,
    /// The longest print pressed (its half length, m).
    largest: f32,
}

impl Counts {
    fn pressed(&mut self, who: Presser, print: &[f32; 8]) {
        match who {
            Presser::Foot(..) if print[7] < 0.0 => self.joins += 1,
            Presser::Foot(..) => self.feet += 1,
            Presser::Part(..) => self.body += 1,
            Presser::Joint(..) => self.joints += 1,
            Presser::Linkset(_) => self.objects += 1,
        }
        self.largest = self.largest.max(print[3]);
    }
}

/// The pressers' latest prints (`SnowTrails::memory`).
#[derive(Default)]
pub(super) struct Memory {
    recent: HashMap<Presser, VecDeque<Entry>>,
    /// How many of the frame's pressed prints were looked at (`settle`).
    settled: usize,
    /// The list's prints a new one took the place of this frame (their
    /// indices), removed once the frame's prints are all pressed.
    replaced: Vec<usize>,
    counts: Counts,
    /// The renderer's drawings of the map at the last report.
    redraws: u32,
}

impl SnowTrails {
    /// The prints `who` has just pressed (the end of `pressed`, from where
    /// the last call left off): each is added to the list as before, and
    /// takes the place of the prints `who` pressed at the same place that
    /// are no deeper now (`fallen`: the snow fallen so far).
    pub(super) fn settle(&mut self, who: Presser, fallen: f32, pressed: &[[f32; 8]]) {
        let from = self.memory.settled.min(pressed.len());
        self.memory.settled = pressed.len();
        if from == pressed.len() {
            return;
        }
        let list: &[[f32; 8]] = &self.prints;
        let Memory {
            recent, replaced, counts, ..
        } = &mut self.memory;
        let recent = recent.entry(who).or_default();
        for (i, print) in pressed.iter().enumerate().skip(from) {
            counts.pressed(who, print);
            let hint = list.len() + i;
            // the first print remembered at this place that this one hides
            // for good is the one it stands for from now on
            let mut stood = false;
            recent.retain_mut(|e| {
                if !same_place(print, &e.place) || depth_now(&e.print, fallen) > depth_now(print, fallen) {
                    return true;
                }
                // (still pressed this frame, not in the list yet: both stay)
                let Some(at) = find(list, &e.print, e.hint) else {
                    return e.hint >= list.len();
                };
                replaced.push(at);
                counts.replaced += 1;
                if stood {
                    return false;
                }
                stood = true;
                e.print = *print;
                e.hint = hint;
                true
            });
            if !stood {
                if recent.len() >= who.remembers() {
                    recent.pop_front();
                }
                recent.push_back(Entry {
                    place: *print,
                    print: *print,
                    hint,
                });
            }
        }
    }

    /// The frame's prints are all pressed: the list's prints that were
    /// replaced leave it (before the new ones are added), and only the
    /// pressers still watched keep their memory (`feet`, `linksets`: those
    /// seen this frame; an avatar's body with its feet).
    pub(super) fn settled(&mut self, feet: &HashSet<(Uuid, u8)>, linksets: &HashSet<Uuid>) {
        let memory = &mut self.memory;
        memory.settled = 0;
        memory.recent.retain(|who, _| match who {
            Presser::Foot(id, foot) => feet.contains(&(*id, *foot)),
            Presser::Part(id, _) | Presser::Joint(id, _) => feet.contains(&(*id, 0)) || feet.contains(&(*id, 1)),
            Presser::Linkset(id) => linksets.contains(id),
        });
        if memory.replaced.is_empty() {
            return;
        }
        let mut gone = std::mem::take(&mut memory.replaced);
        gone.sort_unstable();
        gone.dedup();
        let (mut at, mut next) = (0, 0);
        Arc::make_mut(&mut self.prints).retain(|_| {
            let leaves = gone.get(next) == Some(&at);
            next += usize::from(leaves);
            at += 1;
            !leaves
        });
    }
}

impl Memory {
    /// The prints are gone (`SnowTrails::clear`): nothing stands anywhere.
    pub(super) fn clear(&mut self) {
        self.recent.clear();
        self.replaced.clear();
    }
}

/// The footprints' line: the list, what was pressed since the last line and
/// by what, the prints a new one took the place of, the longest print, the
/// avatars and moving linksets watched now; then the renderer's side: the
/// prints it draws, the texels of their quads, those the budget left out,
/// and its drawings of the map since the last line.
fn line(list: usize, c: &Counts, avatars: usize, linksets: usize, drawn: &aurora_render::snow_print_budget::Stats, redraws: u32) -> String {
    format!(
        "snow prints: list={list} pressed feet={} joins={} body={} joints={} objects={} replaced={} largest={:.2} \
         watched avatars={avatars} linksets={linksets} | drawn={} texels={} over_budget={} redraws={redraws}",
        c.feet, c.joins, c.body, c.joints, c.objects, c.replaced, c.largest, drawn.drawn, drawn.texels, drawn.over_budget,
    )
}

impl SnowTrails {
    /// The footprints in the log, beside the frame profile's summary of the
    /// same second (AURORA_PROFILE): counts only, no name and no id.
    /// Nothing while no print is kept, pressed or drawn.
    pub fn report(&mut self, drawn: &aurora_render::snow_print_budget::Stats) {
        let redraws = drawn.redraws.wrapping_sub(self.memory.redraws);
        self.memory.redraws = drawn.redraws;
        let counts = std::mem::take(&mut self.memory.counts);
        if self.prints.is_empty() && counts == Counts::default() && drawn.drawn == 0 {
            return;
        }
        let avatars = self.feet.keys().map(|k| k.0).collect::<HashSet<_>>().len();
        log::info!("{}", line(self.prints.len(), &counts, avatars, self.objects.len(), drawn, redraws));
    }
}

#[cfg(test)]
mod tests {
    use super::super::{
        BODY, FOOT_PRESS, Foot, MAX_PRINTS, OBJECT_EVERY, OBJECT_PRESS, PRINT_EVERY, SOLE_WIDTH, drag_join, moved_since, object_print,
    };
    use super::*;
    use glam::{Mat4, Quat, Vec3};

    const AVATAR: Uuid = Uuid::from_u128(7);
    const FOOT: Presser = Presser::Foot(AVATAR, 0);
    const FORWARD: Vec2 = Vec2::new(0.13, 0.0);

    /// A region's prints with the patch, and every print pressed (what the
    /// list was before, while it holds them all).
    #[derive(Default)]
    struct Region {
        trails: SnowTrails,
        pressed: Vec<[f32; 8]>,
    }

    impl Region {
        /// One frame: `prints` pressed by `who`, then the frame's end as
        /// `SnowTrails::press` has it (the replaced prints leave, the new
        /// ones are added, the oldest dropped past `MAX_PRINTS`).
        fn frame(&mut self, who: Presser, fallen: f32, prints: &[[f32; 8]]) {
            self.trails.settle(who, fallen, prints);
            let feet = HashSet::from([(AVATAR, 0), (AVATAR, 1)]);
            let linksets = self.trails.memory.recent.keys().filter_map(|w| match w {
                Presser::Linkset(id) => Some(*id),
                _ => None,
            });
            self.trails.settled(&feet, &linksets.collect());
            let list = Arc::make_mut(&mut self.trails.prints);
            list.extend(prints);
            if list.len() > MAX_PRINTS {
                let extra = list.len() - MAX_PRINTS;
                list.drain(..extra);
            }
            self.pressed.extend(prints);
        }

        fn list(&self) -> &[[f32; 8]] {
            &self.trails.prints
        }

        /// The picture is kept: every print ever pressed is in the list, or
        /// one of its shape lies within twice `PLACE_NEAR` of it there, at
        /// least as deep now, pressed after it.
        fn shows_all(&self, fallen: f32) {
            for (n, was) in self.pressed.iter().enumerate() {
                let stands = self.list().iter().any(|p| {
                    p == was
                        || (apart(p, was) <= 2.0 * PLACE_NEAR + 1e-5 && depth_now(p, fallen) >= depth_now(was, fallen) && p[5] >= was[5])
                });
                assert!(stands, "print {n} {was:?} is hidden by none of {}", self.list().len());
            }
        }
    }

    fn new_foot() -> Foot {
        Foot {
            time: 0.0,
            low: 0.0,
            over: 0.0,
            grounded: false,
            at: Vec3::ZERO,
            last_print: None,
            dragging: false,
            ray: None,
        }
    }

    /// What a foot down at `at`, pressing `weight`, presses this frame: the
    /// rule of `SnowTrails::press`, which the patch leaves as it is,
    /// repeated here to make a test's prints.
    fn foot_down(foot: &mut Foot, at: Vec3, weight: f32, fallen: f32) -> Vec<[f32; 8]> {
        let mut pressed = Vec::new();
        if foot
            .last_print
            .is_none_or(|(l, w)| l.distance(at.truncate()) > PRINT_EVERY || weight > w + 0.1)
        {
            let half_length = sole_length();
            if foot.dragging
                && let Some((l, w)) = foot.last_print
                && let Some(join) = drag_join(l, at.truncate(), half_length * SOLE_WIDTH, weight.min(w), at.z, fallen)
            {
                pressed.push(join);
            }
            foot.last_print = Some((at.truncate(), weight));
            foot.dragging = true;
            pressed.push([at.x, at.y, FORWARD.y.atan2(FORWARD.x), half_length, at.z, fallen, weight, 0.0]);
        }
        pressed
    }

    /// A foot down along `way` (x, how hard, the snow fallen), a frame each.
    fn walked(way: impl IntoIterator<Item = (f32, f32, f32)>) -> Region {
        let (mut region, mut foot) = (Region::default(), new_foot());
        for (x, weight, fallen) in way {
            let prints = foot_down(&mut foot, Vec3::new(x, 7.0, 20.0), weight, fallen);
            region.frame(FOOT, fallen, &prints);
        }
        region
    }

    /// A sole's half length, as `foot_down` has it.
    fn sole_length() -> f32 {
        (FORWARD.length() * 1.1).clamp(0.08, 0.2)
    }

    fn sole(x: f32, weight: f32, fallen: f32) -> [f32; 8] {
        [x, 7.0, 0.0, sole_length(), 20.0, fallen, weight, 0.0]
    }

    #[test]
    fn the_same_place_is_within_4_mm_all_told() {
        let print = sole(1.0, 0.8, 0.0);
        assert!(same_place(&print, &print));
        // (how hard and when it was pressed are not its place)
        assert!(same_place(&print, &sole(1.0, 0.3, 50.0)));
        assert!(same_place(&print, &sole(1.003, 0.8, 0.0)));
        assert!(!same_place(&print, &sole(1.005, 0.8, 0.0)), "5 mm on");
        let moved = |i: usize, by: f32| {
            let mut p = print;
            p[i] += by;
            p
        };
        assert!(same_place(&print, &moved(1, 0.003)) && !same_place(&print, &moved(1, 0.005)));
        assert!(!same_place(&print, &moved(3, 0.004)), "longer, and wider with it");
        assert!(
            same_place(&print, &moved(4, 0.003)) && !same_place(&print, &moved(4, 0.005)),
            "higher"
        );
        // 1.5 mm on and 1.5 mm up: 3 mm all told
        assert!(same_place(&print, &moved(4, 0.0015).map(|v| if v == 1.0 { 1.0015 } else { v })));
        assert!((apart(&print, &moved(0, 0.003)) - 0.003).abs() < 1e-6);
        // a sole turned: its end 14 cm out moves; turned right round it
        // points the other way
        assert!(same_place(&print, &moved(2, 0.02)) && !same_place(&print, &moved(2, 0.04)));
        assert!(!same_place(&print, &moved(2, std::f32::consts::PI)));
        // an oval turned half round is the same, a round one however turned
        let oval = [1.0, 7.0, 0.3, 0.5, 20.0, 0.0, 0.5, 0.4];
        let turned = |by: f32, width: f32| [1.0, 7.0, 0.3 + by, 0.5, 20.0, 0.0, 0.5, width];
        assert!(same_place(&oval, &turned(std::f32::consts::PI, 0.4)));
        assert!(same_place(&oval, &turned(0.01, 0.4)) && !same_place(&oval, &turned(0.05, 0.4)));
        assert!(same_place(&turned(0.0, 1.0), &turned(1.0, 1.0)));
        // a sole, a drag and an oval are three shapes
        assert!(!same_place(&oval, &turned(0.0, -0.4)) && !same_place(&turned(0.0, -0.4), &oval));
        assert!(!same_place(&print, &[1.0, 7.0, 0.0, sole_length(), 20.0, 0.0, 0.8, 0.42]));
        // not a number: nowhere
        assert!(!same_place(&moved(0, f32::NAN), &print) && !same_place(&print, &moved(7, f32::NAN)));
    }

    #[test]
    fn a_print_fills_in_as_the_shader_has_it() {
        let wgsl: String = include_str!("../../../aurora-render/src/shaders/env.wgsl")
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        for line in [
            "out.depth = exp(-max(frame.snow_trail.w - b.y, 0.0) / 240.0) * clamp(b.z, 0.0, 1.0);",
            "let b = dot(d, vec2<f32>(-along.y, along.x)) / max(stamp.w * select(0.42, abs(oval), oval != 0.0), 0.03);",
            "let half_wide = max(stamp.w * -oval, 0.03);",
        ] {
            assert!(wgsl.contains(line), "env.wgsl no longer has: {line}");
        }
        let print = sole(1.0, 0.8, 100.0);
        assert_eq!(depth_now(&print, 100.0), 0.8);
        assert_eq!(depth_now(&print, 90.0), 0.8, "the clock went back");
        assert!((depth_now(&print, 340.0) - 0.8 / std::f32::consts::E).abs() < 1e-6);
        assert!((half_width(&print) - 0.06).abs() < 1e-3);
        assert!((half_width(&[0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.5, -0.4]) - 0.2).abs() < 1e-6);
    }

    #[test]
    fn a_print_takes_the_place_of_those_no_deeper_there() {
        let mut region = Region::default();
        // pressed again at once, as hard: one print, the second
        region.frame(FOOT, 0.0, &[sole(1.0, 0.8, 0.0)]);
        region.frame(FOOT, 0.0, &[sole(1.001, 0.8, 0.0)]);
        assert_eq!(region.list(), [sole(1.001, 0.8, 0.0)]);
        // harder: it replaces the lighter one
        region.frame(FOOT, 0.0, &[sole(2.0, 0.3, 0.0)]);
        region.frame(FOOT, 0.0, &[sole(2.0, 0.6, 0.0)]);
        assert_eq!(region.list(), [sole(1.001, 0.8, 0.0), sole(2.0, 0.6, 0.0)]);
        // lighter than what lies there: both stay (the deep one shows now,
        // the light one will outlast it)
        region.frame(FOOT, 0.0, &[sole(2.0, 0.4, 0.0)]);
        assert_eq!(region.list().len(), 3);
        // after 100 s of snow the first is filled in to 0.53: pressed again
        // as hard as at first, the fresh print stands alone, at its depth
        region.frame(FOOT, 100.0, &[sole(1.0, 0.8, 100.0)]);
        assert_eq!(
            region.list(),
            [sole(2.0, 0.6, 0.0), sole(2.0, 0.4, 0.0), sole(1.0, 0.8, 100.0)],
            "in the order they were pressed"
        );
        // and a light print now hides the two of 100 s ago that have
        // filled in under it (0.6 is 0.40 deep now, 0.4 is 0.26)
        region.frame(FOOT, 100.0, &[sole(2.0, 0.41, 100.0)]);
        assert_eq!(region.list(), [sole(1.0, 0.8, 100.0), sole(2.0, 0.41, 100.0)]);
        // 5 mm away: another place
        region.frame(FOOT, 100.0, &[sole(1.005, 0.8, 100.0)]);
        assert_eq!(region.list().len(), 3);
        // another presser's print at the same place is not this one's
        region.frame(Presser::Foot(AVATAR, 1), 100.0, &[sole(1.0, 0.8, 100.0)]);
        assert_eq!(region.list().len(), 4);
        assert_eq!(region.trails.memory.counts.replaced, 5);
        assert_eq!(region.trails.memory.counts.feet, 9);
        region.shows_all(100.0);
    }

    #[test]
    fn the_prints_of_a_place_do_not_creep_away_from_it() {
        // pressed 3 mm farther each time: each within 4 mm of the last, but
        // only the first two within 4 mm of the first
        let mut region = Region::default();
        for i in 0..10 {
            region.frame(FOOT, 0.0, &[sole(1.0 + i as f32 * 0.003, 0.8, 0.0)]);
        }
        // one stands for those within 4 mm of the place it started; the
        // next one starts another place
        assert_eq!(region.list().len(), 5);
        region.shows_all(0.0);
    }

    #[test]
    fn a_foot_going_back_and_forth_keeps_a_fixed_number_of_prints() {
        // 10 cm back and forth, down all along, the same places every 30
        // frames: 1000 frames
        let swing = |frames: usize, snowing: f32| {
            (0..frames).map(move |f| {
                let t = (f % 30) as f32 / 30.0 * std::f32::consts::TAU;
                (5.0 + 0.05 * (1.0 - t.cos()), FOOT_PRESS, f as f32 / 60.0 * snowing)
            })
        };
        let region = walked(swing(1000, 0.0));
        let once = walked(swing(31, 0.0)).list().len();
        assert!((4..=10).contains(&once), "{once}");
        assert_eq!(region.list().len(), once, "what one swing presses");
        assert!(region.pressed.len() > 30 * once, "before: {} prints", region.pressed.len());
        region.shows_all(0.0);
        // in falling snow each swing presses fresh prints over the ones
        // filling in: still one swing's prints, the freshest
        let snowy = walked(swing(1000, 1.0));
        assert_eq!(snowy.list().len(), once);
        // (but for the swing's first prints, where the foot started from
        // and never stepped again)
        let last = |p: &&[f32; 8]| p[5] > (1000.0 - 31.0) / 60.0;
        let first = |p: &&[f32; 8]| p[5] < 31.0 / 60.0;
        assert!(snowy.list().iter().all(|p| last(&p) || first(&p)));
        assert!(snowy.list().iter().filter(last).count() >= once - 3);
        snowy.shows_all(1000.0 / 60.0);
        assert_eq!(snowy.trails.memory.counts.replaced as usize, snowy.pressed.len() - once);
        // a swing that never comes back to quite the same places (its
        // period is no whole number of frames): bounded by the places 4 mm
        // apart along its way, the same after 3,000 frames as after 12,000
        let loose = |frames: usize| walked((0..frames).map(|f| (5.0 + 0.05 * (1.0 - (f as f32 * 0.21).cos()), FOOT_PRESS, 0.0)));
        let (soon, late) = (loose(3000), loose(12000));
        assert!(late.pressed.len() > 3000, "{}", late.pressed.len());
        assert!(late.list().len() < 400, "{}", late.list().len());
        assert!(
            late.list().len() <= soon.list().len() + 40,
            "{} {}",
            soon.list().len(),
            late.list().len()
        );
        late.shows_all(0.0);
    }

    #[test]
    fn a_straight_walk_presses_as_before() {
        // a foot sliding 2.6 m at 1.3 cm a frame: one print each time it
        // has moved more than 4 cm (every 4th frame), each joined to the last
        let region = walked((0..=200).map(|f| (10.0 + f as f32 * 0.013, FOOT_PRESS, f as f32 * 0.01)));
        assert_eq!(region.pressed.len(), 101, "51 prints and the 50 joins between them");
        assert_eq!(region.list(), region.pressed, "the list as it was before");
        assert_eq!(region.trails.memory.counts.replaced, 0);
        assert_eq!((region.trails.memory.counts.feet, region.trails.memory.counts.joins), (51, 50));
        // steps: set down scuffing, then pressing harder and harder a
        // centimetre or two on, every 60 cm
        let steps = (0..50).flat_map(|s| {
            let x = 10.0 + s as f32 * 0.6;
            [
                (x - 0.06, 0.35, 0.0),
                (x - 0.02, 0.55, 0.0),
                (x, FOOT_PRESS, 0.0),
                (x + 0.05, FOOT_PRESS, 0.0),
            ]
        });
        let region = walked(steps);
        assert_eq!(region.list(), region.pressed);
        assert_eq!(region.trails.memory.counts.replaced, 0);
        // and a foot remembers no more than its latest prints
        let long = walked((0..4000).map(|f| (f as f32 * 0.05, FOOT_PRESS, 0.0)));
        assert_eq!(long.trails.memory.recent[&FOOT].len(), FOOT_RECENT);
        assert_eq!(long.list(), long.pressed);
    }

    #[test]
    fn a_foot_set_down_harder_where_it_stands_keeps_the_hardest() {
        // a foot coming down on one spot: scuffing, then harder each frame
        let region = walked([(3.0, 0.32, 0.0), (3.0, 0.5, 0.0), (3.0, 0.65, 0.0), (3.0, FOOT_PRESS, 0.0)]);
        assert_eq!(region.pressed.len(), 4);
        assert_eq!(region.list(), [sole(3.0, FOOT_PRESS, 0.0)], "the others lie under it");
        region.shows_all(0.0);
    }

    /// A linkset's prims (their place on it and their half sizes), with its
    /// root at `at` turned `turn` about the vertical: each one's print on
    /// level ground at height 0, as `SnowTrails::press` makes them.
    fn prints(prims: &[(Vec3, Vec3)], at: Vec2, turn: f32, fallen: f32) -> Vec<[f32; 8]> {
        let rot = Quat::from_rotation_z(turn);
        let made: Vec<[f32; 8]> = prims
            .iter()
            .filter_map(|(local, half)| {
                let m = Mat4::from_scale_rotation_translation(*half, rot, at.extend(0.0) + rot * *local);
                object_print(m, 0.0, fallen)
            })
            .collect();
        assert_eq!(made.len(), prims.len());
        assert!(made.iter().all(|p| (p[6] - OBJECT_PRESS).abs() < 1e-4), "resting on the ground");
        made
    }

    const LINKSET: Uuid = Uuid::from_u128(9);

    /// The linkset looked at each time it has moved `OBJECT_EVERY` since
    /// the last look, as `SnowTrails::press` does, over `frames` frames of
    /// `pose` (its root's place and turn).
    fn looked(prims: &[(Vec3, Vec3)], frames: usize, pose: impl Fn(usize) -> (Vec2, f32)) -> (Region, usize) {
        let mut region = Region::default();
        let mut last: Option<(Vec2, Quat)> = None;
        let mut looks = 0;
        for f in 0..frames {
            let (at, turn) = pose(f);
            let now = (at, Quat::from_rotation_z(turn));
            if last.is_some_and(|l| moved_since(l, now, prims.len() > 1) <= OBJECT_EVERY) {
                continue;
            }
            last = Some(now);
            looks += 1;
            // (each prim's print settled as it is pressed)
            let made = prints(prims, at, turn, 0.0);
            for n in 1..=made.len() {
                region.trails.settle(Presser::Linkset(LINKSET), 0.0, &made[..n]);
            }
            region.frame(Presser::Linkset(LINKSET), 0.0, &made);
        }
        (region, looks)
    }

    /// A tree: a trunk at its root, a ground cover 3 m across off to one
    /// side, a root plate 1 m long 2 m out.
    fn tree() -> Vec<(Vec3, Vec3)> {
        vec![
            (Vec3::new(0.0, 0.0, 0.3), Vec3::splat(0.3)),
            (Vec3::new(0.6, 0.0, 0.1), Vec3::new(1.5, 1.5, 0.1)),
            (Vec3::new(2.0, 0.0, 0.1), Vec3::new(0.5, 0.2, 0.1)),
        ]
    }

    #[test]
    fn a_linkset_stepped_round_keeps_one_print_a_prim_at_each_step() {
        // a script turns it a 40th of a turn at a time (llSetRot on a
        // timer): the same 40 poses, 1000 looks
        let at = Vec2::new(50.0, 60.0);
        let step = |f: usize| (at, (f % 40) as f32 * std::f32::consts::TAU / 40.0);
        let (region, looks) = looked(&tree(), 1000, step);
        assert_eq!(looks, 1000);
        // the trunk turns where it stands: one print; the two others one
        // at each step
        assert_eq!(region.list().len(), 1 + 40 + 40);
        assert_eq!(region.pressed.len(), 3 * 1000, "before: every prim at every look");
        region.shows_all(0.0);
        assert_eq!(region.trails.memory.counts.objects, 3000);
        assert_eq!(region.trails.memory.counts.replaced, 3000 - 81);
    }

    #[test]
    fn a_linkset_swaying_keeps_the_places_of_its_swing() {
        // the tree swayed 10 degrees each way, smoothly, a swing every 61.7
        // frames: looked at twice a swing (each time it has turned 0.15 rad
        // since the last look), never at quite the same turn
        let at = Vec2::new(30.0, 40.0);
        let sway = |frames: usize| {
            looked(&tree(), frames, |f| {
                (at, 10f32.to_radians() * (f as f32 / 61.7 * std::f32::consts::TAU).sin())
            })
        };
        let (region, looks) = sway(62 * 1000);
        assert!(looks > 2000, "{looks}");
        assert_eq!(region.pressed.len(), 3 * looks);
        // the trunk: one print. The others: the places 4 mm apart along
        // their arcs near the turns it is looked at (not the whole list)
        let trunk = region.list().iter().filter(|p| (p[3] - 0.3).abs() < 1e-3).count();
        assert_eq!(trunk, 1);
        assert!(region.list().len() < 400, "{}", region.list().len());
        let (soon, _) = sway(62 * 300);
        assert!(
            region.list().len() <= soon.list().len() + 30,
            "{} {}",
            soon.list().len(),
            region.list().len()
        );
        region.shows_all(0.0);
    }

    #[test]
    fn a_vehicle_driving_on_leaves_its_whole_track() {
        // four wheels and a pad under its middle, 100 m along x then most
        // of a ring, looked at every 20 cm: every print stays
        let wheel = Vec3::new(0.3, 0.12, 0.3);
        let cart = [
            (Vec3::new(1.4, 0.8, 0.3), wheel),
            (Vec3::new(1.4, -0.8, 0.3), wheel),
            (Vec3::new(-1.4, 0.8, 0.3), wheel),
            (Vec3::new(-1.4, -0.8, 0.3), wheel),
            (Vec3::new(0.0, 0.0, 0.25), Vec3::splat(0.25)),
        ];
        let drive = |f: usize| {
            let s = f as f32 * 0.2;
            if f < 500 {
                (Vec2::new(5.0 + s, 9.0), 0.0)
            } else {
                let turn = (s - 100.0) / 8.0;
                (Vec2::new(105.0 + 8.0 * turn.sin(), 17.0 - 8.0 * turn.cos()), turn)
            }
        };
        let (region, looks) = looked(&cart, 700, drive);
        assert_eq!(looks, 700);
        // (the rear wheels roll in the front wheels' prints 2.8 m back, 14
        // looks: where one lands within 4 mm of a front wheel's, it takes
        // its place, as hard and fresher; nothing of the track is lost)
        region.shows_all(0.0);
        assert!(region.list().len() >= 3 * 700, "{}", region.list().len());
        assert_eq!(region.list().len() + region.trails.memory.counts.replaced as usize, 5 * 700);
        // a ball rolling: nothing replaced
        let ball = [(Vec3::new(0.0, 0.0, 0.2), Vec3::splat(0.2))];
        let (region, _) = looked(&ball, 500, |f| (Vec2::new(5.0 + f as f32 * 0.2, 9.0), 0.0));
        assert_eq!(region.list(), region.pressed);
    }

    #[test]
    fn a_print_that_left_the_list_is_replaced_by_nothing() {
        let mut region = Region::default();
        region.frame(FOOT, 0.0, &[sole(1.0, 0.8, 0.0), sole(2.0, 0.8, 0.0)]);
        // buried, or pushed out by newer ones (`SnowTrails::press`)
        Arc::make_mut(&mut region.trails.prints).remove(0);
        region.frame(FOOT, 0.0, &[sole(1.0, 0.8, 0.0)]);
        assert_eq!(region.list(), [sole(2.0, 0.8, 0.0), sole(1.0, 0.8, 0.0)]);
        assert_eq!(region.trails.memory.counts.replaced, 0);
        // and found again where it moved to in the list
        region.frame(FOOT, 0.0, &[sole(2.0, 0.8, 0.0)]);
        assert_eq!(region.list(), [sole(1.0, 0.8, 0.0), sole(2.0, 0.8, 0.0)]);
        // two prints pressed at one place in the same frame: both are
        // added (the first is not in the list yet), the next press there
        // replaces them
        region.frame(FOOT, 0.0, &[sole(4.0, 0.8, 0.0), sole(4.0, 0.8, 0.0)]);
        assert_eq!(region.list().len(), 4);
        region.frame(FOOT, 0.0, &[sole(4.0, 0.8, 0.0)]);
        assert_eq!(region.list().len(), 3);
        // the list where prints are looked for: from the hint down, not
        // past older prints
        let list = [sole(1.0, 0.8, 0.0), sole(2.0, 0.8, 5.0), sole(3.0, 0.8, 5.0), sole(4.0, 0.8, 9.0)];
        assert_eq!(find(&list, &list[2], 2), Some(2));
        assert_eq!(find(&list, &list[1], 99), Some(1), "from the end when the hint is past it");
        assert_eq!(find(&list, &list[2], 1), None, "never farther from the start than it was");
        assert_eq!(find(&list, &sole(9.0, 0.8, 5.0), 3), None);
        assert_eq!(find(&[], &list[0], 0), None);
    }

    #[test]
    fn the_memories_are_bounded_and_go_with_what_they_follow() {
        let mut trails = SnowTrails::default();
        let (walker, gone) = (Uuid::from_u128(1), Uuid::from_u128(2));
        let (cart, ball) = (Uuid::from_u128(5), Uuid::from_u128(6));
        let oval = |x: f32| [x, 0.0, 0.0, 0.3, 0.0, 0.0, 0.5, 1.0];
        let mut pressed = vec![sole(0.0, 0.8, 0.0)];
        trails.settle(Presser::Foot(walker, 0), 0.0, &pressed);
        pressed.push(oval(1.0));
        trails.settle(Presser::part((walker, 3), BODY.len()), 0.0, &pressed);
        pressed.push(oval(2.0));
        trails.settle(Presser::part((walker, BODY.len() as u8 + 2), BODY.len()), 0.0, &pressed);
        pressed.push(sole(9.0, 0.8, 0.0));
        trails.settle(Presser::Foot(gone, 1), 0.0, &pressed);
        pressed.push(oval(3.0));
        trails.settle(Presser::part((gone, 0), BODY.len()), 0.0, &pressed);
        pressed.extend((0..9000).map(|i| oval(10.0 + i as f32)));
        trails.settle(Presser::Linkset(cart), 0.0, &pressed);
        pressed.push(oval(5.0));
        trails.settle(Presser::Linkset(ball), 0.0, &pressed);
        let c = trails.memory.counts;
        assert_eq!((c.feet, c.body, c.joints, c.objects), (2, 2, 1, 9001));
        assert_eq!(trails.memory.recent[&Presser::Linkset(cart)].len(), LINKSET_RECENT);
        assert!(trails.memory.recent.contains_key(&Presser::Joint(walker, 2)));
        // the second avatar left, the ball came to rest or was deleted: a
        // body's memory goes with its avatar's feet
        trails.settled(&HashSet::from([(walker, 0)]), &HashSet::from([cart]));
        let mut kept: Vec<Presser> = trails.memory.recent.keys().copied().collect();
        kept.sort_by_key(|w| format!("{w:?}"));
        assert_eq!(
            kept,
            [
                Presser::Foot(walker, 0),
                Presser::Joint(walker, 2),
                Presser::Linkset(cart),
                Presser::Part(walker, 3)
            ]
        );
        // the next frame's prints are looked at from its first
        assert_eq!(trails.memory.settled, 0);
        // the prints cleared: nothing stands anywhere
        trails.memory.clear();
        assert!(trails.memory.recent.is_empty());
    }

    #[test]
    fn the_line_tells_what_pressed_and_what_was_drawn() {
        let mut region = Region::default();
        let oval = |x: f32, half: f32| [x, 0.0, 0.0, half, 0.0, 0.0, 0.5, 1.0];
        region.frame(FOOT, 0.0, &[[1.0, 7.0, 0.0, 0.09, 20.0, 0.0, 0.8, -0.7], sole(1.0, 0.8, 0.0)]);
        region.frame(Presser::Part(AVATAR, 0), 0.0, &[oval(0.0, 0.25), oval(1.0, 0.25), oval(2.0, 0.25)]);
        region.frame(Presser::Joint(AVATAR, 0), 0.0, &[oval(0.0, 0.1), oval(1.0, 0.1)]);
        region.frame(Presser::Linkset(LINKSET), 0.0, &[oval(5.0, 1.5)]);
        region.frame(Presser::Linkset(LINKSET), 0.0, &[oval(5.0, 1.5)]);
        let drawn = aurora_render::snow_print_budget::Stats {
            stored: 8,
            drawn: 8,
            texels: 381_156,
            over_budget: 0,
            redraws: 0,
        };
        assert_eq!(
            line(region.list().len(), &region.trails.memory.counts, 2, 1, &drawn, 2),
            "snow prints: list=8 pressed feet=1 joins=1 body=3 joints=2 objects=2 replaced=1 largest=1.50 \
             watched avatars=2 linksets=1 | drawn=8 texels=381156 over_budget=0 redraws=2"
        );
        // a report takes the counts and the drawings since the last one
        region
            .trails
            .report(&aurora_render::snow_print_budget::Stats { redraws: 7, ..drawn });
        assert_eq!(region.trails.memory.counts, Counts::default());
        assert_eq!(region.trails.memory.redraws, 7);
    }
}
