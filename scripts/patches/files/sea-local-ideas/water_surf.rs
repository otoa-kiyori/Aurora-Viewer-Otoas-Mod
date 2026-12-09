//! Bodies kept on top of the sea, with their own weight (local patch set).
//!
//! With the saved switch `water_effects.ocean_ride` on, an avatar at the
//! surface (swimming, floating, walking on the water) and a floating object
//! are drawn where the higher of two things puts them: the water under them,
//! or their own free flight. So a body is never under the surface; a wave
//! that rises and then gives way faster than gravity leaves it in the air,
//! on the arc its speed gives it, and it comes down on the water without a
//! bounce. A steep face also carries an avatar the way it faces, a little,
//! and lets it come back. Drawing only: the simulator's position is not
//! touched and nothing is sent.
// aurora-local-patch: sea-local-ideas-surf-file

use glam::{Vec2, Vec3};
use std::collections::HashMap;
use uuid::Uuid;

/// Gravity (m/s²).
const G: f32 = 9.81;
/// The most a body flies over the water under it (m): the drawn body stays
/// within reach of its camera and its name, and one bad reading of the sea
/// cannot fling it out of sight.
pub const AIR_MAX: f32 = 8.0;
/// The most the sea moves a drawn body up or down (m): above the highest
/// sea the hand can ask for.
pub const HEAVE_MOST: f32 = 30.0;
/// A face steeper than this carries an avatar (rise over run; 19°).
pub const STEEP: f32 = 0.35;
/// How fast it carries, per unit of slope past `STEEP` (m/s), and at most.
const PUSH_GAIN: f32 = 4.0;
const PUSH_SPEED: f32 = 3.0;
/// The furthest a face carries the drawn avatar from where the simulator
/// has it (m), and how long it takes to come back (s).
pub const PUSH_MAX: f32 = 2.5;
const PUSH_BACK: f32 = 2.0;
/// How long a body takes to take up the sea, or to leave it (s).
const TAKE: f32 = 0.3;
/// A place this far from the last one is another place (m): a teleport.
const JUMP: f32 = 3.0;
/// No water moves a body faster than this (m/s): a jump in a reading of
/// the sea is not a throw.
const SPEED_MOST: f32 = 30.0;

/// One body on the sea. Heights are over the still water level (m).
#[derive(Debug, Clone, Copy)]
struct Body {
    /// Where it is drawn, and how fast it goes up (m/s).
    z: f32,
    vz: f32,
    /// The water under it when last seen, and how fast it rose then.
    water: f32,
    rise: f32,
    /// How far the faces have carried it (m).
    push: Vec2,
    /// How much of all this it has taken up (0..1).
    share: f32,
    region: u64,
    place: Vec3,
    seen: f32,
    /// Whether it was at the surface when last seen.
    afloat: bool,
}

/// Where the next step draws a body that was at `z` going up at `vz`, `dt`
/// later, over water now at `surface` that went up at `rise`: the higher of
/// the water and its free flight, no further over the water than `AIR_MAX`;
/// and its new speed.
pub fn settle(z: f32, vz: f32, surface: f32, rise: f32, dt: f32) -> (f32, f32) {
    // (the speed first, then the place: with the water's speed measured
    // over the last step, the body leaves exactly when the water gives way
    // faster than gravity, at any frame rate)
    let fall = vz - G * dt;
    let flight = z + fall * dt;
    if flight > surface {
        let top = surface + AIR_MAX;
        if flight > top { (top, rise.min(fall)) } else { (flight, fall) }
    } else {
        (surface, rise)
    }
}

/// A step longer than this is a hitch (s): the water's speed over it is not
/// taken.
const HITCH: f32 = 0.1;

/// The water's speed a body may take from it (m/s): `rise` measured over
/// the last step of `dt`, checked against `last`, the step before's. Only
/// what two steps in a row agree on counts, the smaller of the two, and
/// nothing over a hitch: a jump of the surface in one frame (the sea's
/// data renewed, a switch, a stalled frame) is not a wave, and measured as
/// a speed it threw a small buoy metres into the air off a sea that never
/// rose that fast (the human, 2026-12-08).
pub fn trusted(rise: f32, last: f32, dt: f32) -> f32 {
    if dt > HITCH {
        return 0.0;
    }
    if rise * last <= 0.0 {
        0.0
    } else if rise.abs() < last.abs() {
        rise
    } else {
        last
    }
}

/// How fast a face sloping `slope` (the surface's gradient) carries an
/// avatar on it (m/s): down the face, which is the way the wave travels on
/// its front.
pub fn carried(slope: Vec2) -> Vec2 {
    let steep = slope.length();
    if !steep.is_finite() || steep <= STEEP {
        return Vec2::ZERO;
    }
    -slope / steep * ((steep - STEEP) * PUSH_GAIN).min(PUSH_SPEED)
}

/// The bodies on the sea, by full id.
#[derive(Debug, Default)]
pub struct Surfers {
    bodies: HashMap<Uuid, Body>,
}

impl Surfers {
    /// How far the sea moves the drawn body `id` (z up), and how much of
    /// it the body has taken up (0..1); none: it is not on the sea.
    pub fn shift(&self, id: &Uuid) -> Option<(Vec3, f32)> {
        self.bodies
            .get(id)
            .map(|b| (b.push.extend(b.z.clamp(-HEAVE_MOST, HEAVE_MOST)) * b.share, b.share))
    }

    /// How far the faces have carried `id` (m): the sea is read there.
    pub fn push(&self, id: &Uuid) -> Vec2 {
        self.bodies.get(id).map_or(Vec2::ZERO, |b| b.push)
    }

    /// Advance `id`, which the simulator has at `place` in `region`, to
    /// `time`. `sea`: the water's height over its still level and its slope
    /// where the body is drawn, while the body is at the surface; none when
    /// it is not (it leaves the sea smoothly). A place far from the last,
    /// another region or a gap in time start it again.
    pub fn step(&mut self, id: Uuid, region: u64, place: Vec3, time: f32, sea: Option<(f32, Vec2)>) {
        let sea = sea.filter(|(h, s)| h.is_finite() && s.is_finite());
        if !place.is_finite() || !time.is_finite() {
            self.bodies.remove(&id);
            return;
        }
        let fresh = |surface: f32| Body {
            z: surface,
            vz: 0.0,
            water: surface,
            rise: 0.0,
            push: Vec2::ZERO,
            share: 0.0,
            region,
            place,
            seen: time,
            afloat: true,
        };
        let Some(b) = self.bodies.get_mut(&id) else {
            if let Some((surface, _)) = sea {
                self.bodies.insert(id, fresh(surface));
            }
            return;
        };
        let dt = time - b.seen;
        if b.region != region || b.place.distance(place) > JUMP || !(0.0..=0.25).contains(&dt) {
            match sea {
                Some((surface, _)) => *b = fresh(surface),
                None => {
                    self.bodies.remove(&id);
                }
            }
            return;
        }
        (b.place, b.seen) = (place, time);
        if dt <= 0.0 {
            return;
        }
        let back = (-dt / PUSH_BACK).exp();
        match sea {
            Some((surface, slope)) => {
                if b.afloat {
                    // (on the water a body goes with it, at the water's
                    // speed; in the air it keeps its own)
                    let rise = ((surface - b.water) / dt).clamp(-SPEED_MOST, SPEED_MOST);
                    (b.z, b.vz) = settle(b.z, b.vz, surface, trusted(rise, b.rise, dt), dt);
                    b.rise = rise;
                    // carried only on the water
                    let carry = if b.z <= surface + 0.05 { carried(slope) } else { Vec2::ZERO };
                    b.push = ((b.push + carry * dt) * back).clamp_length_max(PUSH_MAX);
                } else {
                    // back at the surface: from the water, at rest
                    (b.z, b.vz, b.afloat, b.rise) = (surface, 0.0, true, 0.0);
                }
                b.water = surface;
                b.share = (b.share + dt / TAKE).min(1.0);
            }
            None => {
                b.afloat = false;
                b.push *= back;
                b.share -= dt / TAKE;
                if b.share <= 0.0 {
                    self.bodies.remove(&id);
                }
            }
        }
    }

    /// Forget the bodies not advanced at `time` (gone, or out of range).
    pub fn sweep(&mut self, time: f32) {
        self.bodies.retain(|_, b| b.seen == time);
    }

    /// Forget `id` at once (a teleport, a seat).
    pub fn drop_now(&mut self, id: &Uuid) {
        self.bodies.remove(id);
    }

    /// Forget every body at once (the switch off, the waves off).
    pub fn clear(&mut self) {
        self.bodies.clear();
    }

    pub fn is_empty(&self) -> bool {
        self.bodies.is_empty()
    }
}

/// The heave of floating objects with their own weight: `settle` alone, by
/// full id (no carrying: an object only goes up and down).
#[derive(Debug, Default)]
pub struct Buoys {
    /// Where it is drawn, its speed, the water under it, when, and how
    /// fast the water rose then.
    buoys: HashMap<Uuid, (f32, f32, f32, f32, f32)>,
}

impl Buoys {
    /// The heave to draw `id` with at `time` over water at `surface` (over
    /// its still level, m).
    pub fn heave(&mut self, id: Uuid, time: f32, surface: f32) -> f32 {
        if !surface.is_finite() || !time.is_finite() {
            self.buoys.remove(&id);
            return 0.0;
        }
        let b = self.buoys.entry(id).or_insert((surface, 0.0, surface, time, 0.0));
        let dt = time - b.3;
        if !(0.0..=0.25).contains(&dt) {
            *b = (surface, 0.0, surface, time, 0.0);
        } else if dt > 0.0 {
            let rise = ((surface - b.2) / dt).clamp(-SPEED_MOST, SPEED_MOST);
            let (z, vz) = settle(b.0, b.1, surface, trusted(rise, b.4, dt), dt);
            *b = (z, vz, surface, time, rise);
        }
        b.0.clamp(-HEAVE_MOST, HEAVE_MOST)
    }

    /// Forget the objects not asked for since `time - 1 s`.
    pub fn sweep(&mut self, time: f32) {
        self.buoys.retain(|_, b| (0.0..1.0).contains(&(time - b.3)));
    }

    pub fn clear(&mut self) {
        self.buoys.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small sea, uneven frame times, and the surface jumping a metre in
    /// one frame now and then: a buoy never leaves the water by more than
    /// the jump's own fall back, and never by a throw.
    #[test]
    fn a_small_wave_never_throws_a_buoy_however_the_frames_come() {
        let id = Uuid::from_u128(7);
        let mut buoys = Buoys::default();
        let (mut time, mut jump, mut most) = (0.0_f32, 0.0_f32, 0.0_f32);
        for n in 0..6000_u32 {
            // 4 to 180 ms a frame, a hitch among them
            time += [0.004, 0.016, 0.033, 0.18, 0.008, 0.05, 0.011][(n % 7) as usize];
            if n % 500 == 250 {
                jump = if jump == 0.0 { 1.0 } else { 0.0 };
            }
            let surface = 0.4 * (time * std::f32::consts::TAU / 6.0).sin() + jump;
            let z = buoys.heave(id, time, surface);
            most = most.max(z - surface);
        }
        // (a jump down leaves it a metre up, falling; never higher)
        assert!(most <= 1.05, "{most}");
        // and without jumps it stays on the water
        let mut buoys = Buoys::default();
        let (mut time, mut most) = (0.0_f32, 0.0_f32);
        for n in 0..6000_u32 {
            time += [0.004, 0.016, 0.033, 0.18, 0.008, 0.05, 0.011][(n % 7) as usize];
            let surface = 0.4 * (time * std::f32::consts::TAU / 6.0).sin();
            most = most.max(buoys.heave(id, time, surface) - surface);
        }
        assert!(most < 0.02, "{most}");
    }

    /// A body on a sine sea of `height` (m, each way) and `period` (s),
    /// stepped at `fps` for `seconds`: its height over the water, each step.
    fn ride(height: f32, period: f32, fps: f32, seconds: f32) -> Vec<(f32, f32)> {
        let mut s = Surfers::default();
        let id = Uuid::from_u128(1);
        let mut out = Vec::new();
        let steps = (seconds * fps) as usize;
        for i in 0..=steps {
            let t = i as f32 / fps;
            let surface = height * (std::f32::consts::TAU * t / period).sin();
            s.step(id, 1, Vec3::ZERO, t, Some((surface, Vec2::ZERO)));
            let z = s.bodies[&id].z;
            out.push((z, surface));
        }
        out
    }

    #[test]
    fn a_body_stays_on_a_gentle_wave_and_is_never_under_any() {
        // 10 m each way every 12 s: the water never falls faster than a
        // body does (2.7 m/s² at most)
        for (z, surface) in ride(10.0, 12.0, 60.0, 30.0) {
            assert!((z - surface).abs() < 1.0e-3, "{z} on {surface}");
        }
        // 3 m each way every 2 s (30 m/s²): it leaves the water, and is
        // never under it
        let steep = ride(3.0, 2.0, 60.0, 10.0);
        assert!(steep.iter().all(|(z, surface)| *z >= surface - 1.0e-4));
        let highest = steep.iter().map(|(z, s)| z - s).fold(0.0, f32::max);
        assert!(highest > 1.0 && highest <= AIR_MAX + 1.0e-3, "{highest} m over the water");
        // and comes down on it again
        assert!(steep.iter().skip(60).any(|(z, s)| (z - s).abs() < 1.0e-3));
    }

    #[test]
    fn a_thrown_body_flies_the_arc_of_its_speed_and_lands_without_a_bounce() {
        // water going up at 6 m/s that stops dead: the body goes on to
        // v²/2g = 1.83 m over it, and is back after 2v/g = 1.22 s
        for fps in [30.0, 60.0, 144.0] {
            let mut s = Surfers::default();
            let id = Uuid::from_u128(1);
            let (mut top, mut landed, mut after) = (0.0_f32, None, Vec::new());
            for i in 0..(4.0 * fps) as usize {
                let t = i as f32 / fps;
                let surface = 6.0 * t.min(1.0);
                s.step(id, 1, Vec3::ZERO, t, Some((surface, Vec2::ZERO)));
                let over = s.bodies[&id].z - surface;
                top = top.max(over);
                if t > 1.2 && over < 1.0e-3 && landed.is_none() {
                    landed = Some(t - 1.0);
                }
                if landed.is_some() {
                    after.push(over);
                }
            }
            assert!((top - 1.83).abs() < 0.2, "{top} m at {fps} fps");
            let landed = landed.expect("it lands");
            assert!((landed - 1.22).abs() < 0.12, "{landed} s at {fps} fps");
            assert!(after.iter().all(|over| over.abs() < 1.0e-3), "a bounce at {fps} fps");
        }
    }

    #[test]
    fn the_flight_is_the_same_at_every_frame_rate() {
        // the first flight off a steep wave, every half second
        let at = |fps: f32| {
            let run = ride(3.0, 2.0, fps, 1.5);
            (1..=3).map(|i| run[(i as f32 * 0.5 * fps) as usize].0).collect::<Vec<_>>()
        };
        let (slow, fast) = (at(30.0), at(120.0));
        for (a, b) in slow.iter().zip(&fast) {
            assert!((a - b).abs() < 0.6, "{a} at 30 fps, {b} at 120 fps");
        }
    }

    #[test]
    fn a_steep_face_carries_an_avatar_a_little_and_lets_it_back() {
        assert_eq!(carried(Vec2::new(0.2, 0.0)), Vec2::ZERO);
        let fast = carried(Vec2::new(0.0, 5.0));
        assert!(
            fast.x == 0.0 && (fast.y + PUSH_SPEED).abs() < 1.0e-4,
            "down the face, capped: {fast}"
        );
        let mut s = Surfers::default();
        let id = Uuid::from_u128(1);
        let mut t = 0.0;
        for _ in 0..600 {
            s.step(id, 1, Vec3::ZERO, t, Some((0.0, Vec2::new(-1.0, 0.0))));
            t += 1.0 / 60.0;
        }
        let far = s.push(&id);
        assert!(far.x > 1.0 && far.length() <= PUSH_MAX + 1.0e-4, "{far}");
        for _ in 0..600 {
            s.step(id, 1, Vec3::ZERO, t, Some((0.0, Vec2::ZERO)));
            t += 1.0 / 60.0;
        }
        assert!(s.push(&id).length() < 0.05, "it comes back: {}", s.push(&id));
    }

    #[test]
    fn a_body_takes_the_sea_up_smoothly_and_starts_again_elsewhere() {
        let mut s = Surfers::default();
        let id = Uuid::from_u128(1);
        assert!(s.shift(&id).is_none());
        s.step(id, 1, Vec3::ZERO, 0.0, Some((2.0, Vec2::ZERO)));
        assert_eq!(s.shift(&id), Some((Vec3::ZERO, 0.0)));
        s.step(id, 1, Vec3::ZERO, 0.15, Some((2.0, Vec2::ZERO)));
        let (half, share) = s.shift(&id).unwrap();
        assert!((share - 0.5).abs() < 1.0e-3 && (half.z - 1.0).abs() < 1.0e-2);
        s.step(id, 1, Vec3::ZERO, 0.3, Some((2.0, Vec2::ZERO)));
        assert!((s.shift(&id).unwrap().0.z - 2.0).abs() < 1.0e-3);
        // off the surface: it leaves as smoothly, and is forgotten
        s.step(id, 1, Vec3::ZERO, 0.45, None);
        assert!((s.shift(&id).unwrap().1 - 0.5).abs() < 1.0e-3);
        s.step(id, 1, Vec3::ZERO, 0.65, None);
        assert!(s.shift(&id).is_none());
        // a teleport, another region, a gap in time: from nothing again
        for (region, place, time) in [(1, Vec3::X * 50.0, 0.1), (2, Vec3::ZERO, 0.1), (1, Vec3::ZERO, 5.0)] {
            let mut s = Surfers::default();
            s.step(id, 1, Vec3::ZERO, 0.0, Some((2.0, Vec2::ZERO)));
            s.step(id, 1, Vec3::ZERO, 0.05, Some((2.0, Vec2::ZERO)));
            s.step(id, region, place, time, Some((2.0, Vec2::ZERO)));
            assert_eq!(s.shift(&id).unwrap().1, 0.0);
        }
        s.step(id, 1, Vec3::ZERO, 1.0, Some((2.0, Vec2::ZERO)));
        s.sweep(2.0);
        assert!(s.is_empty());
    }

    #[test]
    fn an_object_only_goes_up_and_down_and_drops_when_the_water_falls_away() {
        let mut b = Buoys::default();
        let id = Uuid::from_u128(2);
        let mut over = 0.0_f32;
        for i in 0..600 {
            let t = i as f32 / 60.0;
            let surface = 3.0 * (std::f32::consts::TAU * t / 2.0).sin();
            let z = b.heave(id, t, surface);
            assert!(z >= surface - 1.0e-4);
            over = over.max(z - surface);
        }
        assert!(over > 1.0, "it leaves a wave that drops from under it");
        b.sweep(100.0);
        assert!(b.buoys.is_empty());
    }
}
