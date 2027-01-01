// Original copyright notices of the code this file ports or follows, from the
// Second Life viewer and Firestorm sources (indra/):
//   llinventory/llsettingssky.cpp
//     Copyright (C) 2017, Linden Research, Inc.
//     originally LGPL 2.1 only
// Firestorm's changes to these sources: Copyright (C) The Phoenix Firestorm
// Project, Inc. Translated to Rust and modified by the Aurora Viewer
// contributors from October 2026 on (dates in the Git history). LGPL 2.1 code
// is distributed here under GPL-3.0-or-later.
// See NOTICE.md.

//! The sun and the moon travelling forward along their daily circle during
//! an environment change (local patch set,
//! scripts/patches/999-moving-sun-moon.toml).
//!
//! The Legacy Viewer blends an environment change's sun and moon rotations
//! with a spherical lerp (LLSettingsSky::blend, slerp of sun_rotation and
//! moon_rotation, indra/llinventory/llsettingssky.cpp): each body takes the
//! shorter way from the source sky's place to the target's, so a change
//! from midday to a morning sky turns the sun back towards the east. Here,
//! during a change and only then, each body goes forward in time along its
//! daily circle, the long way if it must (midday to morning through the
//! sunset, the night and the sunrise), whatever environment is used: the
//! circle is computed from the bodies' own places, not from a day cycle.
//!
//! The daily circle turns about the region's north-south axis (+Y): a
//! body's hour angle is `atan2(-x, z)`, 0 at the meridian's top, -90 degrees
//! in the east, +90 in the west, and forward is the hour angle rising (the
//! Legacy Viewer's time-of-day skies run east, high, west, below:
//! [`super::env::time_of_day_sun`]). Its declination is its height above the
//! east-west plane, `asin(y)`. Along the change (its eased progress, patch
//! 999-eased-environment-change) a body's hour angle runs forward from the
//! source's to the target's, its declination and the roll of its disc
//! (the rotation about its own direction) go linearly from one to the other:
//! [`BodyPath`].
//!
//! - The sun always goes forward, by less than a whole turn: a target a
//!   degree behind is a day round (the owner's rule, "always a full day").
//! - The moon is computed on its own, by the same rule on its own circle
//!   (a moon the same on both sides stays put while the sun goes round).
//! - A body whose rotation is the same on both sides (to a float's noise:
//!   two assets of one sky) has no turn and stays exactly as it is.
//! - The choice is made at the change's first frame and kept: a target that
//!   moves (a day cycle beneath) moves the path's end, never its way round.
//!
//! The textures of the discs stay patch 998's cross-fade: both layers are
//! drawn at the one travelling direction (common.wgsl mix_disc), so the
//! disc travels and its texture dissolves; the clouds and the water fade as
//! before. The light follows the travelling bodies
//! (world/light_handover.rs [`super::light_handover::travelling`]).
//!
//! The sources that travel ([`forward_for`]): a manual change of the local
//! environment (World > Environment, a settings item, the time of day,
//! "Shared environment"), and a region's or a parcel's environment change
//! (a region crossing, a parcel crossing, a region or parcel answer that
//! changes its day). As before (the shorter way): an answer received while
//! teleporting (the arrival's 1 s change), an experience's push and its
//! end, the photo window's lights and its closing, an editor, an altitude
//! zone's track switch within one environment.
//!
//! For the next pass (a brightness plan): [`Travel::sun_height`] gives the
//! travelling sun's height at a progress and [`Travel::sun_extremes`] where
//! along the path it is lowest and highest; the selector keeps the running
//! change's travel (EnvSelector::sky_travel).
//!
//! `AURORA_FORWARD_SKY=0` (a test variable) leaves every change as before.
// aurora-local-patch: moving-sun-moon-module

use super::eep::SkyFrame;
use super::eep_env::Source;
use glam::{Quat, Vec3};
use std::f32::consts::{FRAC_PI_2, PI, TAU};

/// The light's handover widths along the bodies' heights
/// ([`super::light_handover::bodies_light`]): at least 3 degrees, and a
/// share of the longest body's travel (9 %,
/// [`super::light_handover::TRAVEL_TUNE`]), so that each horizon crossing
/// takes about the same share of the change whatever its length: some 2.6 s
/// of a 29 s midday to morning.
const MIN_WIDTH: f32 = 3.0 * PI / 180.0;

/// A direction's hour angle and declination (radians). A direction on the
/// north-south axis has no hour angle: 0.
pub fn hour_dec(d: Vec3) -> (f32, f32) {
    let dec = d.y.clamp(-1.0, 1.0).asin();
    let h = if d.x.abs() + d.z.abs() < 1e-6 { 0.0 } else { (-d.x).atan2(d.z) };
    (h, dec)
}

/// The direction at an hour angle and a declination.
#[cfg(test)]
pub fn direction(h: f32, dec: f32) -> Vec3 {
    let c = dec.cos();
    Vec3::new(-h.sin() * c, dec.sin(), h.cos() * c)
}

/// The rotation that takes +X (a body's direction in its rotation) to
/// [`direction`]`(h, dec)`, with no roll.
fn frame(h: f32, dec: f32) -> Quat {
    Quat::from_rotation_y(-(h + FRAC_PI_2)) * Quat::from_rotation_z(dec)
}

/// An angle in (-pi, pi].
fn wrap(a: f32) -> f32 {
    let w = (a + PI).rem_euclid(TAU) - PI;
    if w <= -PI { w + TAU } else { w }
}

/// A body's hour angle, declination and roll in its rotation.
fn place(q: Quat) -> (f32, f32, f32) {
    let (h, dec) = hour_dec((q * Vec3::X).normalize_or(Vec3::Z));
    let rest = frame(h, dec).inverse() * q;
    (h, dec, 2.0 * rest.x.atan2(rest.w))
}

/// The forward turn from `a` to `b`, in [0, 2 pi).
fn forward(a: f32, b: f32) -> f32 {
    let r = (b - a).rem_euclid(TAU);
    if r >= TAU { 0.0 } else { r }
}

/// A body's turn from `from` to `to` for its forward difference `raw`: none
/// for the same rotation (to a float's noise: two assets of one sky), else
/// forward, a day round for a target a hair behind.
fn body_turn(from: Quat, to: Quat, raw: f32) -> f32 {
    if same(from, to) { 0.0 } else { raw }
}

/// The same rotation, to a float's noise.
fn same(a: Quat, b: Quat) -> bool {
    a == b || a.abs_diff_eq(b, 1e-6) || a.abs_diff_eq(-b, 1e-6)
}

/// `raw` plus the whole turns that bring it nearest `last` (a change's way
/// round, kept while its target moves).
fn nearest(raw: f32, last: f32) -> f32 {
    raw + TAU * ((last - raw) / TAU).round()
}

/// One body's way during a change.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BodyPath {
    from: Quat,
    to: Quat,
    h: f32,
    turn: f32,
    dec: f32,
    ddec: f32,
    roll: f32,
    droll: f32,
}

impl BodyPath {
    fn new(from: Quat, to: Quat, turn: f32) -> BodyPath {
        let (mut ha, deca, _) = place(from);
        let (mut hb, decb, _) = place(to);
        // a body on the north-south axis has no hour angle: the other end's
        let pole = |d: f32| d.abs() > FRAC_PI_2 - 1e-3;
        if pole(deca) && !pole(decb) {
            ha = hb;
        } else if pole(decb) && !pole(deca) {
            hb = ha;
        }
        let roll = |q: Quat, h: f32, dec: f32| {
            let rest = frame(h, dec).inverse() * q;
            2.0 * rest.x.atan2(rest.w)
        };
        let (ra, rb) = (roll(from, ha, deca), roll(to, hb, decb));
        BodyPath {
            from,
            to,
            h: ha,
            turn,
            dec: deca,
            ddec: decb - deca,
            roll: ra,
            droll: wrap(rb - ra),
        }
    }

    /// The body's rotation at the change's progress `p`: exactly the
    /// source's at 0 (and all the way for a body that does not move), the
    /// target's at 1.
    pub fn rotation(&self, p: f32) -> Quat {
        if p.is_nan() || p <= 0.0 || (self.from == self.to && self.turn == 0.0) {
            return self.from;
        }
        if p >= 1.0 {
            return self.to;
        }
        (frame(self.h + self.turn * p, self.dec + self.ddec * p) * Quat::from_rotation_x(self.roll + self.droll * p)).normalize()
    }

    /// The body's direction at `p` (as SkyFrame::sun_direction makes it).
    #[cfg(test)]
    pub fn direction(&self, p: f32) -> Vec3 {
        (self.rotation(p) * Vec3::X).normalize_or(Vec3::Z)
    }

    /// Its turn along its daily circle (radians, forward above 0).
    #[cfg(test)]
    pub fn turn(&self) -> f32 {
        self.turn
    }
}

/// The sun's and the moon's ways during one change.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Travel {
    pub sun: BodyPath,
    pub moon: BodyPath,
}

impl Travel {
    /// The ways from `from` to `to`; `last`, the turns of this change's
    /// previous frame (None at its first): kept, to the target's move.
    pub fn new(from: &SkyFrame, to: &SkyFrame, last: Option<[f32; 2]>) -> Travel {
        let h = |q: Quat| place(q).0;
        let rs = forward(h(from.sun_rotation), h(to.sun_rotation));
        let rm = forward(h(from.moon_rotation), h(to.moon_rotation));
        let (s, m) = match last {
            Some([s, m]) => (nearest(rs, s), nearest(rm, m)),
            None => (
                body_turn(from.sun_rotation, to.sun_rotation, rs),
                body_turn(from.moon_rotation, to.moon_rotation, rm),
            ),
        };
        Travel {
            sun: BodyPath::new(from.sun_rotation, to.sun_rotation, s),
            moon: BodyPath::new(from.moon_rotation, to.moon_rotation, m),
        }
    }

    /// Neither body moves: the same on both sides (to a float's noise: two
    /// assets of one sky, each shown through its own fixed day), no turn to
    /// make.
    pub fn still(&self) -> bool {
        let still = |b: &BodyPath| same(b.from, b.to) && b.turn.abs() < 1e-5;
        still(&self.sun) && still(&self.moon)
    }

    /// The turns, for the next frame of the change.
    pub fn turns(&self) -> [f32; 2] {
        [self.sun.turn, self.moon.turn]
    }

    /// The width (radians of height) of each step of the light's handover
    /// along the bodies' heights.
    pub fn width(&self) -> f32 {
        (super::light_handover::travel_tune()[0] * self.sun.turn.abs().max(self.moon.turn.abs())).max(MIN_WIDTH)
    }

    /// `sky` with the bodies where the change has them at `p`.
    pub fn apply(&self, sky: &mut SkyFrame, p: f32) {
        sky.sun_rotation = self.sun.rotation(p);
        sky.moon_rotation = self.moon.rotation(p);
    }

    /// The travelling sun's height (the z of its direction, -1..1) at `p`.
    #[cfg(test)]
    pub fn sun_height(&self, p: f32) -> f32 {
        self.sun.direction(p).z
    }

    /// Where along the change (progress, height) the travelling sun is
    /// lowest and highest, ends included: what a brightness plan would make
    /// its darkest and brightest frames.
    #[cfg(test)]
    pub fn sun_extremes(&self) -> [(f32, f32); 2] {
        const N: usize = 256;
        let mut low = (0.0, self.sun_height(0.0));
        let mut high = low;
        for i in 1..=N {
            let p = i as f32 / N as f32;
            let z = self.sun_height(p);
            if z < low.1 {
                low = (p, z);
            }
            if z > high.1 {
                high = (p, z);
            }
        }
        [low, high]
    }
}

/// Whether a change from `prev` to `next` makes the bodies travel forward:
/// a manual change of the local environment, and a region's or a parcel's
/// change; not the photo window's (nor its closing, `closing`), an
/// editor's, an experience's, an altitude zone's (the same source, another
/// track) or one answered while teleporting (`teleport`).
pub fn forward_for(prev: Source, next: Source, closing: bool, teleport: bool) -> bool {
    if closing || prev == next {
        return false;
    }
    let tool = |s: Source| matches!(s, Source::Edit | Source::Photo(_) | Source::Push(_));
    if tool(prev) || tool(next) {
        return false;
    }
    if matches!(prev, Source::Local(_)) || matches!(next, Source::Local(_)) {
        return true;
    }
    !teleport
}

/// Whether changes make the bodies travel (the test variable
/// `AURORA_FORWARD_SKY=0` leaves them as before).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AURORA_FORWARD_SKY").map_or(true, |v| v.trim() != "0"))
}

/// The selector's blended frame of a forward change (EnvSelector::frame):
/// the bodies where the change has them at `t`, lit by them; and the
/// travel, for the next frame.
pub fn blend(mut blended: SkyFrame, from: &SkyFrame, to: &SkyFrame, t: f32, last: Option<[f32; 2]>) -> (SkyFrame, Travel) {
    let travel = Travel::new(from, to, last);
    if travel.still() {
        // nothing travels: the light as the handover gives it (none between
        // two skies of the same light, the same frame as before)
        return (super::light_handover::with_handover(blended, from, to, t), travel);
    }
    travel.apply(&mut blended, t);
    let width = travel.width();
    (super::light_handover::with_travelling(blended, from, to, t, width), travel)
}

/// AURORA_DEMO_SKY_CHANGE's record: while a change runs, one log line a
/// frame with its progress, the shown sun's and moon's height and hour
/// angle and the light's shares and direction (degrees).
pub fn log_demo_frame(demo: bool, frame: u64, sel: &super::eep_env::EnvSelector, sky: &SkyFrame) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !demo || !*ON.get_or_init(|| std::env::var_os("AURORA_DEMO_SKY_CHANGE").is_some()) {
        return;
    }
    let Some(p) = sel.change_progress() else {
        return;
    };
    let deg = |d: Vec3| (d.z.clamp(-1.0, 1.0).asin().to_degrees(), hour_dec(d).0.to_degrees());
    let (s, m) = (deg(sky.sun_direction()), deg(sky.moon_direction()));
    let (ls, lm, ld) = super::light_handover::light_of(sky);
    let l = deg(ld);
    log::info!(
        "sky travel: frame {frame} p {p:.4} forward {} sun {:.2} {:.2} moon {:.2} {:.2} light {ls:.3} {lm:.3} {:.2} {:.2}",
        sel.sky_travel().is_some(),
        s.0,
        s.1,
        m.0,
        m.1,
        l.0,
        l.1
    );
}

#[cfg(test)]
mod tests {
    use super::super::eep::{Settings, WaterFrame};
    use super::super::eep_env::{EnvSelector, FrameInput, eased_progress};
    use super::super::env::Environment;
    use super::super::env_select::SettingsKind;
    use super::*;
    use std::sync::Arc;

    fn rot(el: f32, az: f32) -> Quat {
        crate::ui::environment::rotation_from(az, el)
    }

    /// A sky with its sun and moon at these elevations and azimuths
    /// (degrees, as the environment editor turns them).
    fn sky(sun: (f32, f32), moon: (f32, f32), modern: bool) -> SkyFrame {
        SkyFrame {
            sun_rotation: rot(sun.0, sun.1),
            moon_rotation: rot(moon.0, moon.1),
            probe_ambiance: if modern { 1.0 } else { 0.0 },
            can_auto_adjust: !modern,
            ..Default::default()
        }
    }

    /// A classic night under a high moon and a modern day, from a
    /// viewer's log.
    fn night() -> SkyFrame {
        SkyFrame {
            sunlight: Vec3::new(0.349, 0.356, 0.660),
            ambient: Vec3::new(0.204, 0.242, 0.330),
            haze_horizon: 0.0,
            haze_density: 4.0,
            density_multiplier: 0.0003,
            distance_multiplier: 0.0,
            cloud_shadow: 0.27,
            ..sky((-90.0, 0.0), (90.0, 0.0), false)
        }
    }

    fn dark_night() -> SkyFrame {
        SkyFrame {
            moon_rotation: rot(-45.0, 180.0),
            ..night()
        }
    }

    fn day() -> SkyFrame {
        SkyFrame {
            sunlight: Vec3::new(1.74118, 1.74118, 1.92941),
            ambient: Vec3::ZERO,
            haze_horizon: 0.25,
            haze_density: 0.78,
            density_multiplier: 0.0001126,
            distance_multiplier: 6.54,
            cloud_shadow: 0.54,
            ..sky((61.5, 320.8), (-45.0, 180.0), true)
        }
    }

    /// The day's sky with a morning sun, 25 degrees up in the east.
    fn morning() -> SkyFrame {
        SkyFrame {
            sun_rotation: rot(25.0, 10.0),
            ..day()
        }
    }

    /// A dusk: the sun 4 degrees up in the west.
    fn dusk() -> SkyFrame {
        SkyFrame {
            sun_rotation: rot(4.0, 180.0),
            moon_rotation: rot(-30.0, 0.0),
            ..day()
        }
    }

    fn pairs() -> Vec<(&'static str, SkyFrame, SkyFrame)> {
        vec![
            ("midday-morning", day(), morning()),
            ("night-day", night(), day()),
            ("day-night", day(), night()),
            ("dark-day", dark_night(), day()),
            ("day-dark", day(), dark_night()),
            ("dusk-night", dusk(), night()),
            ("dusk-dark", dusk(), dark_night()),
        ]
    }

    fn input(now: f64) -> FrameInput {
        FrameInput {
            main_region: None,
            eep_region: None,
            legacy_sun: Vec3::Z,
            unix_secs: 1000.0,
            now,
            altitude: 25.0,
        }
    }

    const DT: f64 = 1.0 / 60.0;

    /// The frames of a manual change of `seconds` from `a` to `b` through
    /// the selector at 60 frames a second, forward travel on or off: `a`
    /// alone, every frame of the change (from its progress 0), two past its
    /// end; and the progress of each.
    fn change(a: SkyFrame, b: SkyFrame, seconds: f32, forward: bool) -> (Vec<SkyFrame>, Vec<f32>) {
        let (ida, idb) = (uuid::Uuid::from_u128(0xa1), uuid::Uuid::from_u128(0xb2));
        let mut sel = EnvSelector::default();
        sel.set_forward_travel(forward);
        sel.request_local(ida, SettingsKind::Sky);
        sel.on_settings(ida, Some(Arc::new(Settings::Sky(a))));
        let mut frames = vec![sel.frame(&input(0.0)).0];
        let mut progress = vec![0.0];
        sel.set_manual_transition(seconds);
        sel.request_local(idb, SettingsKind::Sky);
        sel.on_settings(idb, Some(Arc::new(Settings::Sky(b))));
        let mut now = 1.0;
        while now < 1.0 + f64::from(seconds) + 3.0 * DT {
            frames.push(sel.frame(&input(now)).0);
            progress.push(sel.change_progress().unwrap_or(1.0));
            assert_eq!(sel.sky_travel().is_some(), forward && sel.change_progress().is_some());
            now += DT;
        }
        (frames, progress)
    }

    fn env(sky: &SkyFrame) -> Environment {
        Environment::from_eep(sky, &WaterFrame::default(), glam::Vec2::ZERO, 96.0)
    }

    /// What the light switches, as the frame gives it to the renderer.
    fn switched(e: &Environment) -> Vec<u32> {
        let mut out: Vec<u32> = [e.sun_dir, e.sky.sunlight, e.sky.object_sunlight, e.sun_color]
            .iter()
            .flat_map(|x| x.to_array())
            .map(f32::to_bits)
            .collect();
        out.extend([e.sky.sun_moon_glow_factor, e.sky.moisture_level, e.sky.ice_level].map(f32::to_bits));
        out
    }

    /// An hour angle unwrapped next to the previous one.
    fn unwrap(h: f32, prev: f32) -> f32 {
        nearest(h, prev)
    }

    /// The Legacy Viewer's time-of-day skies (the library's sunrise, midday,
    /// sunset and midnight, Aurora's stand-ins) run forward in hour angle:
    /// the sign of "forward".
    #[test]
    fn the_hour_angle_rises_through_the_day() {
        let hs: Vec<f32> = (1..=4).map(|p| hour_dec(crate::world::env::time_of_day_sun(p)).0).collect();
        let mut prev = hs[0];
        for (i, &h) in hs.iter().enumerate().skip(1) {
            let step = forward(prev, h);
            assert!(step > 0.1 && step < PI, "preset {}: {step}", i + 1);
            prev = h;
        }
        // the whole round, sunrise to sunrise, is one turn
        let round: f32 = hs.windows(2).map(|w| forward(w[0], w[1])).sum::<f32>() + forward(hs[3], hs[0]);
        assert!((round - TAU).abs() < 1e-4);
        // the east is -90 degrees, the meridian's top 0, the west +90
        assert!((hour_dec(Vec3::X).0 + FRAC_PI_2).abs() < 1e-6);
        assert!(hour_dec(Vec3::Z).0.abs() < 1e-6);
        assert!((hour_dec(Vec3::NEG_X).0 - FRAC_PI_2).abs() < 1e-6);
        for (h, dec) in [(0.3f32, 0.2f32), (-2.0, -0.7), (3.0, 1.2)] {
            let (h2, d2) = hour_dec(direction(h, dec));
            assert!(wrap(h2 - h).abs() < 1e-5 && (d2 - dec).abs() < 1e-5);
            assert!((frame(h, dec) * Vec3::X - direction(h, dec)).length() < 1e-5);
        }
    }

    /// The path's ends are the skies' own rotations to the bit, and a body
    /// the same on both sides with nothing to turn stays as it is.
    #[test]
    fn the_ends_are_each_skys_own() {
        for (name, a, b) in pairs() {
            let t = Travel::new(&a, &b, None);
            assert_eq!(t.sun.rotation(0.0), a.sun_rotation, "{name}");
            assert_eq!(t.moon.rotation(0.0), a.moon_rotation, "{name}");
            assert_eq!(t.sun.rotation(1.0), b.sun_rotation, "{name}");
            assert_eq!(t.moon.rotation(1.0), b.moon_rotation, "{name}");
            // just inside the ends, a hair from them
            assert!(t.sun.direction(1e-4).distance(a.sun_direction()) < 1e-3, "{name}");
            assert!(t.sun.direction(1.0 - 1e-4).distance(b.sun_direction()) < 1e-3, "{name}");
            assert!(
                t.sun.rotation(1.0 - 1e-5).abs_diff_eq(b.sun_rotation, 1e-3)
                    || t.sun.rotation(1.0 - 1e-5).abs_diff_eq(-b.sun_rotation, 1e-3),
                "{name} roll"
            );
        }
        let a = day();
        let t = Travel::new(&a, &a, None);
        assert_eq!(t.turns(), [0.0, 0.0]);
        for p in [0.1f32, 0.5, 0.9] {
            assert_eq!(t.sun.rotation(p), a.sun_rotation);
            assert_eq!(t.moon.rotation(p), a.moon_rotation);
        }
    }

    /// Each body goes forward the whole way (midday to morning through the
    /// sunset, the night and the sunrise), at a steady pace in hour angle.
    #[test]
    fn the_bodies_go_forward_the_whole_way() {
        for (name, a, b) in pairs() {
            let t = Travel::new(&a, &b, None);
            for body in [t.sun, t.moon] {
                let n = 400;
                let mut prev_h = hour_dec(body.direction(0.0)).0;
                let mut prev_d = body.direction(0.0);
                for i in 1..=n {
                    let p = i as f32 / n as f32;
                    let d = body.direction(p);
                    let h = unwrap(hour_dec(d).0, prev_h);
                    let dh = h - prev_h;
                    // forward
                    if body.turn() > 0.0 && d.y.abs() < 0.99 {
                        assert!(dh > -1e-3, "{name}: {p} went back by {dh}");
                    }
                    // no jump: at most the path's own pace
                    let step = prev_d.angle_between(d);
                    assert!(
                        step <= (body.turn().abs() + 1.0) / n as f32 * 1.5 + 1e-3,
                        "{name}: step {step} at {p}"
                    );
                    prev_h = h;
                    prev_d = d;
                }
            }
        }
        // midday to morning: forward 318 degrees, through the sunset (the
        // sun down in the west), the night and the sunrise
        let t = Travel::new(&day(), &morning(), None);
        assert!((t.sun.turn().to_degrees() - 318.2).abs() < 1.0, "{}", t.sun.turn().to_degrees());
        let [low, high] = t.sun_extremes();
        assert!(low.1 < -0.5 && (0.3..0.8).contains(&low.0), "{low:?}");
        assert!(high.0 < 0.1 && high.1 >= day().sun_direction().z - 1e-4, "{high:?}");
        let west = t.sun.direction(0.2);
        assert!(west.x < 0.0, "the sun sets in the west: {west}");
        // the moon, the same in both skies, stays put
        assert_eq!(t.moon.turn(), 0.0);
        // night to day: the sun rises in the east
        let t = Travel::new(&night(), &day(), None);
        let rising = (0..=100)
            .map(|i| t.sun.direction(i as f32 / 100.0))
            .find(|d| d.z > 0.0)
            .expect("rises");
        assert!(rising.x > 0.0, "{rising}");
    }

    /// The owner's table (2026-12-08): between any two of a morning, a
    /// midday, a dusk and a night sky, changed through the selector, the sun
    /// only ever goes forward in the day, never back, and it passes the
    /// hours of the skies that lie between the two in the day's order: a
    /// night to a dusk rises through the morning and the midday, the long
    /// way, not the shorter one back under the horizon. As before (travel
    /// off) that change turned the sun back.
    #[test]
    fn every_change_between_the_days_four_skies_goes_forward() {
        let skies = [("morning", morning()), ("midday", day()), ("dusk", dusk()), ("night", night())];
        let hour = |s: &SkyFrame| hour_dec(s.sun_direction()).0;
        // the four stand in the day's order, a whole day round
        let steps: Vec<f32> = (0..4).map(|i| forward(hour(&skies[i].1), hour(&skies[(i + 1) % 4].1))).collect();
        assert!(steps.iter().all(|s| *s > 0.1 && *s < PI), "{steps:?}");
        assert!((steps.iter().sum::<f32>() - TAU).abs() < 1e-3);
        // the sun's hour angle along a change, unwrapped from its start, and
        // its height at each frame
        let along = |a: &SkyFrame, b: &SkyFrame, forward: bool| -> Vec<(f32, f32)> {
            let (frames, _) = change(*a, *b, 5.0, forward);
            let mut prev = hour(&frames[0]);
            let start = prev;
            frames
                .iter()
                .map(|f| {
                    prev = unwrap(hour(f), prev);
                    (prev - start, f.sun_direction().z)
                })
                .collect()
        };
        for i in 0..4 {
            for j in 0..4 {
                if i == j {
                    continue;
                }
                let name = format!("{} to {}", skies[i].0, skies[j].0);
                let path = along(&skies[i].1, &skies[j].1, true);
                // never back
                for w in path.windows(2) {
                    assert!(w[1].0 - w[0].0 > -1e-3, "{name}: the sun went back by {}", w[1].0 - w[0].0);
                }
                // the whole way is the day's own from one to the other,
                // through every sky between them in its order
                let between: Vec<usize> = (1..4).map(|n| (i + n) % 4).take_while(|&m| m != j).collect();
                let whole: f32 = (0..=between.len()).map(|n| steps[(i + n) % 4]).sum();
                let turned = path.last().expect("frames").0;
                assert!((turned - whole).abs() < 2e-2, "{name}: turned {turned}, the day's way {whole}");
                let mut passed = 0.0;
                for (n, &m) in between.iter().enumerate() {
                    passed += steps[(i + n) % 4];
                    let at = path
                        .iter()
                        .find(|f| f.0 >= passed)
                        .unwrap_or_else(|| panic!("{name}: never reached the {}", skies[m].0));
                    // the hour of the midday with the sun up, the hour of
                    // the night with it down
                    match skies[m].0 {
                        "midday" => assert!(at.1 > 0.2, "{name}: the midday's hour with the sun at {}", at.1),
                        "night" => assert!(at.1 < -0.2, "{name}: the night's hour with the sun at {}", at.1),
                        _ => {}
                    }
                }
            }
        }
        // as before, without the travel: the shorter way, which for a night
        // to a dusk is back in time (what the owner saw)
        let back = along(&skies[3].1, &skies[2].1, false);
        assert!(back.last().expect("frames").0 < -1.0, "{}", back.last().expect("frames").0);
    }

    /// A target behind goes forward the long way, a day round for a degree
    /// or a hair behind (the owner's rule); the same rotation does not move.
    #[test]
    fn a_body_a_little_behind_goes_a_day_round() {
        let a = sky((40.0, 120.0), (-30.0, 300.0), false);
        let back = |deg: f32| {
            let h = hour_dec(a.sun_direction()).0 - deg.to_radians();
            let (_, dec) = hour_dec(a.sun_direction());
            SkyFrame {
                sun_rotation: Quat::from_rotation_arc(Vec3::X, direction(h, dec)),
                ..a
            }
        };
        for (deg, turn) in [(1.0f32, 359.0f32), (5.0, 355.0), (12.0, 348.0)] {
            let t = Travel::new(&a, &back(deg), None);
            assert!(
                (t.sun.turn().to_degrees() - turn).abs() < 0.01,
                "{deg}: {}",
                t.sun.turn().to_degrees()
            );
        }
        let t = Travel::new(&a, &back(0.01), None);
        assert!(t.sun.turn().to_degrees() > 359.9, "{}", t.sun.turn().to_degrees());
        // the same rotation: no turn, nothing moves
        let t = Travel::new(&a, &a, None);
        assert_eq!(t.turns(), [0.0, 0.0]);
        assert!(t.still());
        let flipped = SkyFrame {
            sun_rotation: -a.sun_rotation,
            ..a
        };
        assert_eq!(Travel::new(&a, &flipped, None).turns(), [0.0, 0.0]);
    }

    /// The moon goes its own way by the sun's rule, whatever the sun does.
    #[test]
    fn the_moon_goes_its_own_way() {
        let a = sky((40.0, 120.0), (30.0, 300.0), false);
        let (h, dec) = hour_dec(a.moon_direction());
        let moved = |deg: f32| SkyFrame {
            moon_rotation: Quat::from_rotation_arc(Vec3::X, direction(h + deg.to_radians(), dec)),
            sun_rotation: rot(-40.0, 300.0),
            ..a
        };
        for (deg, turn) in [(20.0f32, 20.0f32), (200.0, 200.0), (-5.0, 355.0), (-20.0, 340.0)] {
            let t = Travel::new(&a, &moved(deg), None);
            assert!(
                (t.moon.turn().to_degrees() - turn).abs() < 0.01,
                "{deg}: {}",
                t.moon.turn().to_degrees()
            );
            assert!(t.sun.turn() > 0.0);
        }
    }

    /// The way round is chosen once: a target that moves past the source's
    /// place keeps the change's way (more than a whole turn, not none).
    #[test]
    fn the_way_round_is_kept_while_the_target_moves() {
        let a = sky((40.0, 120.0), (-30.0, 300.0), false);
        let (h, dec) = hour_dec(a.sun_direction());
        let at = |deg: f32| SkyFrame {
            sun_rotation: Quat::from_rotation_arc(Vec3::X, direction(h + deg.to_radians(), dec)),
            ..a
        };
        let first = Travel::new(&a, &at(359.9), None);
        assert!((first.sun.turn().to_degrees() - 359.9).abs() < 0.01);
        let next = Travel::new(&a, &at(360.1), Some(first.turns()));
        assert!(
            (next.sun.turn().to_degrees() - 360.1).abs() < 0.01,
            "{}",
            next.sun.turn().to_degrees()
        );
        let fresh = Travel::new(&a, &at(360.1), None);
        assert!((fresh.sun.turn().to_degrees() - 0.1).abs() < 0.01);
    }

    /// The sources whose changes travel.
    #[test]
    fn the_changes_that_travel() {
        use Source::*;
        assert!(forward_for(Local(1), Local(2), false, false));
        assert!(forward_for(Region(1), Local(2), false, true));
        assert!(forward_for(Local(1), Region(2), false, false), "Shared environment");
        assert!(forward_for(Region(1), Region(2), false, false));
        assert!(forward_for(Region(1), Parcel(2), false, false));
        assert!(forward_for(Parcel(1), Region(2), false, false));
        assert!(forward_for(BuiltIn, Region(1), false, false));
        assert!(forward_for(Legacy, Region(1), false, false));
        assert!(!forward_for(Region(1), Region(2), false, true), "a teleport's arrival");
        assert!(!forward_for(Region(1), Region(1), false, false), "an altitude track");
        assert!(!forward_for(Local(1), Local(1), false, false), "an altitude track");
        assert!(!forward_for(Region(1), Push(1), false, false));
        assert!(!forward_for(Push(1), Region(1), false, false));
        assert!(!forward_for(Local(1), Photo(1), false, false));
        assert!(!forward_for(Photo(1), Local(1), false, false));
        assert!(!forward_for(Photo(1), Local(1), true, false));
        assert!(!forward_for(Local(1), Local(2), true, false), "the photo window closing");
        assert!(!forward_for(Edit, Local(1), false, false));
        assert!(!forward_for(Local(1), Edit, false, false));
    }

    /// Through the selector: the first frame of a change is the source's
    /// as it showed, the last the target's, to the bit; between them the
    /// bodies are where their path has them.
    #[test]
    fn a_forward_change_starts_and_ends_on_its_skies() {
        for (name, a, b) in pairs() {
            for seconds in [2.5f32, 5.0, 29.0] {
                let (frames, progress) = change(a, b, seconds, true);
                assert_eq!(switched(&env(&frames[0])), switched(&env(&frames[1])), "{name} {seconds}: first");
                assert_eq!(frames[1].sun_rotation, frames[0].sun_rotation);
                assert_eq!(frames[1].moon_rotation, frames[0].moon_rotation);
                let last = frames.last().expect("frames");
                assert_eq!(last.sun_rotation, b.sun_rotation);
                assert!(last.light_handover().is_none());
                assert_eq!(
                    switched(&env(last)),
                    switched(&env(&change(b, b, 1.0, true).0[0])),
                    "{name} {seconds}: last"
                );
                let travel = Travel::new(&a, &b, None);
                for (f, &p) in frames.iter().zip(&progress).skip(1) {
                    if p < 1.0 {
                        assert_eq!(f.sun_rotation, travel.sun.rotation(p), "{name} {p}");
                        assert_eq!(f.moon_rotation, travel.moon.rotation(p), "{name} {p}");
                    }
                }
            }
        }
    }

    /// Still skies through the selector, forward travel on: nothing moves,
    /// no handover, the frame as before to the bit; a day cycle's blend has
    /// no travel (SkyFrame::lerp is untouched).
    #[test]
    fn still_skies_and_day_cycles_are_as_before() {
        for (_, a, _) in pairs() {
            let (on, _) = change(a, a, 5.0, true);
            let (off, _) = change(a, a, 5.0, false);
            for (f, g) in on.iter().zip(&off) {
                assert_eq!(f.sun_rotation, g.sun_rotation);
                assert_eq!(f.moon_rotation, g.moon_rotation);
                assert!(f.light_handover().is_none());
                assert_eq!(switched(&env(f)), switched(&env(g)));
            }
        }
        let (a, b) = (day(), morning());
        let f = a.lerp(&b, 0.5);
        assert_eq!(f.sun_rotation, a.sun_rotation.slerp(b.sun_rotation, 0.5));
        assert!(f.light.is_none());
    }

    /// With forward travel off the change is the one before: the bodies
    /// slerped, the light handed over along the shorter way.
    #[test]
    fn forward_travel_off_is_the_change_as_before() {
        let (a, b) = (day(), morning());
        let (frames, progress) = change(a, b, 5.0, false);
        for (f, &p) in frames.iter().zip(&progress).skip(1) {
            if p < 1.0 {
                let lerped = a.lerp(&b, p);
                assert_eq!(f.sun_rotation, lerped.sun_rotation, "{p}");
                assert_eq!(f.moon_rotation, lerped.moon_rotation, "{p}");
            }
        }
        assert!((eased_progress(0.5) - 0.5).abs() < 1e-6);
    }

    /// The light follows the travelling bodies: the sun's direction while
    /// the sun is the light; it moves by at most its pace a frame (no snap),
    /// its shares by their ramp's; none of the frame's lights steps.
    #[test]
    fn the_light_follows_the_travelling_bodies() {
        let lum = |c: Vec3| c.max(Vec3::ZERO).dot(Vec3::new(0.2126, 0.7152, 0.0722));
        let mut worst_report = Vec::new();
        for (name, a, b) in pairs() {
            for seconds in [2.5f32, 5.0, 29.0] {
                let (frames, progress) = change(a, b, seconds, true);
                let travel = Travel::new(&a, &b, None);
                let w = super::super::light_handover::light_widths(&a, &b, travel.width());
                // the fastest a body moves in a frame, and the share ramps'
                let pace = std::f32::consts::FRAC_PI_2 * (DT as f32) / seconds;
                let body = travel.sun.turn().abs().max(travel.moon.turn().abs()) * pace + 2.0 * pace;
                let ramp = 1.5 * body / w.iter().fold(1.0f32, |m, x| m.min(*x)) + std::f32::consts::TAU * pace;
                let mut prev = env(&frames[0]);
                let mut prev_l = super::super::light_handover::light_of(&frames[0]);
                let mut worst = [0.0f32; 5];
                for (f, &p) in frames.iter().zip(&progress).skip(1) {
                    let e = env(f);
                    let l = super::super::light_handover::light_of(f);
                    if l.0 > 0.0 && p < 0.9 && p > 0.1 {
                        assert!(
                            l.2.distance(f.sun_direction()) < 1e-5,
                            "{name} {seconds} {p}: the sun lights from where it is"
                        );
                    }
                    let turned = prev.sun_dir.angle_between(e.sun_dir);
                    assert!(turned <= body + PI * ramp + 1e-3, "{name} {seconds} {p}: turned {turned}");
                    assert!(
                        (l.0 - prev_l.0).abs() <= ramp + 2.0 * pace + 1e-4,
                        "{name} {seconds} {p}: sun share"
                    );
                    assert!(
                        (l.1 - prev_l.1).abs() <= ramp + 2.0 * pace + 1e-4,
                        "{name} {seconds} {p}: moon share"
                    );
                    let st = |x: f32, y: f32| ((y + 1e-4) / (x + 1e-4)).log2().abs();
                    worst[0] = worst[0].max(turned.to_degrees());
                    worst[1] = worst[1].max(st(lum(prev.sun_color), lum(e.sun_color)));
                    worst[2] = worst[2].max(st(lum(prev.sky.sunlight), lum(e.sky.sunlight)));
                    worst[3] = worst[3].max(st(lum(prev.zenith) + lum(prev.fog_color), lum(e.zenith) + lum(e.fog_color)));
                    // the dome 10 degrees up in the east, as the shaders draw it
                    let dome = |e: &Environment| lum(port::sky_color(Vec3::new(0.98, 0.0, 0.17), &e.sky, true));
                    worst[4] = worst[4].max(st(dome(&prev), dome(&e)));
                    prev = e;
                    prev_l = l;
                }
                worst_report.push(format!(
                    "{name} {seconds} s: turn {:.2} deg, sun {:.3} st, sky light {:.3} st, ambient+haze {:.3} st, dome {:.3} st",
                    worst[0], worst[1], worst[2], worst[3], worst[4]
                ));
                if seconds > 10.0 {
                    assert!(worst[2] < 0.05 && worst[3] < 0.15, "{name}: {worst:?}");
                }
            }
        }
        println!("{}", worst_report.join("\n"));
    }

    /// A grid of skies (the sun and the moon high, low, a hair from the
    /// horizon and below, in several places), changed into each other at
    /// 5 s: the light's direction and shares never snap.
    #[test]
    fn no_light_snaps_over_a_grid_of_changes() {
        let els = [-60.0f32, -4.0, 1.0, 30.0, 75.0];
        let azs = [0.0f32, 100.0, 230.0];
        let mut skies = Vec::new();
        for &s in &els {
            for &az in &azs {
                for &m in &[-40.0f32, 2.0, 50.0] {
                    skies.push(sky((s, az), (m, az + 150.0), false));
                }
            }
        }
        let mut worst = (0.0f32, 0.0f32, String::new());
        for (i, a) in skies.iter().enumerate() {
            for b in skies.iter().skip(i % 7).step_by(7) {
                let travel = Travel::new(a, b, None);
                let w = super::super::light_handover::light_widths(a, b, travel.width());
                let seconds = 5.0f32;
                let pace = std::f32::consts::FRAC_PI_2 * (DT as f32) / seconds;
                let body = travel.sun.turn().abs().max(travel.moon.turn().abs()) * pace + 2.0 * pace;
                let ramp = 1.5 * body / w.iter().fold(1.0f32, |m, x| m.min(*x)) + std::f32::consts::TAU * pace;
                let (frames, _) = change(*a, *b, seconds, true);
                for pair in frames.windows(2) {
                    let (x, y) = (
                        super::super::light_handover::light_of(&pair[0]),
                        super::super::light_handover::light_of(&pair[1]),
                    );
                    let turned = x.2.angle_between(y.2);
                    let share = (x.0 - y.0).abs().max((x.1 - y.1).abs());
                    assert!(turned <= body + PI * ramp + 1e-3, "turned {turned}");
                    assert!(share <= ramp + 2.0 * pace + 1e-4, "share {share}");
                    if turned / (body + PI * ramp) > worst.0 {
                        worst = (
                            turned / (body + PI * ramp),
                            share,
                            format!("{:?} -> {:?}", a.sun_direction(), b.sun_direction()),
                        );
                    }
                }
            }
        }
        println!("worst turn against its bound: {worst:?}");
    }

    /// The hook for a brightness plan: the travelling sun's height at a
    /// progress, and where it is lowest and highest.
    #[test]
    fn the_suns_height_along_the_change() {
        for (name, a, b) in pairs() {
            let t = Travel::new(&a, &b, None);
            assert_eq!(t.sun_height(0.0), a.sun_direction().z, "{name}");
            assert_eq!(t.sun_height(1.0), b.sun_direction().z, "{name}");
            let [low, high] = t.sun_extremes();
            for i in 0..=50 {
                let z = t.sun_height(i as f32 / 50.0);
                // (the extremes are sampled: within a hair between samples)
                assert!(z >= low.1 - 1e-3 && z <= high.1 + 1e-3, "{name} {z} {low:?} {high:?}");
            }
            assert!((t.sun_height(low.0) - low.1).abs() < 1e-6 && (t.sun_height(high.0) - high.1).abs() < 1e-6);
        }
    }

    /// A change begun over a running one starts from the bodies and the
    /// light shown.
    #[test]
    fn a_change_over_a_change_starts_where_it_was() {
        let (ida, idb, idc) = (
            uuid::Uuid::from_u128(0xa1),
            uuid::Uuid::from_u128(0xb2),
            uuid::Uuid::from_u128(0xc3),
        );
        let mut sel = EnvSelector::default();
        sel.request_local(ida, SettingsKind::Sky);
        sel.on_settings(ida, Some(Arc::new(Settings::Sky(day()))));
        sel.frame(&input(0.0));
        sel.set_manual_transition(10.0);
        sel.request_local(idb, SettingsKind::Sky);
        sel.on_settings(idb, Some(Arc::new(Settings::Sky(morning()))));
        let mut now = 1.0;
        let mut shown = sel.frame(&input(now)).0;
        while now < 6.0 {
            now += DT;
            shown = sel.frame(&input(now)).0;
        }
        assert!(shown.sun_direction().z < 0.0, "the sun under the horizon half way");
        sel.request_local(idc, SettingsKind::Sky);
        sel.on_settings(idc, Some(Arc::new(Settings::Sky(night()))));
        now += DT;
        let next = sel.frame(&input(now)).0;
        assert_eq!(next.sun_rotation, shown.sun_rotation);
        assert_eq!(next.moon_rotation, shown.moon_rotation);
        let (x, y) = (
            super::super::light_handover::light_of(&shown),
            super::super::light_handover::light_of(&next),
        );
        assert!(
            (x.0 - y.0).abs() < 1e-6 && (x.1 - y.1).abs() < 1e-6 && x.2.distance(y.2) < 1e-5,
            "{x:?} {y:?}"
        );
    }
    /// common.wgsl's terms of the sky's light as the renderer feeds them
    /// (renderer.rs's frame lanes from SkyParams), ported for the tests:
    /// the dome (atmos_eval, sky_color), the haze over a far point
    /// (ll_atmos_core, ll_haze) and a white surface facing up (the HDR
    /// lighting's sun and hemisphere, the classic and linear branches with
    /// ll_ambient_lighting). `mixed`: the travelling branch (each light's
    /// own term at its share) when the frame travels; false, the frame read
    /// as before (one light along the handover's direction).
    mod port {
        use aurora_render::SkyParams;
        use glam::Vec3;

        fn exp3(v: Vec3) -> Vec3 {
            Vec3::from(v.to_array().map(f32::exp))
        }

        fn s2l(c: Vec3) -> Vec3 {
            let f = |x: f32| {
                let x = x.max(0.0);
                if x <= 0.04045 { x / 12.92 } else { ((x + 0.055) / 1.055).powf(2.4) }
            };
            Vec3::new(f(c.x), f(c.y), f(c.z))
        }

        fn l2s(x: f32) -> f32 {
            let x = x.max(0.0);
            if x <= 0.0031308 {
                x * 12.92
            } else {
                1.055 * x.powf(1.0 / 2.4) - 0.055
            }
        }

        fn travels(s: &SkyParams, mixed: bool) -> bool {
            mixed && s.travel_shares().is_some()
        }

        fn light_atten(s: &SkyParams) -> Vec3 {
            (s.blue_density + Vec3::splat(s.haze_density * 0.25)) * (s.density_multiplier * s.max_y)
        }

        fn dome_point(d: Vec3, s: &SkyParams) -> Vec3 {
            let r = s.dome_radius.max(100.0);
            let h = s.dome_offset * r;
            let b = h * d.z;
            let t = -b + (b * b - (h * h - r * r)).max(0.0).sqrt();
            d * t
        }

        /// atmos_eval's haze colour (not for clouds).
        pub fn atmos(dir: Vec3, s: &SkyParams, mixed: bool) -> Vec3 {
            let d = dir.normalize();
            let mut rel = dome_point(d, s) + Vec3::new(0.0, 0.0, 50.0);
            let max_y = s.max_y;
            if rel.z > 0.0 {
                rel *= max_y / rel.z;
            }
            if rel.z < 0.0 {
                rel *= -32000.0 / rel.z;
            }
            let rel_norm = rel.normalize();
            let rel_len = rel.length();
            let ln = s.light_norm;
            let atten = light_atten(s);
            let mut combined = (s.blue_density.abs() + Vec3::splat(s.haze_density.abs())).max(Vec3::splat(1e-6));
            let blue_w = s.blue_density / combined;
            let haze_w = Vec3::splat(s.haze_density) / combined;
            let up = rel_norm.z.max(0.0);
            let sunlight = if travels(s, mixed) {
                s.travel_sky_light(|n| exp3(-atten / (up + n.z).max(1e-6))).unwrap_or(Vec3::ZERO)
            } else {
                s.sunlight * exp3(-atten / (up + ln.z).max(1e-6))
            };
            combined = exp3(-combined * (rel_len * s.density_multiplier));
            let glow_norm = if travels(s, mixed) {
                aurora_render::travel_light::norm(s.sun_dir)
            } else {
                ln
            };
            let mut glow = ((1.0 - d.dot(glow_norm)).max(0.001) * s.glow.x).powf(s.glow.z);
            let sun_w = s.handover.map_or(1.0, |h| h[0]);
            let factor = s.sun_moon_glow_factor;
            glow = if sun_w < 1.0 {
                sun_w * (glow + 0.25)
            } else if factor < 1.0 {
                0.0
            } else {
                factor * (glow + 0.25)
            };
            let amb = s.ambient;
            let mut color = s.blue_horizon * blue_w * (sunlight + amb) + Vec3::splat(s.haze_horizon) * haze_w * (sunlight * glow + amb);
            color *= Vec3::ONE - combined;
            let ambient = amb + (Vec3::ONE - amb).max(Vec3::ZERO) * s.cloud_shadow * 0.5;
            let lit = sunlight * (1.0 - s.cloud_shadow).max(0.0);
            let below = s.blue_horizon * blue_w * (lit + ambient) + Vec3::splat(s.haze_horizon) * haze_w * (lit * glow + ambient);
            let ch = combined.powf(0.5);
            color + (below - color) * (Vec3::ONE - ch.powf(0.5))
        }

        /// sky_color: the dome's radiance along `dir`.
        pub fn sky_color(dir: Vec3, s: &SkyParams, mixed: bool) -> Vec3 {
            s2l((atmos(dir, s, mixed) * 2.0).clamp(Vec3::ZERO, Vec3::splat(5.0))) * s.hdr_scale
        }

        fn haze_glow(rel_norm: Vec3, norm: Vec3, light: Vec3, s: &SkyParams) -> f32 {
            let g = rel_norm.dot(norm) * light.dot(rel_norm).max(0.0);
            ((1.0 - g).max(0.001) * s.glow.x).powf(s.glow.z).clamp(-100000.0, 100000.0) + 0.25
        }

        /// ll_atmos's sunlit, additive and attenuation over a point `rel`
        /// from the camera (world axes), `light` the frame's light
        /// direction (Environment::sun_dir).
        pub fn haze(rel: Vec3, s: &SkyParams, light: Vec3, mixed: bool) -> (Vec3, Vec3, Vec3) {
            let mut rel = rel;
            if rel.z.abs() > s.max_y {
                rel *= s.max_y / rel.z.abs();
            }
            let rel_norm = (rel + Vec3::Z * 1e-6).normalize();
            let len = rel.length();
            let atten = light_atten(s);
            let combined = (s.blue_density + Vec3::splat(s.haze_density)).max(Vec3::splat(1e-6));
            let blue_w = s.blue_density / combined;
            let haze_w = Vec3::splat(s.haze_density) / combined;
            let travel = travels(s, mixed);
            let sunlight = if travel {
                s.travel_objects_light(atten).unwrap_or(Vec3::ZERO)
            } else {
                s.object_sunlight * exp3(-atten / s.light_norm.z.max(1e-6))
            };
            let far = exp3(-combined * (len * s.density_multiplier * s.distance_multiplier));
            let glow = match s.travel_shares().filter(|_| travel) {
                Some(w) => {
                    let n = s.travel_norms();
                    w[0] * haze_glow(rel_norm, n[0], s.sun_dir, s)
                        + w[1] * s.moon_brightness * 0.25 * haze_glow(rel_norm, n[1], s.moon_dir, s)
                }
                None => haze_glow(rel_norm, s.light_norm, light, s) * s.sun_moon_glow_factor,
            };
            let tmp = s.ambient + (Vec3::ONE - s.ambient) * s.cloud_shadow * 0.5;
            let cs = sunlight * (1.0 - s.cloud_shadow);
            let additive = s.blue_horizon * blue_w * (cs + tmp) + Vec3::splat(s.haze_horizon) * haze_w * (cs * glow + tmp);
            (sunlight, (additive * (Vec3::ONE - far)).min(Vec3::splat(10.0)), far)
        }

        /// A white surface facing up, lit and hazed at `rel` (before the
        /// exposure; no probes, shadows or occlusion).
        pub fn ground(rel: Vec3, e: &super::Environment, mixed: bool) -> Vec3 {
            let s = &e.sky;
            let (sunlit, additive, far) = haze(rel, s, e.sun_dir, mixed);
            let nl = e.sun_dir.z.max(0.0);
            let lit = if !s.classic && !s.no_post {
                e.sun_color / 3.0 * nl + e.zenith
            } else {
                let [gs, ga] = aurora_render::sky_mode::classic_gains(s);
                let sunlit = sunlit * gs;
                let tmp = (s.ambient + (Vec3::ONE - s.ambient) * s.cloud_shadow * 0.5).max(Vec3::ZERO);
                let amblit = tmp.powf(0.9) * 0.57 * ga;
                let al = if mixed {
                    s.ambient_lighting(Vec3::Z, e.sun_dir)
                } else {
                    let a = e.sun_dir.z.abs().min(1.0) * 0.5;
                    1.0 - a * a
                };
                if s.classic {
                    s2l(amblit * al * 0.9 + sunlit * (l2s(nl.powf(1.2)) * 1.35 * 0.7)) * 1.1
                } else {
                    Vec3::splat(s2l(amblit * al).dot(Vec3::new(0.2126, 0.7152, 0.0722))) + nl * s2l(sunlit)
                }
            };
            lit * far + s2l(additive * 2.0) * s.hdr_scale
        }
    }

    /// The places the port looks at: the dome at five heights in eight
    /// directions, and the ground 300 m away in eight directions.
    fn probes_of(e: &Environment, mixed: bool) -> Vec<f32> {
        let lum = |c: Vec3| c.max(Vec3::ZERO).dot(Vec3::new(0.2126, 0.7152, 0.0722)).max(1e-7);
        let mut out = Vec::new();
        for k in 0..8 {
            let az = k as f32 * std::f32::consts::FRAC_PI_4;
            for el in [3.0f32, 10.0, 25.0, 50.0, 85.0] {
                let (c, s) = (el.to_radians().cos(), el.to_radians().sin());
                out.push(lum(port::sky_color(Vec3::new(az.cos() * c, az.sin() * c, s), &e.sky, mixed)));
            }
            out.push(lum(port::ground(Vec3::new(az.cos() * 300.0, az.sin() * 300.0, -10.0), e, mixed)));
        }
        out
    }

    /// Over a change: each place's largest step a frame (stops) inside it,
    /// where it is (progress), and whether every step ramps (within `ramp`
    /// times the larger of its neighbours, 0.01 stop aside). The steps into
    /// the change and out of it are left to [`end_steps`].
    fn port_steps(a: SkyFrame, b: SkyFrame, seconds: f32, mixed: bool, ramp: f32) -> (f32, f32, bool) {
        let (frames, progress) = change(a, b, seconds, true);
        let vals: Vec<Vec<f32>> = frames.iter().map(|f| probes_of(&env(f), mixed)).collect();
        let (mut worst, mut at, mut ramps) = (0.0f32, 0.0f32, true);
        for k in 0..vals[0].len() {
            let st: Vec<f32> = vals
                .windows(2)
                .zip(progress.windows(2))
                .map(|(w, p)| {
                    if p[0] > 0.0 && p[1] < 1.0 {
                        (w[1][k] / w[0][k]).log2().abs()
                    } else {
                        0.0
                    }
                })
                .collect();
            for (i, &x) in st.iter().enumerate() {
                if x > worst {
                    (worst, at) = (x, progress[i + 1]);
                }
                let nb = [i.wrapping_sub(1), i + 1]
                    .iter()
                    .filter_map(|&j| st.get(j))
                    .fold(0.0f32, |m, &y| m.max(y));
                if x > 0.01 && x > ramp * nb {
                    ramps = false;
                }
            }
        }
        (worst, at, ramps)
    }

    /// The largest step of any place into a change and out of it, with the
    /// bodies travelling or not.
    fn end_steps(a: SkyFrame, b: SkyFrame, seconds: f32, forward: bool) -> f32 {
        let (frames, progress) = change(a, b, seconds, forward);
        let vals: Vec<Vec<f32>> = frames.iter().map(|f| probes_of(&env(f), true)).collect();
        let mut worst = 0.0f32;
        for (w, p) in vals.windows(2).zip(progress.windows(2)) {
            if p[0] <= 0.0 || p[1] >= 1.0 {
                worst = w[0].iter().zip(&w[1]).fold(worst, |m, (x, y)| m.max((y / x).log2().abs()));
            }
        }
        worst
    }

    /// The pairs the captures measure: midday to morning, the owner's night
    /// to day and back, dusk to night.
    fn measured() -> Vec<(&'static str, SkyFrame, SkyFrame)> {
        vec![
            ("midday-morning", day(), morning()),
            ("night-day", night(), day()),
            ("day-night", day(), night()),
            ("dusk-night", dusk(), night()),
        ]
    }

    /// The port of the shaders' terms along each measured change, at 60
    /// frames a second, at its worst place (the dome 3 degrees up toward a
    /// low sun, a few degrees off the GPU captures' regions): read with
    /// one light along the handover's direction and narrow smoothstep
    /// ramps, the routing this pass replaced, it steps 0.2 to 0.3 stop a
    /// frame at 29 s; each light's own term at its share, with the ramps of
    /// now, keeps every place inside the change under 0.1 stop a frame at
    /// 29 s and ramps at 5 and 2.5 s. The steps into the change and out of
    /// it are those of the change without travel (patch 123's, up to 0.16
    /// stop on the dome's foot at dusk), with the bodies' first and last
    /// motion (under 0.01 stop at 2.5 s).
    #[test]
    fn the_sky_terms_of_each_light_do_not_step() {
        let mut report = Vec::new();
        for (name, a, b) in measured() {
            super::super::light_handover::TUNE_FOR_TEST.with(|t| t.set(Some([0.03, 0.0, 0.0])));
            let before = port_steps(a, b, 29.0, false, 3.0);
            super::super::light_handover::TUNE_FOR_TEST.with(|t| t.set(None));
            report.push(format!("{name} 29 s with one light: {:.3} st at p {:.3}", before.0, before.1));
            for seconds in [29.0f32, 5.0, 2.5] {
                let now = port_steps(a, b, seconds, true, 2.5);
                let ends = (end_steps(a, b, seconds, true), end_steps(a, b, seconds, false));
                report.push(format!(
                    "{name} {seconds} s: {:.3} st at p {:.3}, ramps {}, ends {:.3} (without travel {:.3})",
                    now.0, now.1, now.2, ends.0, ends.1
                ));
            }
        }
        println!("{}", report.join("\n"));
        for (name, a, b) in measured() {
            let (worst, at, _) = port_steps(a, b, 29.0, true, 2.5);
            assert!(worst < 0.1, "{name} 29 s: {worst} at {at}");
            for seconds in [29.0f32, 5.0, 2.5] {
                let (_, _, ramps) = port_steps(a, b, seconds, true, 2.5);
                assert!(seconds > 10.0 || ramps, "{name} {seconds} s");
                let (with, without) = (end_steps(a, b, seconds, true), end_steps(a, b, seconds, false));
                assert!(with <= without + 0.01, "{name} {seconds} s ends: {with} {without}");
            }
        }
    }

    /// Each light's own term at its whole share is its Legacy term: a still
    /// sky lit by the sun, by the moon or by nothing, read as travelling at
    /// that light's whole share, is the sky as the Legacy choice lights it.
    #[test]
    fn each_light_alone_is_its_legacy_term() {
        for (k, shares) in [(day(), [1.0, 0.0]), (night(), [0.0, 1.0]), (dark_night(), [0.0, 0.0])] {
            let legacy = env(&k);
            let mut whole = env(&k);
            whole.sky.travel = true;
            whole.sky.handover = Some(shares);
            for (x, y) in probes_of(&whole, true).iter().zip(probes_of(&legacy, false)) {
                assert!((x / y - 1.0).abs() < 1e-4, "{shares:?}: {x} {y}");
            }
        }
    }
}
