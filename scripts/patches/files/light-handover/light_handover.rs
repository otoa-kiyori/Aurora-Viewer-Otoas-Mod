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

//! The sky's light handing over between the sun, the moon and none during
//! an environment change (local patch set,
//! scripts/patches/999-light-handover.toml).
//!
//! The Legacy Viewer lights the scene by the sun while it is above the
//! horizon, else by the moon while the moon is, else by nothing
//! (LLSettingsSky::getLightDirection, getIsSunUp, getIsMoonUp,
//! getSunMoonGlowFactor and calculateLightSettings's 0.001 moon brightness,
//! indra/llinventory/llsettingssky.cpp; skyV.glsl's 0.7 for the moon and
//! sun_up_factor, atmosphericsFuncs.glsl): the light's direction, the sky's
//! light (the moon's x 0.7), the objects' light, the haze's light, the glow
//! and the rainbow switch in one frame where the sun or the moon crosses
//! its horizon. A still sky is right that way, and so is a day cycle; an
//! environment change that sweeps the sun through the horizon (a night to a
//! day) shows the switch as a step of the whole frame.
//!
//! During an environment change, and only then, the frame carries a
//! [`Handover`] (SkyFrame::light, set by the selector's fade,
//! [`with_handover`]): the share of each light, the sun's and the moon's
//! (the rest the dark's), lerped at the change's progress from each side's
//! own (1 or 0 on a sky that is not changing, the shares shown on a change
//! begun over a running one), and the light's direction, which goes from
//! the source's light to the target's along the shorter great circle at the
//! same progress (not the blended sun's or moon's: those are often opposite
//! each other, and the light then has no way between them). Every value
//! the Legacy choice switches is the shares' mix of what each light gives
//! (world/env.rs): the sky's light (1, 0.7, 0.7), the glow factor (1, the
//! moon brightness x 0.25, 0), the objects' light (1, 1, 0), the rainbow's
//! and the halo's strength (1, 1, 0) and the diffuse light of the haze and
//! the classic lighting (the sun's, the moon's x its brightness x 0.6, the
//! dark's 0.001 x 0.6, along the light). Along a direction below the
//! horizon the sun's and the moon's light is none (their attenuation, exp(-a
//! / z), going to 0 as the direction reaches the horizon): a change between
//! a lit sky and one lit by nothing takes the light below the horizon with
//! no strength, so that the direction's crossing (the traced shadows' and
//! lights' switch, the classic ambient's |n.l|) happens where there is no
//! light to switch. The renderer is told the shares (SkyParams::handover):
//! the sky's and the clouds' glow is the sun's at its share (the Legacy
//! Viewer has none for the moon, the shaders' `glow_factor < 1` select),
//! the sky rays' strength and moon factor follow the shares (app.rs and
//! sky_mode.rs, where the rays' patches are there), and the water
//! caustics lose their gate on the true sun's height (the light already
//! carries the day factor).
//!
//! At the first frame of a change the shares and the direction are the
//! source's, at the last the target's, and a frame that is not changing
//! carries none: still skies, twilight ones included, and day cycles are
//! as before to the bit. A change between two skies lit by the same light
//! carries none either, unless the blended frame itself crosses a horizon
//! on the way (two suns low over opposite horizons): then the shares stay
//! that light and the direction is the blended body's, attenuated to none
//! below the horizon.
//!
//! With the sun and the moon travelling forward during a change (patch
//! 999-moving-sun-moon, world/sky_travel.rs), the light is not handed from
//! one sky's light to the other's once: it follows the travelling bodies
//! ([`travelling`], [`bodies_light`]), the sun's while the travelling sun
//! is up, the moon's while the sun is down and the moon up, none while both
//! are down, and it can cross a horizon twice in one change (midday to
//! morning goes through a sunset and a sunrise). Each crossing is a
//! handover of its own along the bodies' heights, where the light is
//! weakest: the sun's share goes to 0 as it reaches the horizon; the
//! light stays along the sinking sun with no share for a step, then turns
//! from it to the moon (or to the dark's straight down), by way of a point
//! under the horizon, while the moon's share comes in (the sky's dome reads the
//! direction even with no share: it comes back with the share, not in a
//! turn's frames at the horizon); the moon's own crossing the same way. Every step spans a width of height that grows
//! with the path (3 degrees, or 3 % of the bodies' turn), so a fast change
//! hands over in about as many frames as a slow one, narrowed where an end
//! of the change lies nearer a horizon (its own light is then exactly the
//! bodies' light there). The ends are each sky's own light: where it still
//! differs from the bodies' light (the shown light of a change begun over a
//! running one, an end within half a degree of a horizon), the difference
//! fades out with the progress.
//!
//! `AURORA_LIGHT_HANDOVER=0` (a test variable) leaves every change as
//! before, for comparisons in one build.
// aurora-local-patch: light-handover-module

use super::eep::SkyFrame;
use glam::{Quat, Vec3};

/// The light of a frame while an environment change hands it over: the
/// sun's and the moon's shares (the rest the dark's) and its direction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Handover {
    pub sun: f32,
    pub moon: f32,
    /// Towards the light (unit).
    pub dir: Vec3,
    /// The frame's sun and moon rotations when it was handed over: the
    /// handover holds while it keeps them (an editor or the photo window
    /// turning a body makes it a sky of its own light again).
    stamp: [u32; 8],
    /// While the bodies travel through a change (patch 999-moving-sun-moon,
    /// [`travelling`]): the travelling sun's and moon's directions. Every
    /// value the light gives is then each light's own value at its share,
    /// each from its own body (the dark's from straight down), never from
    /// the direction of a light whose share is none: [`Handover::diffuse`],
    /// [`Handover::objects_light`], and the renderer's terms of the sky,
    /// the haze and the ambient (SkyParams::travel). None for a handover
    /// along the shorter way.
    pub bodies: Option<[Vec3; 2]>,
}

fn stamp(sky: &SkyFrame) -> [u32; 8] {
    let (s, m) = (sky.sun_rotation.to_array(), sky.moon_rotation.to_array());
    [s[0], s[1], s[2], s[3], m[0], m[1], m[2], m[3]].map(f32::to_bits)
}

/// The Legacy Viewer's light of a frame: the sun's and the moon's shares
/// (1 or 0) and the direction (LLSettingsSky::getLightDirection).
fn own(sky: &SkyFrame) -> (f32, f32, Vec3) {
    let (sun, moon) = (sky.sun_direction(), sky.moon_direction());
    if sun.z >= 0.0 {
        (1.0, 0.0, sun)
    } else if moon.z >= 0.0 {
        (0.0, 1.0, moon)
    } else {
        (0.0, 0.0, Vec3::NEG_Z)
    }
}

impl SkyFrame {
    /// The frame's handover while it keeps the rotations it was handed
    /// over with; None for a frame lit by its own light.
    pub fn light_handover(&self) -> Option<Handover> {
        self.light.filter(|h| h.stamp == stamp(self))
    }

    /// The frame's light: its handover's, else its own; and whether it is
    /// its own.
    fn light_shares(&self) -> ((f32, f32, Vec3), bool) {
        match self.light_handover() {
            Some(h) => ((h.sun, h.moon, h.dir), false),
            None => (own(self), true),
        }
    }
}

impl Handover {
    /// The dark's share.
    pub fn none(&self) -> f32 {
        (1.0 - self.sun - self.moon).max(0.0)
    }

    /// The share of a light from a body (the objects' light, the rainbow,
    /// the halo).
    pub fn lit(&self) -> f32 {
        self.sun + self.moon
    }

    /// The sky's light factor on its sunlight: 1 from the sun, 0.7 from the
    /// moon or the dark (skyV.glsl's "magic 0.7").
    pub fn sky_scale(&self) -> f32 {
        self.sun + 0.7 * (1.0 - self.sun)
    }

    /// The glow factor (LLSettingsSky::getSunMoonGlowFactor): 1 from the
    /// sun, the moon's brightness x 0.25, 0 from the dark.
    pub fn glow_factor(&self, moon_brightness: f32) -> f32 {
        self.sun + self.moon * moon_brightness * 0.25
    }

    /// The diffuse light of the haze and the classic lighting (world/env.rs
    /// `diffuse`: the sun's, else the moon's x 0.6): `base` the sky's
    /// sunlight x its transmittance, `atten` the attenuation along the
    /// light's path, `lighty` the Legacy Viewer's path length (1 / |z|, at
    /// least 8 float epsilons) which the dark's light takes from below. The
    /// sun's and the moon's take 1 / z: none from below the horizon, going
    /// to none as the light reaches it.
    pub fn diffuse(&self, base: Vec3, atten: Vec3, lighty: f32, moon_brightness: f32) -> Vec3 {
        let along = |l: f32| base * Vec3::from((-atten * l).to_array().map(f32::exp));
        if let Some([sun, moon]) = self.bodies {
            // each light along its own body: the sun's and the moon's over
            // their own heights, the dark's from straight down (1 / |-1|)
            let up = |d: Vec3| 1.0 / d.z.max(f32::EPSILON * 8.0);
            return along(up(sun)) * self.sun
                + along(up(moon)) * (self.moon * moon_brightness * 0.6)
                + along(1.0) * (self.none() * 0.001 * 0.6);
        }
        let lit = 1.0 / self.dir.z.max(f32::EPSILON * 8.0);
        let mut d = along(lit) * (self.sun + self.moon * moon_brightness * 0.6);
        let none = self.none();
        if none > 0.0 {
            d += along(lighty) * (none * 0.001 * 0.6);
        }
        d
    }
}

impl Handover {
    /// While the bodies travel: the objects' light along each body at its
    /// share (world/env.rs, the HDR lighting's sunlight: the sky's light
    /// for objects attenuated along the light, `atten` the attenuation
    /// along the zenith, exp(-atten / z)); None otherwise.
    pub fn objects_light(&self, atten: Vec3) -> Option<Vec3> {
        let [sun, moon] = self.bodies?;
        let along = |d: Vec3| Vec3::from((-atten / d.z.max(1e-6)).to_array().map(f32::exp));
        Some(along(sun) * self.sun + along(moon) * self.moon)
    }
}

/// The direction from `a` to `b` (unit) at `t`, along the shorter great
/// circle; exactly `a` at 0 and `b` at 1. Two opposite directions (the
/// dark's straight down and a moon at the zenith) turn about a horizontal
/// axis, through the horizon.
pub fn turn(a: Vec3, b: Vec3, t: f32) -> Vec3 {
    if t <= 0.0 {
        return a;
    }
    if t >= 1.0 {
        return b;
    }
    let d = a.dot(b).clamp(-1.0, 1.0);
    if d > 0.9999 {
        return a.lerp(b, t).normalize_or(b);
    }
    if d < -0.9999 {
        let axis = a.cross(Vec3::X).normalize_or(a.cross(Vec3::Y).normalize_or(Vec3::Y));
        return (Quat::from_axis_angle(axis, std::f32::consts::PI * t) * a).normalize_or(b);
    }
    let theta = d.acos();
    let s = theta.sin();
    (a * ((1.0 - t) * theta).sin() / s + b * (t * theta).sin() / s).normalize_or(b)
}

/// Whether changes hand the light over (the test variable
/// `AURORA_LIGHT_HANDOVER=0` leaves them as before).
pub fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AURORA_LIGHT_HANDOVER").map_or(true, |v| v.trim() != "0"))
}

/// The handover of `blended`, the selector's blend of `from` into `to` at
/// the change's progress `t`: None at the end (the target alone) and
/// between two skies lit by their own same light, unless the blended frame
/// itself is lit by another.
pub fn handover(blended: &SkyFrame, from: &SkyFrame, to: &SkyFrame, t: f32) -> Option<Handover> {
    if t.is_nan() || t >= 1.0 {
        return None;
    }
    let t = t.max(0.0);
    let ((sa, ma, da), own_a) = from.light_shares();
    let ((sb, mb, db), own_b) = to.light_shares();
    let (sun, moon, dir) = if own_a && own_b && (sa, ma) == (sb, mb) {
        let (s, m, d) = own(blended);
        if (s, m) == (sa, ma) {
            return None;
        }
        // the same light on both sides, another on the blended frame (a
        // body crossing its horizon on the way): that light stays, from
        // where the blended frame has it
        let d = if sa > 0.0 {
            blended.sun_direction()
        } else if ma > 0.0 {
            blended.moon_direction()
        } else {
            d
        };
        (sa, ma, d)
    } else {
        let lf = |x: f32, y: f32| x + (y - x) * t;
        (lf(sa, sb), lf(ma, mb), turn(da, db, t))
    };
    Some(Handover {
        sun,
        moon,
        dir,
        stamp: stamp(blended),
        bodies: None,
    })
}

/// The selector's blended frame with its handover (EnvSelector::frame).
pub fn with_handover(mut blended: SkyFrame, from: &SkyFrame, to: &SkyFrame, t: f32) -> SkyFrame {
    blended.light = if enabled() { handover(&blended, from, to, t) } else { None };
    blended
}

/// A frame's light: its handover's shares and direction, else its own (the
/// Legacy choice); for the records of a change.
pub fn light_of(sky: &SkyFrame) -> (f32, f32, Vec3) {
    sky.light_shares().0
}

/// The light of the bodies where they are (`sun`, `moon`: their
/// directions) while they travel through a change, every horizon crossing
/// handed over along the heights, `w` the heights (sines) of its steps
/// ([`light_widths`]: the sun above and below its horizon, the moon above
/// and below its own). The sun's share rises from 0 at the horizon to 1 at
/// `w[0]` above it, the light along the sun. With the sun below, the light
/// stays along the sinking sun with no share over its first `w[1]` down,
/// turns from it to the moon's (or the dark's straight down) over the next
/// `w[1]`, by way of a point under the horizon between them, with no share
/// either, and the moon's share comes in over the next `w[1]`, along the
/// moon: the direction turns only where no light is (what reads it then,
/// the sky's, the haze's and the ambient's terms, takes each light's own
/// direction, SkyParams::travel), and a light with a share always lights
/// from its body. The moon's share rises from its own horizon over `w[2]`;
/// below it the moon's direction turns to the dark's straight down over
/// `w[3]`. The shares' ramps are [`share_ramp`]s. Away from the horizons it
/// is the Legacy choice exactly: (1, 0, sun), (0, 1, moon), (0, 0, down).
pub fn bodies_light(sun: Vec3, moon: Vec3, w: [f32; 4]) -> (f32, f32, Vec3) {
    bodies_light_shaped(sun, moon, w, travel_tune()[1])
}

/// [`bodies_light`] with the shares' ramp `shape`: 0 a smoothstep, above 0
/// the exponential [`share_ramp`].
pub fn bodies_light_shaped(sun: Vec3, moon: Vec3, w: [f32; 4], shape: f32) -> (f32, f32, Vec3) {
    let ramp = |x: f32, w: f32| {
        let r = (x / w.max(1e-5)).clamp(0.0, 1.0);
        r * r * (3.0 - 2.0 * r)
    };
    let share = |x: f32, w: f32| share_ramp((x / w.max(1e-5)).clamp(0.0, 1.0), shape);
    if sun.z >= 0.0 {
        return (share(sun.z, w[0]), 0.0, sun);
    }
    let (lit, toward) = if moon.z >= 0.0 {
        (share(moon.z, w[2]), moon)
    } else {
        (0.0, turn(moon, Vec3::NEG_Z, ramp(-moon.z, w[3])))
    };
    // the sun's depth over its steps below the horizon: 0 at w[1] down, 1
    // at 3 w[1]; the direction turns over the first half, where no light
    // is, the moon's share comes in over the second, along the moon
    let r = ((-sun.z - w[1]) / (2.0 * w[1]).max(1e-5)).clamp(0.0, 1.0);
    let turned = ramp((2.0 * r).min(1.0), 1.0);
    let dir = if turned <= 0.0 {
        sun
    } else if turned >= 1.0 {
        toward
    } else {
        // by way of a point pulled under the horizon: the sun and the moon
        // are often opposite each other (two bodies on one circle), where
        // the shorter way would flip between over the top and under
        let mid = (sun + toward - Vec3::Z).normalize_or(Vec3::NEG_Z);
        if turned < 0.5 {
            turn(sun, mid, 2.0 * turned)
        } else {
            turn(mid, toward, 2.0 * turned - 1.0)
        }
    };
    (0.0, lit * share_ramp((2.0 * r - 1.0).clamp(0.0, 1.0), shape), dir)
}

/// A light's share over its ramp `r` (0..1, its body's height over the
/// ramp's): `shape` 0, a smoothstep; above 0, the exponential
/// (exp(shape r) - 1) / (exp(shape) - 1), whose stops come in more evenly
/// than a smoothstep's at the foot (where a smoothstep brings most of them
/// in over its first frames) and which is gentler at the top than a
/// steeper exponential (the dome toward a low sun goes with about the
/// share's cube, after the sky's sRGB curve). The default 1.5 keeps the
/// ported dome's step under 0.09 stop a frame along the measured changes
/// at 29 s (sky_travel.rs, the_sky_terms_of_each_light_do_not_step), where
/// 2.8 and the smoothstep give 0.13.
pub fn share_ramp(r: f32, shape: f32) -> f32 {
    if shape <= 0.0 {
        return r * r * (3.0 - 2.0 * r);
    }
    if r >= 1.0 {
        return 1.0;
    }
    ((shape * r).exp() - 1.0) / (shape.exp() - 1.0)
}

/// The travelling handover's tuning: the steps' width as a share of the
/// bodies' turn, the shares' ramp shape ([`share_ramp`]) and whether the
/// default reflection probe cross-fades (1) or not (0, as before) while the
/// bodies travel (scene/probes.rs, patch 999-moving-sun-moon).
/// `AURORA_TRAVEL_TUNE=<width share>,<shape>,<probe fade>` (a test
/// variable) sets them for a launch.
pub fn travel_tune() -> [f32; 3] {
    #[cfg(test)]
    if let Some(t) = TUNE_FOR_TEST.with(std::cell::Cell::get) {
        return t;
    }
    static TUNE: std::sync::OnceLock<[f32; 3]> = std::sync::OnceLock::new();
    *TUNE.get_or_init(|| {
        let mut t = TRAVEL_TUNE;
        if let Ok(v) = std::env::var("AURORA_TRAVEL_TUNE") {
            for (k, x) in v.split(',').take(3).enumerate() {
                if let Ok(x) = x.trim().parse::<f32>()
                    && x.is_finite()
                    && x >= 0.0
                {
                    t[k] = x;
                }
            }
        }
        t
    })
}

#[cfg(test)]
thread_local! {
    /// A test's own [`travel_tune`] (its thread's).
    pub static TUNE_FOR_TEST: std::cell::Cell<Option<[f32; 3]>> = const { std::cell::Cell::new(None) };
}

/// [`travel_tune`]'s values.
pub const TRAVEL_TUNE: [f32; 3] = [0.09, 1.5, 1.0];

/// The heights (sines) of the handover's steps for a change from `from` to
/// `to` ([`bodies_light`]): `width` (radians), narrowed so that each end is
/// past every step it lies by (the end's own light is then the bodies'
/// light, the Legacy choice), down to half a degree for an end nearer a
/// horizon than that.
pub fn light_widths(from: &SkyFrame, to: &SkyFrame, width: f32) -> [f32; 4] {
    let (full, floor) = (width.sin().max(1e-4), 0.5f32.to_radians().sin());
    let mut w = [full; 4];
    for sky in [from, to] {
        let (s, m) = (sky.sun_direction().z, sky.moon_direction().z);
        if s >= 0.0 {
            w[0] = w[0].min(s * 0.999);
        } else {
            w[1] = w[1].min(-s * 0.333);
            if m >= 0.0 {
                w[2] = w[2].min(m * 0.999);
            } else {
                w[3] = w[3].min(-m * 0.999);
            }
        }
    }
    w.map(|x| x.max(floor).min(full))
}

/// The handover of `blended`, the selector's blend of a change whose bodies
/// travel (world/sky_travel.rs) from `from` to `to`, at its progress `t`:
/// the travelling bodies' light ([`bodies_light`], its steps `width`
/// radians of height or narrower, [`light_widths`]), with each end's own
/// light where the bodies' light differs from it at that end (a change
/// begun over a running one, an end within half a degree of a horizon),
/// fading out with the progress; exactly the source's at 0, None from 1
/// (the target alone) and wherever it is the Legacy choice of the frame.
pub fn travelling(blended: &SkyFrame, from: &SkyFrame, to: &SkyFrame, t: f32, width: f32) -> Option<Handover> {
    if t.is_nan() || t >= 1.0 {
        return None;
    }
    let ((sa, ma, da), _) = from.light_shares();
    if t <= 0.0 {
        return from.light_handover().map(|h| Handover {
            stamp: stamp(blended),
            ..h
        });
    }
    let ((sb, mb, db), _) = to.light_shares();
    let w = light_widths(from, to, width);
    let la = bodies_light(from.sun_direction(), from.moon_direction(), w);
    let lb = bodies_light(to.sun_direction(), to.moon_direction(), w);
    let (s, m, d) = bodies_light(blended.sun_direction(), blended.moon_direction(), w);
    let u = 1.0 - t;
    let sun = (s + u * (sa - la.0) + t * (sb - lb.0)).clamp(0.0, 1.0);
    let moon = (m + u * (ma - la.1) + t * (mb - lb.1)).clamp(0.0, 1.0 - sun);
    let mut dir = d;
    if la.2 != da {
        dir = Quat::IDENTITY.slerp(Quat::from_rotation_arc(la.2, da), u) * dir;
    }
    if lb.2 != db {
        dir = Quat::IDENTITY.slerp(Quat::from_rotation_arc(lb.2, db), t) * dir;
    }
    let dir = dir.normalize_or(d);
    if (sun, moon, dir) == own(blended) {
        return None;
    }
    Some(Handover {
        sun,
        moon,
        dir,
        stamp: stamp(blended),
        bodies: Some([blended.sun_direction(), blended.moon_direction()]),
    })
}

/// The selector's blended frame of a change whose bodies travel, with its
/// handover ([`travelling`]; none with `AURORA_LIGHT_HANDOVER=0`).
pub fn with_travelling(mut blended: SkyFrame, from: &SkyFrame, to: &SkyFrame, t: f32, width: f32) -> SkyFrame {
    blended.light = if enabled() {
        travelling(&blended, from, to, t, width)
    } else {
        None
    };
    blended
}

/// The sky rays' source and strength (Settings::directional_rays, patch
/// 114): as before on a sky lit by its own light; during a handover the
/// chosen source is on and its strength follows its share (the sun's, the
/// moon's, or both for the automatic choice).
pub fn rays(settings: &crate::settings::Settings, sky: &aurora_render::SkyParams) -> [f32; 4] {
    match sky.handover {
        None => settings.directional_rays(sky.sun_dir.z >= 0.0, sky.moon_dir.z >= 0.0),
        Some([sun, moon]) => {
            let (mut r, share) = match settings.sky_ray_source {
                1 => (settings.directional_rays(true, false), sun),
                2 => (settings.directional_rays(false, true), moon),
                _ => (settings.directional_rays(true, true), sun + moon),
            };
            r[0] *= share.clamp(0.0, 1.0);
            r
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::eep::{Settings, WaterFrame};
    use super::super::eep_env::{EnvSelector, FrameInput};
    use super::super::env::Environment;
    use super::super::env_select::SettingsKind;
    use super::*;
    use std::sync::Arc;

    /// A sky with its sun and moon at these elevations and azimuths
    /// (degrees, as the environment editor turns them).
    fn sky(sun: (f32, f32), moon: (f32, f32), modern: bool) -> SkyFrame {
        let rot = |(el, az): (f32, f32)| crate::ui::environment::rotation_from(az, el);
        SkyFrame {
            sun_rotation: rot(sun),
            moon_rotation: rot(moon),
            probe_ambiance: if modern { 1.0 } else { 0.0 },
            can_auto_adjust: !modern,
            ..Default::default()
        }
    }

    /// A classic night under a high moon and a modern day, from a viewer's
    /// log, and the same night with the moon set.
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
            moon_rotation: crate::ui::environment::rotation_from(180.0, -45.0),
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
    /// the selector, at 60 frames a second: `a` alone, every frame of the
    /// change, and two past its end.
    fn change(a: SkyFrame, b: SkyFrame, seconds: f32) -> Vec<SkyFrame> {
        let (ida, idb) = (uuid::Uuid::from_u128(0xa1), uuid::Uuid::from_u128(0xb2));
        let mut sel = EnvSelector::default();
        sel.request_local(ida, SettingsKind::Sky);
        sel.on_settings(ida, Some(Arc::new(Settings::Sky(a))));
        let mut frames = vec![sel.frame(&input(0.0)).0];
        sel.set_manual_transition(seconds);
        sel.request_local(idb, SettingsKind::Sky);
        sel.on_settings(idb, Some(Arc::new(Settings::Sky(b))));
        let mut now = 1.0;
        while now < 1.0 + f64::from(seconds) + 3.0 * DT {
            frames.push(sel.frame(&input(now)).0);
            now += DT;
        }
        frames
    }

    fn env(sky: &SkyFrame) -> Environment {
        Environment::from_eep(sky, &WaterFrame::default(), glam::Vec2::ZERO, 96.0)
    }

    /// What the Legacy choice switches, as the frame made it before this
    /// patch (world/env.rs before it): the light, the sky's light, the
    /// objects' light, the glow factor, the rainbow and the halo.
    fn upstream(sky: &SkyFrame) -> (Vec3, Vec3, Vec3, f32, f32, f32) {
        let (sun, moon) = (sky.sun_direction(), sky.moon_direction());
        let (sun_up, moon_up) = (sun.z >= 0.0, moon.z >= 0.0);
        let light = if sun_up {
            sun
        } else if moon_up {
            moon
        } else {
            Vec3::NEG_Z
        };
        let objects = if sun_up || moon_up {
            super::super::env::normalized_light(sky.sunlight)
        } else {
            Vec3::ZERO
        };
        let glow = if sun_up {
            1.0
        } else if moon_up {
            sky.moon_brightness * 0.25
        } else {
            0.0
        };
        let lit = |x: f32| if sun_up || moon_up { x } else { 0.0 };
        (
            light,
            if sun_up { sky.sunlight } else { sky.sunlight * 0.7 },
            objects,
            glow,
            lit(sky.moisture_level),
            lit(sky.ice_level),
        )
    }

    fn switched(e: &Environment) -> (Vec3, Vec3, Vec3, f32, f32, f32) {
        (
            e.sun_dir,
            e.sky.sunlight,
            e.sky.object_sunlight,
            e.sky.sun_moon_glow_factor,
            e.sky.moisture_level,
            e.sky.ice_level,
        )
    }

    fn bits(v: (Vec3, Vec3, Vec3, f32, f32, f32)) -> Vec<u32> {
        let mut out: Vec<u32> = [v.0, v.1, v.2].iter().flat_map(|x| x.to_array()).map(f32::to_bits).collect();
        out.extend([v.3, v.4, v.5].map(f32::to_bits));
        out
    }

    /// A still sky, the sun or the moon a hair or a few degrees from the
    /// horizon included, carries no handover and is the Legacy choice to
    /// the bit, through the selector too.
    #[test]
    fn a_still_sky_is_lit_as_before_to_the_bit() {
        let els = [-90.0, -45.0, -6.0, -3.0, -1.0, -0.2, 0.0, 0.2, 1.0, 3.0, 6.0, 45.0, 90.0];
        for &s in &els {
            for &m in &els {
                for modern in [false, true] {
                    let mut k = sky((s, 30.0), (m, 210.0), modern);
                    k.moisture_level = 0.4;
                    k.ice_level = 0.3;
                    assert!(k.light_handover().is_none());
                    let e = env(&k);
                    assert_eq!(e.sky.handover, None, "{s} {m}");
                    assert_eq!(bits(switched(&e)), bits(upstream(&k)), "{s} {m} {modern}");
                    // shown by the selector, still
                    let frames = change(k, k, 5.0);
                    for f in &frames {
                        assert!(f.light_handover().is_none(), "{s} {m}");
                    }
                }
            }
        }
    }

    /// A day cycle's keyframes do not hand over: its blend is the plain one.
    #[test]
    fn a_day_cycle_blend_carries_no_handover() {
        let f = night().lerp(&day(), 0.5);
        assert!(f.light.is_none());
    }

    /// The first frame of a change is the source's light, the last the
    /// target's, and between them the shares move with the progress and
    /// the direction turns at its pace, both ways, for the moon-up and the
    /// moon-down night, at 5 s and 29 s.
    #[test]
    fn a_change_hands_the_light_over_from_its_source_to_its_target() {
        for (a, b) in [(night(), day()), (day(), night()), (dark_night(), day()), (day(), dark_night())] {
            for seconds in [5.0f32, 29.0] {
                let frames = change(a, b, seconds);
                let (first, last) = (&frames[0], frames.last().expect("frames"));
                assert!(first.light_handover().is_none() && last.light_handover().is_none());
                assert_eq!(bits(switched(&env(first))), bits(upstream(&a)));
                assert_eq!(bits(switched(&env(last))), bits(upstream(&b)));
                // the change's fastest pace: pi / 2 of its linear one (the
                // eased progress), or 1 without it
                let pace = std::f32::consts::FRAC_PI_2 * (DT as f32) / seconds;
                let mut prev = switched(&env(first));
                let mut handed = 0;
                for f in &frames[1..] {
                    let e = env(f);
                    let now = switched(&e);
                    if let Some(h) = f.light_handover() {
                        handed += 1;
                        assert!((0.0..=1.0).contains(&h.sun) && (0.0..=1.0).contains(&h.moon));
                        assert!(h.sun + h.moon <= 1.0 + 1e-6);
                        assert_eq!(e.sky.handover, Some([h.sun, h.moon]));
                    }
                    // the direction turns by at most the angle between the
                    // two lights at the pace (under pi)
                    let turned = prev.0.dot(now.0).clamp(-1.0, 1.0).acos();
                    assert!(turned <= std::f32::consts::PI * pace + 1e-3, "{seconds} s: turned {turned}");
                    // the sky's light, the glow factor, the objects' light:
                    // by their difference between the lights at the pace
                    let span = (b.sunlight - a.sunlight).abs().max_element() + 0.3 * a.sunlight.max(b.sunlight).max_element();
                    assert!((now.1 - prev.1).abs().max_element() <= span * pace + 1e-4, "{seconds} s sky light");
                    assert!((now.3 - prev.3).abs() <= pace + 1e-5, "{seconds} s glow");
                    assert!((now.2 - prev.2).abs().max_element() <= 2.0 * pace + 1e-3, "{seconds} s objects");
                    prev = now;
                }
                assert!(handed > 10, "{seconds} s: {handed} frames handed over");
            }
        }
    }

    /// Every light the frame shades with moves by a fraction of itself a
    /// frame: no step of the classic or the modern lighting's colours, the
    /// haze or the sky's light where the sun crosses the horizon (the
    /// Legacy choice stepped them there), for both nights, both ways, at
    /// 5 s and 29 s; the same frames without their handover (the Legacy
    /// choice) step.
    #[test]
    fn no_light_steps_through_the_change() {
        let lum = |c: Vec3| c.max(Vec3::ZERO).dot(Vec3::new(0.2126, 0.7152, 0.0722));
        let watch = |e: &Environment| {
            [
                lum(e.sun_color) + lum(e.zenith),
                lum(e.zenith),
                lum(e.fog_color),
                lum(e.sky.sunlight),
                lum(e.sun_color) * e.sun_dir.z.max(0.0) + lum(e.horizon),
            ]
        };
        let worst = |frames: &[SkyFrame]| {
            let mut worst = [0.0f32; 5];
            for w in frames.windows(2) {
                let (x, y) = (watch(&env(&w[0])), watch(&env(&w[1])));
                for i in 0..5 {
                    // in stops, above a floor of the night's darkest
                    let step = ((y[i] + 1e-4) / (x[i] + 1e-4)).log2().abs();
                    worst[i] = worst[i].max(step);
                }
            }
            worst
        };
        for (a, b) in [(night(), day()), (day(), night()), (dark_night(), day()), (day(), dark_night())] {
            for seconds in [5.0f32, 29.0] {
                let frames = change(a, b, seconds);
                let w = worst(&frames);
                let bound = if seconds < 10.0 { 0.15 } else { 0.05 };
                assert!(w.iter().all(|w| *w < bound), "{seconds} s: {w:?}");
                let legacy: Vec<SkyFrame> = frames.iter().map(|f| SkyFrame { light: None, ..*f }).collect();
                let l = worst(&legacy);
                assert!(l.iter().any(|w| *w > 0.3), "{seconds} s without: {l:?}");
            }
        }
    }

    /// The blended frame's direction when both sides are lit by the same
    /// light it keeps, and the Legacy choice switches on the way: that light
    /// stays the light, faded below the horizon.
    #[test]
    fn a_body_dipping_on_the_way_stays_the_light() {
        // the sun 5 degrees up, turned 140 degrees about an axis a little off
        // the vertical: 3 degrees up at the end, 2.5 below on the way
        let a = sky((5.0, 0.0), (-40.0, 180.0), false);
        let axis = Vec3::new(0.045, 0.168, 0.985).normalize();
        let b = SkyFrame {
            sun_rotation: Quat::from_axis_angle(axis, 140f32.to_radians()) * a.sun_rotation,
            ..a
        };
        assert!(b.sun_direction().z > 0.0);
        let mut dipped = 0;
        for i in 0..=100 {
            let t = i as f32 / 100.0;
            let f = a.lerp(&b, t);
            let h = handover(&f, &a, &b, t);
            if f.sun_direction().z < 0.0 {
                dipped += 1;
                let h = h.expect("a dip hands over");
                assert_eq!((h.sun, h.moon), (1.0, 0.0));
                assert_eq!(h.dir, f.sun_direction());
            } else {
                assert!(h.is_none(), "{t}");
            }
        }
        assert!(dipped > 0, "the sun does not dip on this path");
    }

    /// A change begun over a running one starts from the shown shares and
    /// direction; an edited body drops them.
    #[test]
    fn a_change_over_a_change_starts_from_the_shown_light() {
        let (a, b) = (night(), day());
        let mid = with_handover(a.lerp(&b, 0.4), &a, &b, 0.4);
        let h = mid.light_handover().expect("handed over");
        assert!((h.sun - 0.4).abs() < 1e-6 && (h.moon - 0.6).abs() < 1e-6);
        // back to the night from there
        let c = night();
        let start = with_handover(mid.lerp(&c, 0.0), &mid, &c, 0.0);
        let s = start.light_handover().expect("handed over");
        assert_eq!((s.sun, s.moon), (h.sun, h.moon));
        assert!(s.dir.distance(h.dir) < 1e-6);
        let half = with_handover(mid.lerp(&c, 0.5), &mid, &c, 0.5);
        let q = half.light_handover().expect("handed over");
        assert!((q.sun - 0.2).abs() < 1e-6 && (q.moon - 0.8).abs() < 1e-6);
        // an editor turns the sun: its own light again
        let mut edited = mid;
        edited.sun_rotation = crate::ui::environment::rotation_from(0.0, 30.0);
        assert!(edited.light_handover().is_none());
        assert_eq!(bits(switched(&env(&edited))), bits(upstream(&edited)));
    }

    /// The direction's way: exact ends, unit, the shorter arc, and opposite
    /// directions (the dark's down and a moon at the zenith) through the
    /// horizon.
    #[test]
    fn the_light_turns_along_the_shorter_way() {
        let (a, b) = (Vec3::Z, Vec3::new(0.3, -0.4, 0.86).normalize());
        assert_eq!(turn(a, b, 0.0), a);
        assert_eq!(turn(a, b, 1.0), b);
        let full = a.angle_between(b);
        for i in 1..20 {
            let t = i as f32 / 20.0;
            let d = turn(a, b, t);
            assert!((d.length() - 1.0).abs() < 1e-5);
            assert!((a.angle_between(d) - full * t).abs() < 1e-4, "{t}");
            assert!(d.z > 0.85);
        }
        let mut prev = Vec3::NEG_Z;
        for i in 1..=40 {
            let d = turn(Vec3::NEG_Z, Vec3::Z, i as f32 / 40.0);
            assert!((d.length() - 1.0).abs() < 1e-5);
            assert!(prev.angle_between(d) < std::f32::consts::PI / 40.0 + 1e-4);
            prev = d;
        }
        assert!(turn(Vec3::NEG_Z, Vec3::Z, 0.5).z.abs() < 1e-5);
        // the sun exactly opposite the moon, the sky's two bodies: the light
        // goes from one to the other over the zenith
        let sun = Vec3::new(0.5, 0.0, 0.866).normalize();
        let moon = Vec3::new(-0.5, 0.0, 0.866).normalize();
        assert!(turn(moon, sun, 0.5).z > 0.99);
    }

    /// The travelling bodies' light: the Legacy choice away from the
    /// horizons, continuous across each crossing (shares and direction),
    /// the direction turning only where no light is.
    #[test]
    fn the_bodies_light_is_continuous_across_the_horizons() {
        let w = [3f32.to_radians().sin(); 4];
        let at = |el: f32, az: f32| crate::ui::environment::rotation_from(az, el) * Vec3::X;
        // away from the horizons: the Legacy choice exactly
        assert_eq!(bodies_light(at(30.0, 0.0), at(50.0, 90.0), w), (1.0, 0.0, at(30.0, 0.0)));
        assert_eq!(bodies_light(at(-30.0, 0.0), at(50.0, 90.0), w), (0.0, 1.0, at(50.0, 90.0)));
        assert_eq!(bodies_light(at(-30.0, 0.0), at(-50.0, 90.0), w), (0.0, 0.0, Vec3::NEG_Z));
        // the sun from 10 degrees up to 30 down, over a moon up, a moon a
        // hair from the horizon and a moon down; then the moon setting
        for moon in [at(40.0, 200.0), at(1.0, 200.0), at(-20.0, 200.0)] {
            let mut prev = bodies_light(at(10.0, 0.0), moon, w);
            for i in 1..=4000 {
                let el = 10.0 - 40.0 * i as f32 / 4000.0;
                let now = bodies_light(at(el, 0.0), moon, w);
                assert!((now.0 - prev.0).abs() < 0.01 && (now.1 - prev.1).abs() < 0.01, "{el}");
                assert!(now.2.angle_between(prev.2) < 0.05, "{el}: {} -> {}", prev.2, now.2);
                // the direction leaves the sun only once no light is left,
                // and is the moon's whenever the moon has a share: it turns
                // only where no light is
                if now.0 > 0.0 {
                    assert!(now.2.distance(at(el, 0.0)) < 1e-6, "{el}");
                }
                if now.1 > 0.0 {
                    assert!(now.2.distance(moon) < 1e-6, "{el}: {} {}", now.2, moon);
                }
                prev = now;
            }
        }
        let mut prev = bodies_light(at(-40.0, 0.0), at(10.0, 200.0), w);
        for i in 1..=4000 {
            let el = 10.0 - 30.0 * i as f32 / 4000.0;
            let now = bodies_light(at(-40.0, 0.0), at(el, 200.0), w);
            assert!((now.1 - prev.1).abs() < 0.01 && now.2.angle_between(prev.2) < 0.05, "{el}");
            prev = now;
        }
        assert_eq!(prev, (0.0, 0.0, Vec3::NEG_Z));
        // the sun and the moon on one circle, passing opposite each other
        // while the light turns: no flip
        let mut prev = bodies_light(at(-6.0, 180.0), at(4.0, 0.0), w);
        for i in 1..=2000 {
            let x = 4.0 * i as f32 / 2000.0;
            let now = bodies_light(at(-6.0 + x * 0.05, 180.0), at(4.0 + x, 0.0), w);
            assert!(now.2.angle_between(prev.2) < 0.01, "{x}: {} -> {}", prev.2, now.2);
            prev = now;
        }
        // the steps narrow to keep each end past them: a dusk 2 degrees up
        // to a night 4 degrees down under a moon 1 degree up
        let rot = |el: f32, az: f32| crate::ui::environment::rotation_from(az, el);
        let a = SkyFrame {
            sun_rotation: rot(2.0, 180.0),
            ..Default::default()
        };
        let b = SkyFrame {
            sun_rotation: rot(-4.0, 180.0),
            moon_rotation: rot(1.0, 0.0),
            ..Default::default()
        };
        let w = light_widths(&a, &b, 9f32.to_radians());
        let sin = |d: f32| d.to_radians().sin();
        assert!((w[0] / sin(2.0) - 1.0).abs() < 2e-3 && (w[1] / (sin(4.0) / 3.0) - 1.0).abs() < 2e-3);
        assert!((w[2] / sin(1.0) - 1.0).abs() < 2e-3 && (w[3] - sin(9.0)).abs() < 1e-6);
        for k in [a, b] {
            let own = super::own(&k);
            assert_eq!(bodies_light(k.sun_direction(), k.moon_direction(), w), own);
        }
        // down to half a degree
        let c = SkyFrame {
            sun_rotation: rot(0.1, 180.0),
            ..Default::default()
        };
        assert!((light_widths(&c, &b, 9f32.to_radians())[0] - sin(0.5)).abs() < 1e-6);
    }

    /// The dark's share, the shares' mixes, and the diffuse light: each
    /// light's own at its share, none from a body's light from below the
    /// horizon.
    #[test]
    fn the_mixes_are_each_lights_own() {
        let h = |sun: f32, moon: f32, dir: Vec3| Handover {
            sun,
            moon,
            dir,
            stamp: [0; 8],
            bodies: None,
        };
        let up = Vec3::new(0.0, 0.6, 0.8);
        assert_eq!(h(1.0, 0.0, up).sky_scale(), 1.0);
        assert!((h(0.0, 1.0, up).sky_scale() - 0.7).abs() < 1e-6);
        assert!((h(0.0, 0.0, up).sky_scale() - 0.7).abs() < 1e-6);
        assert_eq!(h(1.0, 0.0, up).glow_factor(0.5), 1.0);
        assert!((h(0.0, 1.0, up).glow_factor(0.5) - 0.125).abs() < 1e-6);
        assert_eq!(h(0.0, 0.0, up).glow_factor(0.5), 0.0);
        assert!((h(0.3, 0.3, up).none() - 0.4).abs() < 1e-6);
        let (base, atten) = (Vec3::splat(2.0), Vec3::splat(0.2));
        let sun = h(1.0, 0.0, up).diffuse(base, atten, 1.0 / 0.8, 0.5);
        assert!((sun - base * (-0.2f32 / 0.8).exp()).abs().max_element() < 1e-6);
        let moon = h(0.0, 1.0, up).diffuse(base, atten, 1.0 / 0.8, 0.5);
        assert!((moon - sun * 0.3).abs().max_element() < 1e-6);
        // from below the horizon: the bodies give none, the dark its own
        let below = Vec3::new(0.0, 0.6, -0.8);
        assert_eq!(h(0.5, 0.5, below).diffuse(base, atten, 1.0 / 0.8, 0.5), Vec3::ZERO);
        let dark = h(0.0, 0.0, Vec3::NEG_Z).diffuse(base, atten, 1.0, 0.5);
        assert!((dark - base * (-0.2f32).exp() * 0.0006).abs().max_element() < 1e-7);
    }
}
