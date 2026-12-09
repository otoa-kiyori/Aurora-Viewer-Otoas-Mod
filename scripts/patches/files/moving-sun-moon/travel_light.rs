//! The light of the sky while the sun and the moon travel through an
//! environment change (local patch set,
//! scripts/patches/999-moving-sun-moon.toml; the viewer's
//! world/sky_travel.rs and world/light_handover.rs).
//!
//! The Legacy Viewer reads one light: the sun's while it is up, else the
//! moon's, else the dark's from straight down, as its clamped light norm
//! (z at least -0.1, LLEnvironment::getClampedLightNorm). The dome's and
//! the cloud layer's sunlight is attenuated along it (common.wgsl
//! atmos_eval, sky_clouds), so is the haze's (ll_atmos_core), the glow is
//! around it, the ambient takes its |n.l| (ll_ambient_lighting), and so do
//! the water's light factor (renderer.rs `ks`) and the volumetric clouds'
//! light (clouds.rs Lighting). During a travelling change the light is
//! handed over between the three at each horizon crossing
//! (SkyParams::handover, the shares), and the direction it is handed over
//! along turns through places where no light is: read from it, the dome
//! and the far ground stepped with no light to show for it. Here each of
//! those terms is the sum of each light's own term at its share: the sun's
//! from the travelling sun (SkyParams::sun_dir), the moon's from the
//! travelling moon (moon_dir), the dark's from straight down, with each
//! light's own sky factor (1, 0.7, 0.7: skyV.glsl's "magic 0.7"). At a
//! share of 1 it is the Legacy term of that light. The renderer passes the
//! moon's share and the switch in two lanes of the frame that nothing read
//! (sky_horizon.w, sky_zenith.w), the sun's in sun_color.w (patch
//! 999-light-handover). Without a travelling change nothing differs.
// aurora-local-patch: moving-sun-moon-render-module

use crate::types::SkyParams;
use glam::Vec3;

/// The dark's light norm: straight down, clamped.
pub const DARK_NORM: Vec3 = Vec3::new(0.0, 0.0, -0.1);

/// A direction as a light norm (its z at least -0.1).
pub fn norm(d: Vec3) -> Vec3 {
    Vec3::new(d.x, d.y, d.z.max(-0.1))
}

fn exp3(v: Vec3) -> Vec3 {
    Vec3::from(v.to_array().map(f32::exp))
}

impl SkyParams {
    /// While the bodies travel through a change: the sun's, the moon's and
    /// the dark's shares of the light (as common.wgsl `travel_w` reads them
    /// from the frame).
    pub fn travel_shares(&self) -> Option<[f32; 3]> {
        if !self.travel {
            return None;
        }
        let [s, m] = self.handover?;
        let s = s.clamp(0.0, 1.0);
        let m = m.clamp(0.0, 1.0 - s);
        Some([s, m, (1.0 - s - m).max(0.0)])
    }

    /// The sun's, the moon's and the dark's light norms.
    pub fn travel_norms(&self) -> [Vec3; 3] {
        [norm(self.sun_dir), norm(self.moon_dir), DARK_NORM]
    }

    /// While the bodies travel: the sky's light (the dome's and the cloud
    /// layer's sunlight, `sunlight` being its mix at the sun's share,
    /// world/light_handover.rs Handover::sky_scale) along each light, at
    /// its share and with its own factor, `along` the attenuation along a
    /// light norm. None otherwise.
    pub fn travel_sky_light(&self, along: impl Fn(Vec3) -> Vec3) -> Option<Vec3> {
        let w = self.travel_shares()?;
        let n = self.travel_norms();
        let raw = self.sunlight / (w[0] + 0.7 * (1.0 - w[0]));
        Some(raw * (along(n[0]) * w[0] + along(n[1]) * (0.7 * w[1]) + along(n[2]) * (0.7 * w[2])))
    }

    /// While the bodies travel: the objects' light attenuated along each
    /// body at its share (ll_atmos_core's sunlight: `object_sunlight` is
    /// the light at the bodies' shares, the dark's none), `atten` the
    /// attenuation along the zenith. None otherwise.
    pub fn travel_objects_light(&self, atten: Vec3) -> Option<Vec3> {
        let w = self.travel_shares()?;
        let n = self.travel_norms();
        let lit = w[0] + w[1];
        if lit <= 1e-6 {
            return Some(Vec3::ZERO);
        }
        let along = |z: f32| exp3(-atten / z.max(1e-6));
        Some(self.object_sunlight / lit * (along(n[0].z) * w[0] + along(n[1].z) * w[1]))
    }

    /// ambientLighting's factor for a normal `n` (common.wgsl
    /// ll_ambient_lighting): along `light`; while the bodies travel, each
    /// light's own at its share (the dark's from straight down).
    pub fn ambient_lighting(&self, n: Vec3, light: Vec3) -> f32 {
        let along = |l: Vec3| {
            let a = n.dot(l).abs().min(1.0) * 0.5;
            1.0 - a * a
        };
        match self.travel_shares() {
            Some(w) => w[0] * along(self.sun_dir) + w[1] * along(self.moon_dir) + w[2] * along(Vec3::NEG_Z),
            None => along(light),
        }
    }

    /// While the bodies travel: the water's light factor (renderer.rs `ks`,
    /// 1 / the light norm's x of at least 0.3) of each light at its share.
    pub fn travel_water_ks(&self) -> Option<f32> {
        let w = self.travel_shares()?;
        let n = self.travel_norms();
        Some((0..3).map(|i| w[i] / n[i].x.max(0.3)).sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sky(travel: bool, shares: [f32; 2], sun: Vec3, moon: Vec3) -> SkyParams {
        SkyParams {
            travel,
            handover: Some(shares),
            sun_dir: sun,
            moon_dir: moon,
            sunlight: Vec3::new(1.0, 0.9, 0.8) * (shares[0] + 0.7 * (1.0 - shares[0])),
            object_sunlight: Vec3::new(0.9, 0.8, 0.7) * (shares[0] + shares[1]),
            ..Default::default()
        }
    }

    /// At a share of 1 each mix is that light's Legacy term; without a
    /// travelling change there is none; the dark gives the sky its 0.7 and
    /// the objects nothing.
    #[test]
    fn each_light_at_its_whole_share_is_its_own() {
        let sun = Vec3::new(0.3, 0.2, 0.93).normalize();
        let moon = Vec3::new(-0.5, 0.1, 0.86).normalize();
        let atten = Vec3::new(0.2, 0.3, 0.4);
        let along = |n: Vec3| exp3(-atten / (0.4 + n.z).max(1e-6));
        let raw = Vec3::new(1.0, 0.9, 0.8);
        let s = sky(true, [1.0, 0.0], sun, moon);
        assert!((s.travel_sky_light(along).expect("travel") - raw * along(sun)).abs().max_element() < 1e-6);
        let m = sky(true, [0.0, 1.0], sun, moon);
        assert!(
            (m.travel_sky_light(along).expect("travel") - raw * 0.7 * along(moon))
                .abs()
                .max_element()
                < 1e-6
        );
        let d = sky(true, [0.0, 0.0], sun, moon);
        assert!(
            (d.travel_sky_light(along).expect("travel") - raw * 0.7 * along(DARK_NORM))
                .abs()
                .max_element()
                < 1e-6
        );
        assert_eq!(d.travel_objects_light(atten), Some(Vec3::ZERO));
        let k = s.travel_objects_light(atten).expect("travel");
        assert!((k - Vec3::new(0.9, 0.8, 0.7) * exp3(-atten / sun.z)).abs().max_element() < 1e-6);
        assert!(sky(false, [0.5, 0.0], sun, moon).travel_sky_light(along).is_none());
        let up = Vec3::Z;
        assert!((s.ambient_lighting(up, Vec3::NEG_Z) - (1.0 - (0.5 * sun.z).powi(2))).abs() < 1e-6);
        assert!((d.ambient_lighting(up, sun) - 0.75).abs() < 1e-6);
        let off = sky(false, [0.5, 0.0], sun, moon);
        assert!((off.ambient_lighting(up, moon) - (1.0 - (0.5 * moon.z).powi(2))).abs() < 1e-6);
        assert!((d.travel_water_ks().expect("travel") - 1.0 / 0.3).abs() < 1e-5);
    }

    /// The mixes are continuous in the shares.
    #[test]
    fn the_mixes_move_with_the_shares() {
        let sun = Vec3::new(0.9, 0.0, 0.05).normalize();
        let moon = Vec3::new(-0.5, 0.1, 0.86).normalize();
        let along = |n: Vec3| exp3(-Vec3::splat(0.3) / (0.2 + n.z).max(1e-6));
        let mut prev: Option<Vec3> = None;
        for i in 0..=200 {
            let s = i as f32 / 200.0;
            let v = sky(true, [s, 0.0], sun, moon).travel_sky_light(along).expect("travel");
            if let Some(p) = prev {
                assert!((v - p).abs().max_element() < 0.02, "{s}");
            }
            prev = Some(v);
        }
    }
}
