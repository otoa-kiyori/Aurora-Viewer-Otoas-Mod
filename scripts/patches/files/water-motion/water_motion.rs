//! The water's own motion vectors (local patch set).
//!
//! The prepass writes the motion of what it draws; the water is drawn after
//! it and left none, so the upscalers and frame generation moved it by the
//! camera alone, through the depth of the bed under it: with frame
//! generation the scene's objects were interpolated by their motion and
//! the sea by optical flow only, and the water seemed to run at half the
//! frame rate of what stood in it.
//!
//! A pass after the prepass (renderer.rs, `water motion`) draws the water's
//! displaced mesh over the prepass's depth and writes, where the water is
//! the nearest surface, the motion of the long swell: where the vertex was
//! a frame ago is where it is now less what the swell moved it by since
//! (env.wgsl `vs_water_motion`: `water_sea` without the spectrum at this
//! frame's time and at the last one's, with this frame's sea). The wind
//! sea's short waves ride on that motion; their own stays the optical
//! flow's. `AURORA_WATER_MOTION=0` leaves the pass out, to compare.
// aurora-local-patch: water-motion-file

/// Whether the water writes its motion (`AURORA_WATER_MOTION=0`: no; read
/// once).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AURORA_WATER_MOTION").map_or(true, |v| v.trim() != "0"))
}

#[cfg(test)]
mod tests {
    use crate::water_sea::{SeaDriver, SeaPoint};
    use glam::Vec2;

    /// The pass reads where the swell was a frame ago from THIS frame's sea
    /// at the last frame's time. That is the place the last frame drew it
    /// at: the sea handed out each frame keeps the phase of the one before.
    #[test]
    fn this_frames_sea_at_the_last_frames_time_is_the_sea_the_last_frame_drew() {
        let wind = Vec2::new(9.0, 3.0);
        let mut driver = SeaDriver::default();
        let mut sea = driver.advance(0.0, wind, Vec2::ZERO);
        // (run to rest: while the wind's sea still grows the two differ by
        // its growth over a frame)
        for i in 1..=900 {
            sea = driver.advance(i as f32 * 0.1, wind, Vec2::ZERO);
        }
        let at = SeaPoint::open(30.0);
        let mut time = 90.0_f32;
        for step in [0.004_f32, 0.0166, 0.025, 0.05, 0.1] {
            let last = sea;
            let before = time;
            time += step;
            sea = driver.advance(time, wind, Vec2::ZERO);
            for n in 0..40 {
                let p = Vec2::new(n as f32 * 13.7 - 250.0, n as f32 * -7.3 + 90.0);
                let drawn = last.surface(p, before, 4, 0.0, &at);
                let read = sea.surface(p, before, 4, 0.0, &at);
                assert!((drawn - read).abs() < 0.01, "step {step}: {drawn} then {read} at {p}");
                // and it did move since, unless it is flat there
                let now = sea.surface(p, time, 4, 0.0, &at);
                assert!(now.is_finite());
            }
        }
    }
}
