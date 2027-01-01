// aurora-local-patch: sea-local-ideas-crossing-file
//! The sea across a region crossing or a teleport (local patch set). A
//! region's wind is all zero until its first LayerData wind patch arrives:
//! read as such, the sea died down and rose again. The wind of the region
//! left is held until the new one is in; the wind sea's and the swell's
//! speeds then go to its own over the Sea page's transition time, their
//! directions turning as slowly as ever. A region that never sends a wind
//! keeps the old one.

use glam::Vec2;

use crate::water_sea::SeaDriver;
use crate::water_sea_hand::paced;

/// The sea's way from one region's wind to the next one's.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Crossing {
    /// The region whose wind is in use, and that wind (m/s).
    from: Option<(u64, Vec2)>,
    /// Another region's wind is in, to be gone to.
    due: bool,
    /// Under way: the wind sea's and the swell's speeds it started from, and
    /// how far it has gone (0..1).
    ramp: Option<(f32, f32, f32)>,
    /// The region and whether its wind was in, as last logged.
    told: Option<(u64, bool)>,
}

impl Crossing {
    /// The wind the sea takes from the agent's `region`: its own (`wind`,
    /// none until its first message), the last one held until then. `used`:
    /// the sea is raised by the region's wind (not by the weather's or one of
    /// its own).
    fn wind(&mut self, region: Option<u64>, wind: Option<Vec2>, used: bool) -> Vec2 {
        let Some(region) = region else {
            // (logged out: nothing to hold for the next session)
            *self = Self::default();
            return Vec2::ZERO;
        };
        let told = Some((region, wind.is_some()));
        if self.told != told {
            self.told = told;
            let state = match (wind, self.from) {
                (Some(_), _) => "known",
                (None, Some(_)) => "held",
                (None, None) => "not in yet",
            };
            log::debug!("water sea: region {region:x}, wind {state}");
        }
        if let Some(wind) = wind {
            self.due |= self.from.is_some_and(|(from, _)| from != region);
            self.from = Some((region, wind));
        }
        if !used {
            self.due = false;
            self.ramp = None;
        }
        self.from.map_or(Vec2::ZERO, |(_, wind)| wind)
    }

    /// `speed` and `swell` on their way to `target` over `seconds` (0: at
    /// once), in place of the driver's own ease of this frame. `dt` 0, a new
    /// clock: the driver has taken the wind as it is.
    pub(crate) fn ease(&mut self, dt: f32, seconds: f32, target: f32, speed: &mut f32, swell: &mut f32) {
        let due = std::mem::take(&mut self.due);
        if dt <= 0.0 {
            self.ramp = None;
            return;
        }
        if due {
            self.ramp = Some((*speed, *swell, 0.0));
        }
        let Some((from, from_swell, gone)) = self.ramp else {
            return;
        };
        let gone = if seconds > 0.0 { gone + dt / seconds } else { 1.0 };
        let w = paced(gone);
        *speed = from + (target - from) * w;
        *swell = from_swell + (target - from_swell) * w;
        self.ramp = (gone < 1.0).then_some((from, from_swell, gone));
    }
}

impl SeaDriver {
    /// The region's wind as this sea takes it (`Crossing::wind`).
    pub fn region_wind(&mut self, region: Option<u64>, wind: Option<Vec2>, used: bool) -> Vec2 {
        self.crossing.wind(region, wind, used)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WEST: Vec2 = Vec2::new(10.0, 0.0);
    const NORTH: Vec2 = Vec2::new(0.0, 3.0);

    #[test]
    fn a_wind_not_yet_in_is_held_and_a_calm_one_taken() {
        let mut c = Crossing::default();
        assert_eq!(c.wind(Some(1), None, true), Vec2::ZERO);
        assert_eq!(c.wind(Some(1), Some(WEST), true), WEST);
        assert!(!c.due, "the first wind of all is nothing to cross to");
        assert_eq!(c.wind(Some(2), None, true), WEST);
        assert!(!c.due);
        assert_eq!(c.wind(Some(2), Some(Vec2::ZERO), true), Vec2::ZERO);
        assert!(c.due);
        // logged out: nothing held over
        assert_eq!(c.wind(None, None, true), Vec2::ZERO);
        assert_eq!(c.wind(Some(3), None, true), Vec2::ZERO);
    }

    #[test]
    fn the_new_wind_is_reached_within_the_transition_time_without_a_jump() {
        let mut c = Crossing::default();
        c.wind(Some(1), Some(WEST), true);
        c.wind(Some(2), Some(NORTH), true);
        let (mut speed, mut swell) = (10.0_f32, 9.0_f32);
        let dt = 0.05;
        for frame in 1..=101 {
            let (was, was_swell) = (speed, swell);
            c.ease(dt, 5.0, 3.0, &mut speed, &mut swell);
            assert!(
                (speed - was).abs() < 0.2 && (swell - was_swell).abs() < 0.2,
                "frame {frame}: {was} to {speed}"
            );
        }
        assert_eq!((speed, swell), (3.0, 3.0));
        assert!(c.ramp.is_none());
    }

    #[test]
    fn no_transition_time_takes_the_wind_at_once_and_an_unused_one_not_at_all() {
        let mut c = Crossing::default();
        c.wind(Some(1), Some(WEST), true);
        c.wind(Some(2), Some(NORTH), true);
        let (mut speed, mut swell) = (10.0, 10.0);
        c.ease(0.016, 0.0, 3.0, &mut speed, &mut swell);
        assert_eq!((speed, swell), (3.0, 3.0));
        // the weather raises this sea: its own ease, nothing of ours
        c.wind(Some(3), Some(WEST), false);
        c.ease(0.016, 5.0, 8.0, &mut speed, &mut swell);
        assert_eq!((speed, swell), (3.0, 3.0));
    }

    #[test]
    fn the_sea_runs_on_across_a_crossing_and_ends_at_the_new_wind() {
        let mut sea = SeaDriver::default();
        let mut t = 0.0_f32;
        let mut step = |sea: &mut SeaDriver, region: u64, wind: Option<Vec2>| {
            t += 0.05;
            let wind = sea.region_wind(Some(region), wind, true);
            sea.advance(t, wind, Vec2::ZERO).wind[2]
        };
        let before = step(&mut sea, 1, Some(WEST));
        // the new region has sent nothing yet, for 20 s
        for _ in 0..400 {
            let speed = step(&mut sea, 2, None);
            assert!((speed - before).abs() < 1e-3, "the sea died down: {speed}");
        }
        let mut speed = before;
        for _ in 0..(5.0_f32 / 0.05) as u32 {
            speed = step(&mut sea, 2, Some(NORTH));
        }
        // the default transition time, 4 s
        assert!((speed - 3.0).abs() < 1e-3, "{speed}");
    }
}
