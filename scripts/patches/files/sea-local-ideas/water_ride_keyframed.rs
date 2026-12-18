//! Moving linksets without physics ride the wind's sea (local patch set).
//!
//! The sea's riders are the physical linksets floating at the water
//! (water_ride.rs). A keyframed boat or raft is not physical and has no flag
//! of its own: a root the simulator reports with a velocity is one. A boat a
//! script moves step by step has no velocity either: a root found at another
//! place than at the last scan is one too. Both are held as moving for a
//! few seconds after they stop, so that the pause between two keyframes or
//! two steps does not drop them flat. With the saved switch
//! `water_effects.ocean_ride` on, such a root is a candidate like a physical
//! one, and everything else (the hull, the sea read under it, the easing,
//! the avatars on its deck) is the sea's own. Drawing only.
// aurora-local-patch: sea-local-ideas-keyframed-file

use glam::Vec3;
use std::collections::HashMap;
use uuid::Uuid;

/// A root moving faster than this is keyframed motion (m/s).
const MOVING: f32 = 0.02;
/// How long a root that stopped still counts as moving (s).
const HOLD: f32 = 5.0;
/// A root this far from where the last scan found it was moved (m).
const STEPPED: f32 = 0.01;
/// Roots further than this from the water are not followed (m).
const BAND: f32 = 40.0;
/// The most the sea heaves a floating object with the switch on (m): above
/// the highest sea the hand can ask for (upstream's 6 m is for the wind's).
const HEAVE_RIDE: f32 = 30.0;

/// The keyframed roots seen moving, by full id, and when.
#[derive(Debug, Default)]
pub struct Keyframed {
    /// The saved switch, set each frame before the rides advance.
    pub on: bool,
    moved: HashMap<Uuid, f32>,
    /// Where each root near the water was at the last scan, and when.
    places: HashMap<Uuid, (Vec3, f32)>,
}

impl Keyframed {
    /// Whether the non-physical root `id`, moving at `speed` at `time`, may
    /// ride. `place`: where the simulator has it (in its region), `water`:
    /// the water's height.
    pub fn rides(&mut self, id: Uuid, speed: f32, place: Vec3, water: f32, time: f32) -> bool {
        if !self.on {
            return false;
        }
        let stepped = place.is_finite()
            && (place.z - water).abs() < BAND
            && self
                .places
                .insert(id, (place, time))
                .is_some_and(|(last, _)| last.distance(place) > STEPPED);
        if stepped || (speed.is_finite() && speed > MOVING) {
            self.moved.insert(id, time);
            return true;
        }
        self.moved.get(&id).is_some_and(|at| (0.0..HOLD).contains(&(time - *at)))
    }

    /// Before a scan: the roots that stopped long ago are forgotten (all of
    /// them with the switch off).
    pub fn forget(&mut self, time: f32) {
        let on = self.on;
        self.moved.retain(|_, at| on && (0.0..HOLD).contains(&(time - *at)));
        self.places.retain(|_, (_, at)| on && (0.0..HOLD).contains(&(time - *at)));
    }

    /// The most the sea heaves a floating object (m), `upstream` with the
    /// switch off.
    pub fn heave_most(&self, upstream: f32) -> f32 {
        if self.on { HEAVE_RIDE } else { upstream }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_moving_root_rides_and_is_held_a_while_after_it_stops() {
        let id = Uuid::from_u128(7);
        let mut k = Keyframed {
            on: true,
            ..Default::default()
        };
        assert!(!k.rides(id, 0.0, Vec3::ZERO, 0.0, 1.0), "never seen moving");
        assert!(!k.rides(id, 0.01, Vec3::ZERO, 0.0, 1.0), "slower than the threshold");
        assert!(k.rides(id, 0.5, Vec3::ZERO, 0.0, 2.0));
        assert!(k.rides(id, 0.0, Vec3::ZERO, 0.0, 6.9), "held after it stopped");
        assert!(!k.rides(id, 0.0, Vec3::ZERO, 0.0, 7.1), "then at rest");
        assert!(!k.rides(id, f32::NAN, Vec3::ZERO, 0.0, 8.0));
    }

    #[test]
    fn a_root_a_script_moves_step_by_step_rides_and_one_far_from_the_water_does_not() {
        let id = Uuid::from_u128(8);
        let mut k = Keyframed {
            on: true,
            ..Default::default()
        };
        let water = 20.0;
        let at = |x: f32| Vec3::new(x, 0.0, 20.3);
        assert!(!k.rides(id, 0.0, at(0.0), water, 1.0), "first seen: not moved");
        assert!(!k.rides(id, 0.0, at(0.0), water, 1.5), "at the same place");
        assert!(k.rides(id, 0.0, at(0.4), water, 2.0), "stepped, with no velocity");
        assert!(k.rides(id, 0.0, at(0.4), water, 6.5), "held after its last step");
        assert!(!k.rides(id, 0.0, at(0.4), water, 7.5), "then at rest");
        // a lift in a tower, a car on a bridge: not followed
        let high = |x: f32| Vec3::new(x, 0.0, 90.0);
        assert!(!k.rides(id, 0.0, high(0.0), water, 20.0));
        assert!(!k.rides(id, 0.0, high(5.0), water, 20.5));
        assert_eq!(k.heave_most(6.0), 30.0);
        k.on = false;
        assert_eq!(k.heave_most(6.0), 6.0);
    }

    #[test]
    fn nothing_rides_with_the_switch_off_and_old_roots_are_forgotten() {
        let id = Uuid::from_u128(7);
        let mut k = Keyframed::default();
        assert!(!k.rides(id, 3.0, Vec3::ZERO, 0.0, 1.0));
        k.on = true;
        assert!(k.rides(id, 3.0, Vec3::ZERO, 0.0, 1.0));
        k.forget(3.0);
        assert!(k.rides(id, 0.0, Vec3::ZERO, 0.0, 3.0), "still held");
        k.forget(9.0);
        assert!(k.moved.is_empty());
        assert!(k.rides(id, 3.0, Vec3::ZERO, 0.0, 10.0));
        k.on = false;
        k.forget(10.0);
        assert!(k.moved.is_empty());
    }
}
