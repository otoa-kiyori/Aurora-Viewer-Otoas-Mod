//! Follow the slope (local patch set, an Aurora feature): the third-person
//! follow camera swings around the point it looks at so that it keeps its
//! height over the ground under the avatar. Climbing, it drops behind and
//! looks up; descending, it rises and looks down. The distance to that point
//! is unchanged, and the camera's wall and ground rules run afterwards.
//!
//! Two slopes, both along the camera's horizontal viewing direction:
//! - G, the ground: five samples over 4 m around the feet, one straight line
//!   through them (least squares), so stairs read as a slope and a kerb as a
//!   small angle;
//! - B, the body of a vehicle one sits on (a sat-on object that is physical
//!   or has moved), with "Use the vehicle's tilt".
//!
//! The wanted tilt is the power times the steeper of the two. The seated
//! camera and a seat's own camera already turn with the whole seat rotation
//! (`Camera::frame_rotation`, `Camera::sit_camera_point`), so they only get
//! what goes beyond B; a script's follow camera stays level and gets all of
//! it. Never in mouselook, flycam, the free camera, a Director track, VR, a
//! fixed capture view or an Alt-camera.
//!
//! Drawing only: nothing new is sent, and the camera report carries the
//! final camera as for any camera movement. Off (the default) the camera is
//! the one of today, bit for bit.
// aurora-local-patch: follow-slope-module

use std::cell::Cell;
use std::time::{Duration, Instant};

use glam::{Quat, Vec2, Vec3};
use uuid::Uuid;

use super::{Camera, CameraMode, CameraSettings, FrameInput, interpolant};
use crate::build::edits::FLAGS_USE_PHYSICS;
use crate::scene::Scene;
use crate::world::World;

/// The strongest setting of the power slider.
pub const POWER_MAX: f32 = 2.0;
/// The ground samples, metres along the view from the feet.
const OFFSETS: [f32; 5] = [-2.0, -1.0, 0.0, 1.0, 2.0];
/// About a third of a second to take on a change.
const EASE_HALF_LIFE: f32 = 0.1;
/// Seconds after the last orbit or zoom input before the swing returns.
const HAND_RELEASE: f32 = 0.3;
/// How far under the feet the ground still counts: more, and the avatar is
/// in the air.
const REACH_FOOT: f32 = 0.7;
/// The same from a seated avatar, which sits above the bottom of the vehicle.
const REACH_SEATED: f32 = 2.5;
/// A sample's ray starts this far above the feet.
const PROBE_ABOVE: f32 = 1.5;
/// A seat that moved this far since the avatar sat on it is a vehicle.
const MOVED: f32 = 1.0;
/// Time a frame may spend on ground samples; at least one is taken.
const BUDGET: Duration = Duration::from_micros(50);
/// The view's elevation the camera may reach (`Camera::pitch_by`: 5° to 179°
/// from straight up).
const ELEVATION: (f32, f32) = (-89.0, 85.0);
/// No ground or vehicle is read as steeper than this.
const STEEPEST: f32 = 60.0;

/// A power from an edited settings file: finite, 0 to 2, in hundredths.
pub fn sanitize_power(power: f32) -> f32 {
    if power.is_finite() {
        (power.clamp(0.0, POWER_MAX) * 100.0).round() / 100.0
    } else {
        1.0
    }
}

/// The six saved choices, as the Camera window shows and returns them.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Choices {
    pub follow: bool,
    pub power: f32,
    pub objects: bool,
    pub vehicle_tilt: bool,
    pub smooth: bool,
    pub pause_by_hand: bool,
}

impl Choices {
    pub fn of(s: &CameraSettings) -> Self {
        Self {
            follow: s.slope_follow,
            power: s.slope_follow_power,
            objects: s.slope_follow_objects,
            vehicle_tilt: s.slope_follow_vehicle_tilt,
            smooth: s.slope_follow_smooth,
            pause_by_hand: s.slope_follow_pause_by_hand,
        }
    }

    pub fn apply(self, s: &mut CameraSettings) {
        s.slope_follow = self.follow;
        s.slope_follow_power = sanitize_power(self.power);
        s.slope_follow_objects = self.objects;
        s.slope_follow_vehicle_tilt = self.vehicle_tilt;
        s.slope_follow_smooth = self.smooth;
        s.slope_follow_pause_by_hand = self.pause_by_hand;
    }
}

#[derive(Debug, Clone, Copy)]
struct Sample {
    at: Vec2,
    /// The feet's height when it was taken.
    base: f32,
    z: Option<f32>,
}

/// The seat under the avatar.
#[derive(Debug, Clone, Copy)]
struct Ride {
    seat: Uuid,
    from: Vec3,
    /// The seat's local axis that pointed up when the avatar sat down.
    up: Vec3,
    vehicle: bool,
}

/// What one frame knows about the avatar.
#[derive(Debug, Clone, Copy)]
struct Input {
    /// The feet, or the seated avatar.
    feet: Vec3,
    /// The camera's horizontal viewing direction, a unit vector.
    view: Vec2,
    reach: f32,
    /// On foot and flying: no ground.
    flying: bool,
    /// B, radians, on a vehicle.
    body: Option<f32>,
    /// What the camera already turns by (radians).
    built_in: f32,
}

#[derive(Debug, Clone, Default)]
pub(super) struct State {
    /// The swing eased towards its target, radians, up positive.
    value: f32,
    /// 1, or going to 0 while the user moves the camera.
    share: Option<f32>,
    /// Seconds the last orbit or zoom input still counts for.
    hand: f32,
    samples: [Option<Sample>; OFFSETS.len()],
    next: usize,
    ride: Option<Ride>,
    timed: bool,
    /// The swing in the camera drawn this frame, within the pitch limits: a
    /// saved camera position takes it out again.
    drawn: Cell<f32>,
}

impl State {
    /// The user orbits or zooms the follow camera.
    pub(super) fn hand(&mut self) {
        self.hand = HAND_RELEASE;
    }

    /// The swing to draw, radians.
    fn angle(&self) -> f32 {
        self.value * self.share.unwrap_or(1.0)
    }

    /// Forget the swing and the ground; the seat is kept (it remembers
    /// whether it has moved).
    fn rest(&mut self) {
        self.value = 0.0;
        self.share = None;
        self.samples = Default::default();
    }

    /// One frame: sample the ground and ease the swing towards the wanted one.
    fn step(&mut self, s: &CameraSettings, input: &Input, dt: f32, ground: &mut dyn FnMut(Vec3, f32) -> Option<f32>) {
        let dt = if dt.is_finite() { dt.clamp(0.0, 1.0) } else { 0.0 };
        let slope = self.ground_slope(input, ground);
        let target = added(
            sanitize_power(s.slope_follow_power),
            input.body.filter(|_| s.slope_follow_vehicle_tilt),
            slope,
            input.built_in,
        );
        self.value = if s.slope_follow_smooth {
            self.value + (target - self.value) * interpolant(EASE_HALF_LIFE, dt)
        } else {
            target
        };
        if target == 0.0 && self.value.abs() < 1e-5 {
            self.value = 0.0;
        }
        self.hand = (self.hand - dt).max(0.0);
        let wanted = if s.slope_follow_pause_by_hand && self.hand > 0.0 {
            0.0
        } else {
            1.0
        };
        let share = self.share.unwrap_or(1.0);
        self.share = Some(share + (wanted - share) * interpolant(EASE_HALF_LIFE, dt));
    }

    /// G: the angle of the line fitted through the samples, or none in the air.
    fn ground_slope(&mut self, input: &Input, ground: &mut dyn FnMut(Vec3, f32) -> Option<f32>) -> Option<f32> {
        if input.flying {
            self.samples = Default::default();
            return None;
        }
        let far = PROBE_ABOVE + input.reach + 2.0;
        let cold = self.samples.iter().any(Option::is_none);
        let start = Instant::now();
        for done in 1..=OFFSETS.len() {
            let i = self.next % OFFSETS.len();
            let at = input.feet.truncate() + input.view * OFFSETS[i];
            let from = at.extend(input.feet.z + PROBE_ABOVE);
            self.samples[i] = Some(Sample {
                at,
                base: input.feet.z,
                z: ground(from, far),
            });
            self.next = (i + 1) % OFFSETS.len();
            let spent = start.elapsed();
            if !cold && spent + spent / done as u32 > BUDGET {
                break;
            }
        }
        if !self.timed {
            self.timed = true;
            log::info!("follow the slope: the first ground samples took {} µs", start.elapsed().as_micros());
        }
        slope_of(&self.samples, input)
    }
}

/// The samples still near the avatar and its view, as (distance, height).
fn slope_of(samples: &[Option<Sample>], input: &Input) -> Option<f32> {
    let feet = input.feet;
    let point = |s: &Sample| {
        let d = s.at - feet.truncate();
        let along = d.dot(input.view);
        let near = d.length() <= 5.0 && d.perp_dot(input.view).abs() <= 1.0 && (s.base - feet.z).abs() <= 2.0;
        s.z.filter(|_| near).map(|z| (along, z))
    };
    // the middle sample says whether the avatar is near the ground
    let (at, height) = samples.get(OFFSETS.len() / 2)?.as_ref().and_then(point)?;
    if feet.z - height > input.reach {
        return None;
    }
    // a wall top or a drop is no slope: steeper than 45° and a step
    let points: Vec<(f32, f32)> = samples
        .iter()
        .flatten()
        .filter_map(point)
        .filter(|(t, z)| (z - height).abs() <= (t - at).abs() + 0.5)
        .collect();
    fit(&points).map(|rise| rise.atan().clamp(-STEEPEST.to_radians(), STEEPEST.to_radians()))
}

/// Rise per metre of the least-squares line through (distance, height).
fn fit(points: &[(f32, f32)]) -> Option<f32> {
    if points.len() < 2 {
        return None;
    }
    let n = points.len() as f32;
    let t = points.iter().map(|p| p.0).sum::<f32>() / n;
    let z = points.iter().map(|p| p.1).sum::<f32>() / n;
    let spread = points.iter().map(|p| (p.0 - t) * (p.0 - t)).sum::<f32>();
    (spread > 0.25).then(|| points.iter().map(|p| (p.0 - t) * (p.1 - z)).sum::<f32>() / spread)
}

/// The swing to add: the power times the steeper of B and G, less what the
/// camera already turns by, and nothing while it does not go beyond that.
fn added(power: f32, body: Option<f32>, ground: Option<f32>, built_in: f32) -> f32 {
    let (b, g) = (body.unwrap_or(0.0), ground.unwrap_or(0.0));
    let wanted = power * if b.abs() >= g.abs() { b } else { g };
    if wanted.abs() > built_in.abs() { wanted - built_in } else { 0.0 }
}

/// The local axis of a seat that points up most.
fn rest_up(rotation: Quat) -> Vec3 {
    let up = rotation.inverse() * Vec3::Z;
    let a = up.abs();
    if a.z >= a.x && a.z >= a.y {
        Vec3::Z * up.z.signum()
    } else if a.x >= a.y {
        Vec3::X * up.x.signum()
    } else {
        Vec3::Y * up.y.signum()
    }
}

/// B: how much the plane with the seat's up axis rises along `view`. None for
/// a body on its side or upside down.
fn body_slope(rotation: Quat, up: Vec3, view: Vec2) -> Option<f32> {
    let n = rotation * up;
    (n.z > 0.3).then(|| {
        (-(n.truncate().dot(view)) / n.z)
            .atan()
            .clamp(-STEEPEST.to_radians(), STEEPEST.to_radians())
    })
}

/// `angle` cut to what keeps `camera`, seen from `focus`, within the camera's
/// pitch limits.
fn within_limits(camera: Vec3, focus: Vec3, angle: f32) -> f32 {
    let offset = camera - focus;
    let Some(offset) = offset.try_normalize() else {
        return 0.0;
    };
    let elevation = (-offset.z).clamp(-1.0, 1.0).asin();
    let lowest = (ELEVATION.0.to_radians() - elevation).min(0.0);
    let highest = (ELEVATION.1.to_radians() - elevation).max(0.0);
    angle.clamp(lowest, highest)
}

/// `camera` turned around `focus` in the upright plane through both, up
/// positive; the distance does not change.
fn turned(camera: Vec3, focus: Vec3, angle: f32) -> Vec3 {
    let offset = camera - focus;
    let Some(view) = (-offset.truncate()).try_normalize() else {
        return camera;
    };
    if angle == 0.0 {
        return camera;
    }
    focus + Quat::from_axis_angle(Vec3::new(view.y, -view.x, 0.0), angle) * offset
}

/// `camera` swung around `focus` by `angle` (up: the view tilts up and the
/// camera drops), within the camera's pitch limits.
#[cfg(test)]
fn swing(camera: Vec3, focus: Vec3, angle: f32) -> Vec3 {
    turned(camera, focus, within_limits(camera, focus, angle))
}

impl Camera {
    /// Once a frame, before the camera: the ground under the follow camera's
    /// avatar.
    pub fn sense_slope(&mut self, world: &World, scene: &Scene, s: &CameraSettings, now: Instant, dt: f32) {
        if !s.slope_follow {
            self.slope = State::default();
            return;
        }
        self.slope.drawn.set(0.0);
        let own = world.objects.index_of_uuid(&world.agent_id);
        let skip = own.map(|i| world.objects.linkset_root(i));
        let mut ground = |from: Vec3, far: f32| {
            if s.slope_follow_objects {
                scene.standable_below(world, from, far, skip)
            } else {
                world.ground_height(from).filter(|h| *h <= from.z && from.z - *h <= far)
            }
        };
        // the seat, watched in every view so that a ride is known on return
        let seat = self.avatar.seat.zip(self.avatar.seat_id).and_then(|(rotation, id)| {
            let idx = world.objects.index_of_uuid(&id)?;
            let (position, ..) = Scene::object_transform(world, idx, now, 0)?;
            let physical = world.objects.get(idx).is_some_and(|o| o.update_flags & FLAGS_USE_PHYSICS != 0);
            Some((rotation, id, position, physical))
        });
        match seat {
            Some((rotation, id, position, physical)) => {
                let ride = self.slope.ride.filter(|r| r.seat == id);
                let mut ride = ride.unwrap_or(Ride {
                    seat: id,
                    from: position,
                    up: rest_up(rotation),
                    vehicle: false,
                });
                ride.vehicle |= physical || ride.from.distance(position) > MOVED;
                self.slope.ride = Some(ride);
            }
            None => self.slope.ride = None,
        }
        let scripted = self.mode == CameraMode::Follow;
        let normal = !self.mouselook()
            && self.focus_on_avatar
            && self.flycam.is_none()
            && self.free.is_none()
            && self.track.is_none()
            && self.vr_mode.is_none()
            && self.fixed_view.is_none();
        let ride = self.slope.ride;
        let vehicle = ride.filter(|r| r.vehicle);
        // furniture tilts nothing; a script's camera counts on a vehicle only,
        // and one it holds still is not following
        let held = scripted && self.follow.position_locked;
        if !normal || held || (ride.is_some() && vehicle.is_none()) || (scripted && vehicle.is_none()) {
            self.slope.rest();
            return;
        }
        let view = (self.target - self.position).truncate();
        let view = view.try_normalize().unwrap_or_else(|| Vec2::from_angle(world.agent.yaw));
        let height = own.and_then(|i| world.objects.get(i)).map_or(1.8, |o| o.scale.z);
        let body = vehicle.and_then(|r| body_slope(self.avatar.seat?, r.up, view));
        let input = Input {
            feet: self.avatar.position - Vec3::Z * if ride.is_some() { 0.0 } else { height * 0.5 },
            view,
            reach: if ride.is_some() { REACH_SEATED } else { REACH_FOOT },
            flying: ride.is_none() && world.agent.flying,
            body,
            built_in: if scripted { 0.0 } else { body.unwrap_or(0.0) },
        };
        self.slope.step(s, &input, dt, &mut ground);
    }

    /// A follow camera position swung for the slope.
    pub(super) fn slope_swung(&self, world: &World, s: &CameraSettings, f: &FrameInput, camera: Vec3) -> Vec3 {
        if self.slope.angle() == 0.0 {
            return camera;
        }
        let focus = self.calc_focus_target(world, s, f, camera);
        let angle = within_limits(camera, focus, self.slope.angle());
        self.slope.drawn.set(angle);
        turned(camera, focus, angle)
    }

    /// The same for the third-person camera, as its offset from `base`, ahead
    /// of the wall rule.
    pub(super) fn slope_offset(
        &self,
        agent: &crate::agent::AgentState,
        s: &CameraSettings,
        f: &FrameInput,
        base: Vec3,
        offset: Vec3,
    ) -> Vec3 {
        let angle = self.slope.angle();
        if angle == 0.0 {
            return offset;
        }
        let focus = self.avatar.position
            + self.frame_rotation(agent) * self.focus_initial(s)
            + self.third_person_joint_delta(s, f.follow_joint_offset);
        let angle = within_limits(base + offset, focus, angle);
        self.slope.drawn.set(angle);
        turned(base + offset, focus, angle) - base
    }

    /// `camera`, a position of this frame, without the swing it was drawn with
    /// (what a saved camera position keeps: the swing is added again on the
    /// ground of the moment).
    pub(super) fn without_slope(&self, camera: Vec3) -> Vec3 {
        turned(camera, self.target, -self.slope.drawn.get())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deg(a: f32) -> f32 {
        a.to_radians()
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 1e-3
    }

    /// Settings with the feature on and no easing.
    fn on() -> CameraSettings {
        CameraSettings {
            slope_follow: true,
            slope_follow_smooth: false,
            ..CameraSettings::default()
        }
    }

    fn input(view: Vec2) -> Input {
        Input {
            feet: Vec3::new(10.0, 10.0, 0.0),
            view,
            reach: REACH_FOOT,
            flying: false,
            body: None,
            built_in: 0.0,
        }
    }

    /// Ground rising by `angle` towards +X, through the feet of `input`.
    fn plane(angle: f32) -> impl FnMut(Vec3, f32) -> Option<f32> {
        move |from: Vec3, _| Some((from.x - 10.0) * deg(angle).tan())
    }

    fn settle(s: &CameraSettings, input: &Input, ground: &mut dyn FnMut(Vec3, f32) -> Option<f32>) -> f32 {
        let mut state = State::default();
        for _ in 0..10 {
            state.step(s, input, 0.1, ground);
        }
        state.angle()
    }

    #[test]
    fn the_start_values_and_the_windows_choices() {
        let mut s = CameraSettings::default();
        let start = Choices::of(&s);
        assert_eq!(
            start,
            Choices {
                follow: false,
                power: 1.0,
                objects: true,
                vehicle_tilt: true,
                smooth: true,
                pause_by_hand: true,
            }
        );
        let changed = Choices {
            follow: true,
            power: 9.0,
            objects: false,
            ..start
        };
        changed.apply(&mut s);
        assert_eq!(
            Choices::of(&s),
            Choices {
                power: POWER_MAX,
                ..changed
            }
        );
    }

    #[test]
    fn uphill_tilts_up_and_lowers_the_camera_downhill_the_reverse() {
        let focus = Vec3::new(0.0, 0.0, 1.0);
        let camera = Vec3::new(-3.0, 0.0, 2.0);
        for (slope, lower) in [(10.0, true), (-10.0, false)] {
            let angle = settle(&on(), &input(Vec2::X), &mut plane(slope));
            assert!(close(angle, deg(slope)), "{angle}");
            let swung = swing(camera, focus, angle);
            assert_eq!(swung.z < camera.z, lower);
            assert!(close(swung.distance(focus), camera.distance(focus)));
            let elevation = |eye: Vec3| (focus - eye).normalize().z.asin();
            assert!(close(elevation(swung) - elevation(camera), angle));
        }
    }

    #[test]
    fn power_scales_and_none_or_off_is_the_same_camera() {
        for (power, want) in [(0.5, 5.0), (1.0, 10.0), (2.0, 20.0), (7.0, 20.0)] {
            let s = CameraSettings {
                slope_follow_power: power,
                ..on()
            };
            let angle = settle(&s, &input(Vec2::X), &mut plane(10.0));
            assert!((angle - deg(want)).abs() < 3e-3, "{power} {angle}");
        }
        let none = CameraSettings {
            slope_follow_power: 0.0,
            ..on()
        };
        assert_eq!(settle(&none, &input(Vec2::X), &mut plane(10.0)), 0.0);
        let camera = Vec3::new(-3.1, 0.7, 2.3);
        assert_eq!(swing(camera, Vec3::Z, 0.0), camera);
        assert_eq!(State::default().angle(), 0.0);
        assert!(!CameraSettings::default().slope_follow);
        assert_eq!(sanitize_power(f32::NAN), 1.0);
        assert_eq!(sanitize_power(-1.0), 0.0);
        assert_eq!(sanitize_power(0.126), 0.13);
    }

    #[test]
    fn the_view_stays_inside_the_pitch_limits() {
        let focus = Vec3::ZERO;
        let elevation = |eye: Vec3| (focus - eye).normalize().z.asin().to_degrees();
        let high = Vec3::new(-1.0, 0.0, 3.0);
        assert!((elevation(swing(high, focus, deg(-60.0))) - ELEVATION.0).abs() < 0.1);
        let low = Vec3::new(-1.0, 0.0, -3.0);
        assert!((elevation(swing(low, focus, deg(60.0))) - ELEVATION.1).abs() < 0.1);
    }

    #[test]
    fn easing_is_the_same_at_30_and_120_frames_a_second() {
        let s = CameraSettings {
            slope_follow_smooth: true,
            ..on()
        };
        let run = |fps: u32| {
            let mut state = State::default();
            for _ in 0..fps / 3 {
                state.step(&s, &input(Vec2::X), 1.0 / fps as f32, &mut plane(10.0));
            }
            state.angle()
        };
        let (slow, fast) = (run(30), run(120));
        assert!(close(slow, fast), "{slow} {fast}");
        assert!(slow > deg(8.0) && slow < deg(10.0), "{slow}");
    }

    #[test]
    fn a_sideways_camera_uses_the_cross_slope_and_a_kerb_is_little() {
        assert!(close(settle(&on(), &input(Vec2::Y), &mut plane(10.0)), 0.0));
        assert!(close(settle(&on(), &input(Vec2::NEG_X), &mut plane(10.0)), deg(-10.0)));
        let mut kerb = |from: Vec3, _: f32| Some(if from.x > 10.5 { 0.15 } else { 0.0 });
        let angle = settle(&on(), &input(Vec2::X), &mut kerb);
        assert!(angle > 0.0 && angle < deg(4.0), "{angle}");
        // a wall 3 m high ahead is not a slope
        let mut wall = |from: Vec3, _: f32| Some(if from.x > 11.5 { 3.0 } else { 0.0 });
        assert!(close(settle(&on(), &input(Vec2::X), &mut wall), 0.0));
    }

    #[test]
    fn no_ground_in_the_air_or_flying() {
        let mut far_below = |_: Vec3, _: f32| Some(-2.0);
        assert_eq!(settle(&on(), &input(Vec2::X), &mut far_below), 0.0);
        let flying = Input {
            flying: true,
            ..input(Vec2::X)
        };
        assert_eq!(settle(&on(), &flying, &mut plane(10.0)), 0.0);
    }

    #[test]
    fn the_hand_pauses_the_swing_and_releases_it() {
        for pause in [true, false] {
            let s = CameraSettings {
                slope_follow_pause_by_hand: pause,
                ..on()
            };
            let mut state = State::default();
            for _ in 0..10 {
                state.hand();
                state.step(&s, &input(Vec2::X), 0.1, &mut plane(10.0));
            }
            assert_eq!(state.angle() < deg(0.1), pause);
            for _ in 0..20 {
                state.step(&s, &input(Vec2::X), 0.1, &mut plane(10.0));
            }
            assert!(close(state.angle(), deg(10.0)));
        }
    }

    #[test]
    fn a_scripted_camera_on_a_pitching_body_gets_all_of_it() {
        assert!(close(added(1.0, Some(deg(8.0)), None, 0.0), deg(8.0)));
        assert!(close(added(1.5, Some(deg(-8.0)), Some(deg(-3.0)), 0.0), deg(-12.0)));
    }

    #[test]
    fn a_seated_camera_on_a_pitching_body_gets_only_what_goes_beyond() {
        let b = deg(8.0);
        assert_eq!(added(0.5, Some(b), Some(b), b), 0.0);
        assert_eq!(added(1.0, Some(b), Some(b), b), 0.0);
        assert!(close(added(1.5, Some(b), Some(b), b), 0.5 * b));
        assert_eq!(added(0.0, Some(b), Some(b), b), 0.0);
    }

    #[test]
    fn a_level_body_on_a_slope_takes_the_ground_for_both_cameras() {
        // the built-in tilt of a level body is nothing for either camera
        assert!(close(added(1.0, Some(0.0), Some(deg(10.0)), 0.0), deg(10.0)));
        assert!(close(added(0.5, None, Some(deg(10.0)), 0.0), deg(5.0)));
    }

    #[test]
    fn a_plane_in_the_air_has_its_body_only() {
        let b = deg(20.0);
        assert!(close(added(1.0, Some(b), None, 0.0), b));
        assert_eq!(added(1.0, Some(b), None, b), 0.0);
        assert!(close(added(2.0, Some(b), None, b), b));
    }

    #[test]
    fn the_vehicle_switch_off_leaves_the_ground() {
        let b = deg(20.0);
        let s = CameraSettings {
            slope_follow_vehicle_tilt: false,
            ..on()
        };
        let scripted = Input {
            body: Some(b),
            ..input(Vec2::X)
        };
        assert!(close(settle(&s, &scripted, &mut plane(10.0)), deg(10.0)));
        // the seated camera already turns by more than the ground: nothing
        let seated = Input { built_in: b, ..scripted };
        assert_eq!(settle(&s, &seated, &mut plane(10.0)), 0.0);
    }

    #[test]
    fn a_seat_built_on_its_side_still_tilts_with_the_vehicle() {
        for built in [Quat::IDENTITY, Quat::from_rotation_x(deg(90.0)), Quat::from_rotation_y(deg(180.0))] {
            let up = rest_up(built);
            assert!(close(body_slope(built, up, Vec2::X).expect("upright"), 0.0));
            let climbing = Quat::from_rotation_y(deg(-10.0)) * built;
            assert!(close(body_slope(climbing, up, Vec2::X).expect("upright"), deg(10.0)));
            assert!(close(body_slope(climbing, up, Vec2::Y).expect("upright"), 0.0));
        }
    }

    /// "Save as preset" on a slope keeps the camera as it is on flat ground.
    #[test]
    fn a_saved_position_leaves_the_swing_out() {
        let agent = crate::agent::AgentState::default();
        let focus = Vec3::new(0.0, 0.0, 1.0);
        let level = Vec3::new(-3.0, 0.5, 1.75);
        for angle in [deg(12.0), deg(-25.0), deg(120.0), 0.0] {
            let mut camera = Camera {
                target: focus,
                position: level,
                ..Default::default()
            };
            let flat = camera.current_offsets(&agent);
            let drawn = within_limits(level, focus, angle);
            camera.position = turned(level, focus, drawn);
            camera.slope.drawn.set(drawn);
            let saved = camera.current_offsets(&agent);
            assert!(saved.0.abs_diff_eq(flat.0, 1e-4), "{angle}: {saved:?} {flat:?}");
            assert!(saved.1.abs_diff_eq(flat.1, 1e-4));
        }
    }
}
