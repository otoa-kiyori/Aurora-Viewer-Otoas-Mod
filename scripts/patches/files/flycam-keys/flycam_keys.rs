//! Who the movement keys belong to while the joystick flycam is on (local
//! patch set).
// aurora-local-patch: flycam-keys-module
//!
//! Upstream gives them to the flycam: in VR through the device's axes, on a
//! screen through the Game Control flycam's key path, and seated they are
//! kept whole for it, so the avatar, a vehicle and a script that took the
//! controls get nothing. This build keeps that in VR only. On a screen the
//! device alone flies the joystick flycam and each key goes where it goes
//! with the flycam off: it walks and turns the avatar, and seated it reaches
//! the vehicle or the script that took it. The keys the seated camera takes
//! are held back with the other camera keys while the flycam is on: the
//! follow camera they move is not the one on screen.
//!
//! The Game Control flycam is not concerned: its keys fly it.

/// Whether the joystick flycam takes the movement keys from the avatar: in
/// VR only.
pub(super) fn takes_keys(joystick_flycam: bool, vr: bool) -> bool {
    joystick_flycam && vr
}

#[cfg(test)]
mod tests {
    use super::super::{SeatedCameraKeys, SeatedView};
    use super::takes_keys;
    use crate::agent::MoveInput;
    use aurora_net::control;
    use aurora_net::script_controls::ScriptControls;

    #[test]
    fn on_a_screen_the_joystick_flycam_leaves_the_keys_to_the_avatar() {
        assert!(!takes_keys(true, false), "on a screen the device alone flies it");
        assert!(takes_keys(true, true), "in VR the keys fly it");
        assert!(!takes_keys(false, false) && !takes_keys(false, true), "no flycam, nothing to take");

        // seated on a screen, the keys are seen the same with the flycam on or off
        let seat = |flycam| SeatedView {
            sitting: true,
            in_world: true,
            flycam,
            ..Default::default()
        };
        assert!(seat(false).camera_keys());
        assert!(seat(true).camera_keys());
        // a vehicle's script took forward and back without passing them on
        let mut script = ScriptControls::default();
        script.apply(true, control::AT_POS | control::AT_NEG, false);
        let held = MoveInput {
            forward: true,
            back: true,
            turn_left: true,
            turn_right: true,
            up: true,
            down: true,
            ..Default::default()
        };
        let (mut off, mut on) = (held, held);
        let taken_off = SeatedCameraKeys::take(&mut off, &script, seat(false).camera_keys(), false, false);
        let taken_on = SeatedCameraKeys::take(&mut on, &script, seat(true).camera_keys(), false, false);
        assert_eq!(taken_on, taken_off);
        assert!(on.forward && on.back, "the vehicle's keys stay in the input");
        assert!(!taken_on.zoom_in && !taken_on.zoom_out);
        assert!(
            !on.turn_left && !on.turn_right && !on.up && !on.down,
            "the other keys are the seated camera's, as with the flycam off"
        );
    }
}
