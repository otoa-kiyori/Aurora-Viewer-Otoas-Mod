// aurora-local-patch: map-tilt-auto-turn-module
//! Auto Turn: the tilted map's turn follows the camera's facing direction, as
//! the mini-map's "Camera up" does (`MiniMapRotate`: atan2(at.x, at.y) puts
//! the camera direction at the top), but eased instead of snapped. An
//! exponential approach, so that it takes the same time at any frame rate,
//! and the short way round. The tilt is not touched.

use super::super::{MapCamera, WorldMapUi};
use crate::settings::MapSettings;

/// Seconds for the turn to cover most of the way (the time constant).
const AUTO_TURN_TAU: f32 = 0.3;
/// Closer than this (radians) to the camera's direction, it is there.
const SETTLED: f32 = 0.002;

/// The turn after `dt` seconds towards `target`, and whether it has arrived.
fn eased(yaw: f32, target: f32, dt: f32) -> (f32, bool) {
    use std::f32::consts::{PI, TAU};
    let wrap = |a: f32| (a + PI).rem_euclid(TAU) - PI;
    let left = wrap(target - yaw);
    if left.abs() < SETTLED {
        return (target, true);
    }
    (wrap(yaw + left * (1.0 - (-dt / AUTO_TURN_TAU).exp())), false)
}

impl WorldMapUi {
    /// AURORA_DEMO_MAP=tilt,autoturn: Auto Turn on for this launch (the saved
    /// option untouched).
    pub fn demo_auto_turn(&mut self) {
        self.demo_auto_turn = true;
    }

    /// Once a frame, before the map is drawn: what the buttons asked for, then
    /// a step of the turn while the map is tilted (the flat map and the globe
    /// are left alone). It asks for another frame only while it is turning.
    pub(in crate::ui::worldmap) fn auto_turn_step(&mut self, ctx: &egui::Context, opts: &mut MapSettings, cam: &MapCamera, dt: f32) {
        if let Some(on) = self.auto_turn_ask.take() {
            opts.world_auto_turn = on;
            if !on {
                self.demo_auto_turn = false;
            }
        }
        let on = opts.world_auto_turn || self.demo_auto_turn;
        self.auto_turn_on = on;
        let facing = cam.dir.truncate();
        if !on || !self.tilted() || facing.length() < 1e-3 {
            return;
        }
        let (yaw, arrived) = eased(self.tilt.yaw, facing.x.atan2(facing.y), dt);
        self.tilt.yaw = yaw;
        if !arrived {
            ctx.request_repaint();
        }
    }
}
