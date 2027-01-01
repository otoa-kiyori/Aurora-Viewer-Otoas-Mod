//! Follow the slope (local patch set): its controls in the Camera window
//! (camera/slope_follow.rs).
// aurora-local-patch: follow-slope-ui-file

use super::controls::{ControlAction, Output};
use super::widgets;
use crate::camera::slope_follow::{Choices, POWER_MAX};
use crate::theme::Palette;

/// The feature's switch, and under it the strength and the four choices
/// while it is on.
pub(super) fn show(ui: &mut egui::Ui, p: &Palette, saved: Choices, out: &mut Output) {
    let mut choices = saved;
    let height = ui.spacing().interact_size.y.max(26.0);
    let kind = if choices.follow {
        widgets::ActionKind::Primary
    } else {
        widgets::ActionKind::Flat
    };
    let width = ui.available_width();
    if widgets::action_button(
        ui,
        p,
        "trending-up-down",
        aurora_i18n::tr!("slope-follow-title"),
        kind,
        egui::Vec2::new(width, height),
    )
    .on_hover_text(aurora_i18n::tr!("slope-follow-tip"))
    .clicked()
    {
        choices.follow = !choices.follow;
    }
    if choices.follow {
        ui.horizontal_wrapped(|ui| {
            ui.label(aurora_i18n::tr!("slope-follow-power"));
            ui.add(
                egui::Slider::new(&mut choices.power, 0.0..=POWER_MAX)
                    .step_by(0.01)
                    .fixed_decimals(2),
            );
        });
        widgets::switch_labeled_wrapped(ui, p, &mut choices.objects, aurora_i18n::tr!("slope-follow-objects"));
        widgets::switch_labeled_wrapped(ui, p, &mut choices.vehicle_tilt, aurora_i18n::tr!("slope-follow-vehicle"));
        widgets::switch_labeled_wrapped(ui, p, &mut choices.smooth, aurora_i18n::tr!("slope-follow-smooth"));
        widgets::switch_labeled_wrapped(ui, p, &mut choices.pause_by_hand, aurora_i18n::tr!("slope-follow-pause"));
    }
    if choices != saved {
        out.actions.push(ControlAction::SlopeFollow(choices));
    }
}
