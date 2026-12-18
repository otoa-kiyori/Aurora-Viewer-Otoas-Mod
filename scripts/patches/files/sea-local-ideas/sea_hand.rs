//! The Sea page's "Waves by hand" card (local patch set; the page is
//! `ui/environment/sea.rs`): how high the crests stand and how deep the
//! troughs go, whatever wind the region blows, how wide the waves are for
//! that height, how hard they break, how the sea calms towards the land and
//! what stands in it, and whether moving objects ride it. The sea itself
//! stays the wind's (aurora_render::water_sea_hand).
// aurora-local-patch: sea-local-ideas-card-file

use crate::settings::WaterEffectsSettings;
use crate::theme::Palette;
use crate::ui::weather_window as card;
use aurora_render::water_sea::SeaTune;
use aurora_render::water_sea_hand::{self as hand, SeaHand};
use egui::RichText;

/// The hand's settings as the renderer takes them.
pub(crate) fn sea_hand(w: &WaterEffectsSettings) -> SeaHand {
    SeaHand {
        up: w.ocean_up,
        down: w.ocean_depth,
        wide: w.ocean_wide,
        calm_reach: w.calm_reach,
        calm_edge: w.calm_edge,
        shift: w.sea_shift,
        // enhanced water or its waves switched off: the sea sinks flat
        // over the transition time, and is drawn until it is (`drawn`)
        still: !(w.enabled && w.waves),
        switches: 0,
    }
    .checked()
}

thread_local! {
    /// The water effects last drawn with their waves on, and whether a sea
    /// stands that takes time to sink (`SeaDriver::standing`). The frame's
    /// thread's own.
    static KEPT: std::cell::Cell<(Option<aurora_render::WaterEffects>, bool)> = const { std::cell::Cell::new((None, false)) };
}

/// The water effects to draw for the saved ones, `fx`: themselves, but
/// while a sea just switched off is still sinking, the ones it was drawn
/// with. Turning enhanced water (or its waves) off swaps the whole water
/// for the plain one: the sea first sinks to still water over the
/// transition time, then the swap is made, with nothing to jump.
pub(crate) fn drawn(fx: aurora_render::WaterEffects) -> aurora_render::WaterEffects {
    let (last, standing) = KEPT.get();
    if fx.enabled && fx.waves {
        KEPT.set((Some(fx), standing));
        return fx;
    }
    match last {
        Some(last) if standing => last,
        _ => fx,
    }
}

/// The scene says each frame whether a sea stands that takes time to sink.
pub(crate) fn standing(now: bool) {
    KEPT.set((KEPT.get().0, now));
}

/// The Sea panel's `tune` with the hand's: its heights and calm, and its
/// wave attack on the foam, the spray and the crests. The Sea panel's
/// height limit holds the hand's heights too (`SeaHand::under`): a sea
/// limited is the lower sea, with its shorter and slower waves.
pub(crate) fn tune(tune: SeaTune, w: &WaterEffectsSettings) -> SeaTune {
    SeaTune {
        hand: SeaHand {
            // (the Sea panel's own switches, weather/sea.rs `tune`)
            switches: tune.hand.switches,
            ..sea_hand(w).under(tune.max_height)
        },
        ..hand::splash(tune, w.ocean_splash)
    }
}

/// The card: greyed while enhanced water is off.
pub(super) fn hand_card(ui: &mut egui::Ui, p: &Palette, w: &mut WaterEffectsSettings) {
    let enabled = w.enabled;
    card::card(ui, p, "wave-sine", aurora_i18n::tr!("ui-sea-hand"), None, |ui, _| {
        ui.add_enabled_ui(enabled, |ui| {
            let by_hand = w.ocean_up > 0.0 || w.ocean_depth > 0.0;
            let note = if by_hand {
                aurora_i18n::tr!("ui-sea-hand-on")
            } else {
                aurora_i18n::tr!("ui-sea-hand-off")
            };
            ui.label(RichText::new(note).size(card::ENDS_SIZE).color(p.muted));
            let metres = |v: f32| format!("{v:.1} m");
            let shown = metres(w.ocean_depth);
            card::slider_row(
                ui,
                p,
                (aurora_i18n::tr!("ui-sea-hand-down"), aurora_i18n::tr!("ui-sea-hand-down-tip")),
                &shown,
                None,
                egui::Slider::new(&mut w.ocean_depth, hand::HEIGHT_RANGE).step_by(0.1),
            );
            let shown = metres(w.ocean_up);
            card::slider_row(
                ui,
                p,
                (aurora_i18n::tr!("ui-sea-hand-up"), aurora_i18n::tr!("ui-sea-hand-up-tip")),
                &shown,
                None,
                egui::Slider::new(&mut w.ocean_up, hand::HEIGHT_RANGE).step_by(0.1),
            );
            // (the width shapes the sea of the heights: nothing to widen
            // without them)
            ui.add_enabled_ui(by_hand, |ui| {
                let shown = format!("{:.0}%", w.ocean_wide * 100.0);
                card::slider_row(
                    ui,
                    p,
                    (aurora_i18n::tr!("ui-sea-hand-wide"), aurora_i18n::tr!("ui-sea-hand-wide-tip")),
                    &shown,
                    None,
                    egui::Slider::new(&mut w.ocean_wide, hand::WIDE_RANGE).step_by(0.05),
                );
            });
            let shown = format!("{:.0}%", w.ocean_splash * 100.0);
            card::slider_row(
                ui,
                p,
                (aurora_i18n::tr!("ui-sea-hand-splash"), aurora_i18n::tr!("ui-sea-hand-splash-tip")),
                &shown,
                None,
                egui::Slider::new(&mut w.ocean_splash, hand::SPLASH_RANGE).step_by(0.05),
            );
            let shown = if w.calm_reach > 0.0 {
                format!("{:.0} m", w.calm_reach)
            } else {
                aurora_i18n::tr!("ui-sea-hand-calm-none").to_string()
            };
            ui.add_enabled_ui(by_hand, |ui| {
                card::slider_row(
                    ui,
                    p,
                    (
                        aurora_i18n::tr!("ui-sea-hand-calm-reach"),
                        aurora_i18n::tr!("ui-sea-hand-calm-reach-tip"),
                    ),
                    &shown,
                    None,
                    egui::Slider::new(&mut w.calm_reach, hand::CALM_REACH_RANGE).step_by(1.0),
                );
            });
            ui.add_enabled_ui(by_hand && w.calm_reach > 0.0, |ui| {
                let shown = format!("{:.0}%", w.calm_edge * 100.0);
                card::slider_row(
                    ui,
                    p,
                    (
                        aurora_i18n::tr!("ui-sea-hand-calm-edge"),
                        aurora_i18n::tr!("ui-sea-hand-calm-edge-tip"),
                    ),
                    &shown,
                    None,
                    egui::Slider::new(&mut w.calm_edge, hand::CALM_EDGE_RANGE).step_by(0.01),
                );
            });
            card::switch_row(
                ui,
                p,
                "speedboat",
                aurora_i18n::tr!("ui-sea-hand-ride"),
                aurora_i18n::tr!("ui-sea-hand-ride-tip"),
                &mut w.ocean_ride,
            );
        });
        // (not greyed with enhanced water off: it is how long the sea
        // takes to rise when it is switched on again)
        let shown = format!("{:.1} s", w.sea_shift);
        card::slider_row(
            ui,
            p,
            (aurora_i18n::tr!("ui-sea-hand-shift"), aurora_i18n::tr!("ui-sea-hand-shift-tip")),
            &shown,
            None,
            egui::Slider::new(&mut w.sea_shift, hand::SHIFT_RANGE).step_by(0.5),
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The saved values reach the renderer within their ranges, and with
    /// nothing set the Sea panel's tune is left as it is.
    #[test]
    fn the_saved_values_reach_the_sea_and_nothing_set_changes_nothing() {
        let w = WaterEffectsSettings::default();
        // (but for whether enhanced water is on: off, the sea lies still)
        let plain = SeaHand {
            still: !(w.enabled && w.waves),
            ..SeaHand::default()
        };
        assert_eq!(sea_hand(&w), plain);
        assert_eq!(
            tune(SeaTune::default(), &w),
            SeaTune {
                hand: plain,
                ..SeaTune::default()
            }
        );
        assert_eq!(w.sea_shift, hand::SHIFT_DEFAULT);
        let w = WaterEffectsSettings {
            ocean_up: 1.5,
            ocean_depth: 99.0,
            ocean_wide: f32::NAN,
            ocean_splash: 2.0,
            calm_reach: 30.0,
            calm_edge: 0.2,
            ..WaterEffectsSettings::default()
        };
        let t = tune(SeaTune::default(), &w);
        assert_eq!((t.hand.up, t.hand.down, t.hand.wide), (1.5, 10.0, 1.0));
        assert_eq!((t.hand.calm_reach, t.hand.calm_edge), (30.0, 0.2));
        assert!(t.spray > 1.0 && t.foam > 1.0);
    }

    /// Enhanced water switched off: what was drawn stays until its sea has
    /// sunk flat, then the plain water takes over.
    #[test]
    fn a_sea_switched_off_is_drawn_until_it_is_flat() {
        let on = WaterEffectsSettings {
            enabled: true,
            waves: true,
            ..WaterEffectsSettings::default()
        }
        .render_saved();
        let off = aurora_render::WaterEffects { enabled: false, ..on };
        assert_eq!(drawn(on), on);
        // not sinking (a time of 0, or already flat): the swap at once
        standing(false);
        assert_eq!(drawn(off), off);
        standing(true);
        assert_eq!(drawn(off), on);
        assert_eq!(drawn(aurora_render::WaterEffects { waves: false, ..on }), on);
        standing(false);
        assert_eq!(drawn(off), off);
        assert!(
            sea_hand(&WaterEffectsSettings {
                enabled: false,
                ..WaterEffectsSettings::default()
            })
            .still
        );
    }

    /// An earlier save, without the newer values, opens with their defaults
    /// and keeps what it had.
    #[test]
    fn an_earlier_save_keeps_its_values_and_takes_the_new_defaults() {
        let old: WaterEffectsSettings =
            serde_json::from_str(r#"{"ocean_depth":2.0,"ocean_up":0.5,"calm_reach":100.0,"calm_edge":0.0,"ocean_ride":true}"#)
                .expect("an earlier save");
        assert_eq!(
            (old.ocean_depth, old.ocean_up, old.calm_reach, old.calm_edge),
            (2.0, 0.5, 100.0, 0.0)
        );
        assert!(old.ocean_ride);
        assert_eq!((old.ocean_wide, old.ocean_splash), (1.0, 1.0));
    }
}
