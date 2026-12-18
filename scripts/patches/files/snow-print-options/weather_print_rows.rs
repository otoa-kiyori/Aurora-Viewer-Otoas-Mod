//! The Aurora Weather window's two rows under "Footprints kept": the
//! footprints' map size (512, 1024 or 2048 texels a side) and the print
//! size (50 to 150 %). Greyed with the Footprints switch, as the row above
//! them.
// aurora-local-patch: snow-print-options-rows-file

use super::{Palette, WeatherSettings, label, slider_row, widgets};
use aurora_render::snow_print_options::{MAP_SIZES, PRINT_SIZE, map_texels};

/// The step of the print size's slider: 5 %.
const PRINT_SIZE_STEP: f64 = 0.05;

/// The map size's place among `MAP_SIZES` (a size out of them: the nearest).
fn map_index(texels: u32) -> usize {
    let texels = map_texels(texels);
    MAP_SIZES.iter().position(|size| *size == texels).unwrap_or(MAP_SIZES.len() - 1)
}

/// The print size as the row shows it: a percentage.
fn print_size_text(size: f32) -> String {
    format!("{:.0} %", size * 100.0)
}

pub(super) fn rows(ui: &mut egui::Ui, p: &Palette, w: &mut WeatherSettings) {
    // the map's size: its label, and the three sizes on its right
    let names = MAP_SIZES.map(|size| size.to_string());
    let options = [(names[0].as_str(), true), (names[1].as_str(), true), (names[2].as_str(), true)];
    let tip = aurora_i18n::tr!("ui-weather-footprints-map-tip");
    ui.horizontal(|ui| {
        let gap = ui.spacing().item_spacing.x;
        let width = ui.available_width() - widgets::segmented_size(ui, &options).x - gap;
        label(ui, p, aurora_i18n::tr!("ui-weather-footprints-map"), tip, width);
        let mut i = map_index(w.snow_footprints_map);
        if widgets::segmented(ui, p, &mut i, &options) {
            w.snow_footprints_map = MAP_SIZES[i];
        }
    });
    let size = print_size_text(w.snow_print_size);
    slider_row(
        ui,
        p,
        (
            aurora_i18n::tr!("ui-weather-print-size"),
            aurora_i18n::tr!("ui-weather-print-size-tip"),
        ),
        &size,
        None,
        egui::Slider::new(&mut w.snow_print_size, PRINT_SIZE).step_by(PRINT_SIZE_STEP),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rows_show_the_settings_as_they_are_drawn() {
        assert_eq!(map_index(512), 0);
        assert_eq!(map_index(1024), 1);
        assert_eq!(map_index(2048), 2);
        // a size from a file edited by hand: the nearest
        assert_eq!(map_index(0), 0);
        assert_eq!(map_index(9999), 2);
        assert_eq!(print_size_text(1.0), "100 %");
        assert_eq!(print_size_text(0.5), "50 %");
        assert_eq!(print_size_text(1.45), "145 %");
    }

    #[test]
    fn the_rows_are_drawn_and_leave_the_settings_alone() {
        let ctx = egui::Context::default();
        let p = crate::theme::Theme::default().palette();
        let mut w = WeatherSettings::default();
        let before = w.clone();
        let mut out = ctx.run_ui(egui::RawInput::default(), |ui| rows(ui, &p, &mut w));
        out.textures_delta.clear();
        assert_eq!(w, before);
    }
}
