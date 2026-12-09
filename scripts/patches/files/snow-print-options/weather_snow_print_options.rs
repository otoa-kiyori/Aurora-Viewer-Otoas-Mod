//! Aurora Weather: the footprints' map size and the print size
//! (`WeatherSettings::snow_footprints_map`, `snow_print_size`) as the
//! renderer takes them (aurora-render snow_print_options.rs), and their
//! launch variables. This computer's choices, like how far the footprints
//! are kept: a preset never changes them (presets.rs `keep_own`).
// aurora-local-patch: snow-print-options-settings

use super::WeatherSettings;
use aurora_render::snow_print_options::{map_texels, print_size};

impl WeatherSettings {
    /// How many texels a side the footprints' map has (512, 1024 or 2048):
    /// `AURORA_SNOW_TRAIL_MAP`'s until the window is used, else the
    /// setting's. A launch variable is never written to the setting.
    pub fn footprints_map(&self) -> u32 {
        map_texels(env_trail_map().filter(|_| !self.touched).unwrap_or(self.snow_footprints_map))
    }

    /// How large the prints are drawn (0.5 to 1.5, 1 as they were pressed):
    /// `AURORA_SNOW_PRINT_SIZE`'s until the window is used, else the
    /// setting's.
    pub fn print_size(&self) -> f32 {
        print_size(env_print_size().filter(|_| !self.touched).unwrap_or(self.snow_print_size))
    }
}

/// `AURORA_SNOW_TRAIL_MAP=512|1024|2048`: the footprints' map size for this
/// launch, until the window is used (tests, captures).
fn env_trail_map() -> Option<u32> {
    static MAP: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *MAP.get_or_init(|| std::env::var("AURORA_SNOW_TRAIL_MAP").ok().and_then(|v| v.trim().parse().ok()))
}

/// `AURORA_SNOW_PRINT_SIZE=<0.5..1.5>`: the print size for this launch,
/// until the window is used.
fn env_print_size() -> Option<f32> {
    static SIZE: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
    *SIZE.get_or_init(|| std::env::var("AURORA_SNOW_PRINT_SIZE").ok().and_then(|v| v.trim().parse().ok()))
}

#[cfg(test)]
mod tests {
    use super::super::Wind;
    use super::*;

    #[test]
    fn the_footprints_are_drawn_as_before_by_default_and_in_older_files() {
        let w = WeatherSettings::default();
        assert_eq!((w.snow_footprints_map, w.snow_print_size), (2048, 1.0));
        assert_eq!((w.footprints_map(), w.print_size()), (2048, 1.0));
        let look = w.rain_look(&Wind::default());
        assert_eq!((look.trail_texels, look.print_size), (2048, 1.0));
        assert_eq!(aurora_render::RainLook::default().trail_texels, 2048);
        assert_eq!(aurora_render::RainLook::default().print_size, 1.0);
        // a settings file from before the two settings
        let read: WeatherSettings = serde_json::from_str("{\"snow_footprints_reach\": 48.0}").expect("parse");
        assert_eq!(read.snow_footprints_reach, 48.0);
        assert_eq!((read.footprints_map(), read.print_size()), (2048, 1.0));
        let saved = serde_json::to_string(&read).expect("save");
        assert!(
            saved.contains("\"snow_footprints_map\":2048") && saved.contains("\"snow_print_size\":1.0"),
            "{saved}"
        );
    }

    #[test]
    fn the_two_settings_are_saved_and_read_back() {
        let small = WeatherSettings {
            snow_footprints_map: 512,
            snow_print_size: 0.5,
            ..Default::default()
        };
        let back: WeatherSettings = serde_json::from_str(&serde_json::to_string(&small).expect("save")).expect("read");
        assert_eq!((back.snow_footprints_map, back.snow_print_size), (512, 0.5));
        assert_eq!((back.footprints_map(), back.print_size()), (512, 0.5));
        let look = back.rain_look(&Wind::default());
        assert_eq!((look.trail_texels, look.print_size), (512, 0.5));
        let large = WeatherSettings {
            snow_footprints_map: 1024,
            snow_print_size: 1.5,
            ..Default::default()
        };
        assert_eq!((large.footprints_map(), large.print_size()), (1024, 1.5));
    }

    #[test]
    fn a_value_out_of_range_is_drawn_as_the_nearest_allowed() {
        let odd = |map: u32, size: f32| WeatherSettings {
            snow_footprints_map: map,
            snow_print_size: size,
            ..Default::default()
        };
        assert_eq!(odd(0, 0.0).footprints_map(), 512);
        assert_eq!(odd(700, 1.0).footprints_map(), 512);
        assert_eq!(odd(1500, 1.0).footprints_map(), 1024);
        assert_eq!(odd(1_000_000, 1.0).footprints_map(), 2048);
        assert_eq!(odd(2048, 0.0).print_size(), 0.5);
        assert_eq!(odd(2048, -2.0).print_size(), 0.5);
        assert_eq!(odd(2048, 7.0).print_size(), 1.5);
        assert_eq!(odd(2048, f32::NAN).print_size(), 1.0);
        // a settings file edited by hand: read, and drawn within the range
        let read: WeatherSettings = serde_json::from_str("{\"snow_footprints_map\": 3000, \"snow_print_size\": 12.5}").expect("parse");
        assert_eq!((read.footprints_map(), read.print_size()), (2048, 1.5));
    }

    #[test]
    fn a_preset_keeps_this_computers_map_and_print_size() {
        let mut w = WeatherSettings {
            snow_footprints_map: 512,
            snow_print_size: 0.7,
            ..Default::default()
        };
        // saved without them (a preset is the weather, not this computer)
        assert!(w.save_preset("Blizzard"));
        let saved = &w.saved[0].weather;
        assert_eq!((saved.snow_footprints_map, saved.snow_print_size), (2048, 1.0));
        // and applied over other choices, it leaves them
        w.snow_footprints_map = 1024;
        w.snow_print_size = 1.3;
        w.apply_saved(0);
        assert_eq!((w.snow_footprints_map, w.snow_print_size), (1024, 1.3));
    }
}
