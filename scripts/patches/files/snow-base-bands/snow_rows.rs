//! Aurora Weather: deep snow's base map kept fresh a band of rows a frame.
//!
//! The base map (env.wgsl `fs_snow_base`: what deep snow lies on round my
//! avatar, 8 cm a texel) is the dearest of the weather's maps for each
//! texel: 121 readings of the shelter map, then a search ring by ring that
//! reads 32 more for each level texel it tries. Over open terrain the
//! search ends at once; over what stands in a furnished place (leaves,
//! rocks, furniture: level, and no ground for deep snow) it runs to its
//! end. The map was drawn whole once a second for as long as deep snow was
//! on: one frame a second paid for all of it, a hitch the longer the
//! farther deep snow reaches (490,000 texels at the 40 m reach on Low,
//! 1,048,576 on High).
//!
//! Here the same texels are drawn again as often, a band of rows each
//! frame: the share of the rectangle that the time since the last frame is
//! of the refresh period. Each texel is still drawn from the shelter map
//! once a period and reads nothing of the base map itself, so what it
//! holds is what the whole drawing gave it. The map is still drawn whole,
//! and cleared, when it is new or its corner moved.
// aurora-local-patch: snow-base-bands-file

/// AURORA_SNOW_BASE_WHOLE=1: the map drawn whole once a period, as before
/// the bands, for the launch (read once): to measure one against the other.
pub(crate) fn whole_asked() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| std::env::var_os("AURORA_SNOW_BASE_WHOLE").is_some_and(|v| v != "0"))
}

/// Where the next band starts in the rectangle drawn (a row from its top).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Bands {
    cursor: u32,
}

impl Bands {
    /// The texels drawn this frame (x, y, width, height) of `rect`, the
    /// base map's texels deep snow reaches: all of it when `whole`, else
    /// the band of rows from where the last one ended, `share` of its
    /// height (the time since the last frame over the refresh period), a
    /// row at least; a band ends at the rectangle's last row and the next
    /// one starts again from its first.
    pub(crate) fn next(&mut self, whole: bool, rect: [u32; 4], share: f32) -> [u32; 4] {
        let height = rect[3];
        if whole || height == 0 {
            self.cursor = 0;
            return rect;
        }
        let first = if self.cursor < height { self.cursor } else { 0 };
        let share = if share.is_finite() { share.clamp(0.0, 1.0) } else { 1.0 };
        let rows = ((height as f32 * share).ceil() as u32).clamp(1, height - first);
        self.cursor = (first + rows) % height;
        [rect[0], rect[1] + first, rect[2], rows]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RECT: [u32; 4] = [100, 200, 700, 600];

    #[test]
    fn a_new_map_is_drawn_whole_and_the_bands_start_from_its_top() {
        let mut bands = Bands { cursor: 321 };
        assert_eq!(bands.next(true, RECT, 0.01), RECT);
        assert_eq!(bands.next(false, RECT, 0.1), [100, 200, 700, 60]);
    }

    #[test]
    fn every_row_is_drawn_once_a_period_whatever_the_frame_rate() {
        for frames in [1u32, 7, 40, 144, 1000] {
            let mut bands = Bands::default();
            let mut drawn = vec![0u32; RECT[3] as usize];
            let mut time = 0.0f32;
            let step = 1.0 / frames as f32;
            // (one period, and what a band cut at the last row leaves over)
            while drawn.contains(&0) {
                let [x, y, w, h] = bands.next(false, RECT, step);
                assert_eq!((x, w), (RECT[0], RECT[2]));
                assert!(h >= 1 && y >= RECT[1] && y + h <= RECT[1] + RECT[3], "inside the rectangle");
                for row in y..y + h {
                    drawn[(row - RECT[1]) as usize] += 1;
                }
                time += step;
            }
            assert!(
                drawn.iter().all(|n| *n == 1),
                "{frames} frames a period: no row twice before all once"
            );
            // (rounded up to whole rows: never slower than a period)
            assert!(time <= 1.0 + step + 1e-3, "{frames} frames a period: all of it in {time} periods");
        }
    }

    #[test]
    fn a_band_ends_at_the_last_row_and_the_next_starts_again() {
        let mut bands = Bands::default();
        assert_eq!(bands.next(false, RECT, 0.75), [100, 200, 700, 450]);
        assert_eq!(bands.next(false, RECT, 0.75), [100, 650, 700, 150], "cut at the last row");
        assert_eq!(bands.next(false, RECT, 0.75), [100, 200, 700, 450]);
    }

    #[test]
    fn a_long_frame_draws_all_of_it_and_a_short_one_a_row() {
        let mut bands = Bands::default();
        assert_eq!(bands.next(false, RECT, 3.0), RECT);
        assert_eq!(bands.next(false, RECT, f32::NAN), RECT);
        assert_eq!(bands.next(false, RECT, 0.0), [100, 200, 700, 1]);
        assert_eq!(bands.next(false, RECT, -1.0), [100, 201, 700, 1]);
    }

    #[test]
    fn a_rectangle_that_shrank_under_the_cursor_starts_again() {
        let mut bands = Bands { cursor: 590 };
        assert_eq!(bands.next(false, [0, 0, 300, 100], 0.1), [0, 0, 300, 10]);
        // none to draw: all of none
        assert_eq!(bands.next(false, [5, 5, 0, 0], 0.1), [5, 5, 0, 0]);
    }
}
