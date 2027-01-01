//! Aurora Weather: two choices of this computer for the snow footprints,
//! beside how far around they are kept: how many texels a side their map
//! has, and how large a print is drawn on it.
//!
//! The map (upstream's `SNOW_TRAIL_SIZE`, 2048 texels a side) has each
//! print drawn into it once, a band of its rows drawn again every frame
//! (the whole map every half second) and what changed copied: a smaller
//! one costs less of each (a quarter of the texels at 1024, a sixteenth at
//! 512) and takes 8 or 2 MB of video memory where it took 32, each print
//! coarser on it. A change of either choice draws the map afresh. No shader holds the size: they read it from the texture (env.wgsl
//! `snow_pressed`, `snow_pressed_smooth`).
//!
//! The print size scales what is drawn of a print on the map, its dent and
//! the snow pushed up round it together, about its centre (env.wgsl
//! `snow_print_place`, and the quad of `vs_snow_print`). A drag joining two of
//! a foot's prints keeps the length of the move it joins: only its width
//! and its round ends scale, so a dragged foot's trench stays in one piece.
//! At 1 the prints are drawn as before, to the bit.
//!
//! Both are this viewer's drawing only: the prints the region keeps, and
//! every rule that decides when one is pressed, are as they were.
// aurora-local-patch: snow-print-options-render

/// The map's size by default (texels a side): upstream's.
pub const MAP_DEFAULT: u32 = crate::water_effects::SNOW_TRAIL_SIZE;

/// The sizes the footprints' map can have (texels a side).
pub const MAP_SIZES: [u32; 3] = [512, 1024, MAP_DEFAULT];

/// The map's size for the one asked for (a setting, a launch variable, a
/// settings file edited by hand): the nearest it can have, the smaller of
/// two as near.
pub fn map_texels(asked: u32) -> u32 {
    MAP_SIZES.into_iter().min_by_key(|size| size.abs_diff(asked)).unwrap_or(MAP_DEFAULT)
}

/// How large a print may be drawn: 1 as it was pressed.
pub const PRINT_SIZE: std::ops::RangeInclusive<f32> = 0.5..=1.5;

/// The print size for the one asked for: within `PRINT_SIZE`, and 1 for
/// what is not a number.
pub fn print_size(asked: f32) -> f32 {
    if asked.is_finite() {
        asked.clamp(*PRINT_SIZE.start(), *PRINT_SIZE.end())
    } else {
        1.0
    }
}

/// A print's ground bounds (upstream's `snow_print_bounds`, for the print
/// as pressed) for the size it is drawn at: grown about their centre above
/// 1 (a drag grows less, its length kept: these hold it), as they are
/// below (more than the print covers then: only more texels drawn again).
pub fn print_bounds(b: [f32; 4], size: f32) -> [f32; 4] {
    let size = print_size(size);
    if size <= 1.0 {
        return b;
    }
    let (cx, cy) = ((b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5);
    let (hx, hy) = ((b[2] - b[0]) * 0.5 * size, (b[3] - b[1]) * 0.5 * size);
    [cx - hx, cy - hy, cx + hx, cy + hy]
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec2;

    #[test]
    fn the_map_has_one_of_three_sizes_and_the_prints_a_size_within_their_range() {
        assert_eq!(MAP_SIZES, [512, 1024, 2048]);
        assert_eq!(MAP_DEFAULT, 2048);
        for size in MAP_SIZES {
            assert_eq!(map_texels(size), size);
        }
        // anything else: the nearest
        assert_eq!(map_texels(0), 512);
        assert_eq!(map_texels(1), 512);
        assert_eq!(map_texels(700), 512);
        assert_eq!(map_texels(768), 512, "as near to both: the smaller");
        assert_eq!(map_texels(800), 1024);
        assert_eq!(map_texels(1600), 2048);
        assert_eq!(map_texels(4096), 2048);
        assert_eq!(map_texels(u32::MAX), 2048);
        assert_eq!(print_size(1.0), 1.0);
        assert_eq!(print_size(0.5), 0.5);
        assert_eq!(print_size(1.5), 1.5);
        assert_eq!(print_size(0.72), 0.72);
        assert_eq!(print_size(0.0), 0.5);
        assert_eq!(print_size(-3.0), 0.5);
        assert_eq!(print_size(9.0), 1.5);
        assert_eq!(print_size(f32::INFINITY), 1.0);
        assert_eq!(print_size(f32::NAN), 1.0);
    }

    #[test]
    fn the_shaders_read_the_size_of_the_map_and_scale_the_whole_print() {
        let env: String = include_str!("shaders/env.wgsl").split_whitespace().collect::<Vec<_>>().join(" ");
        for line in [
            // the map's texels come from the texture, wherever they are read
            "let o = 0.75 / f32(textureDimensions(snow_trail).x);",
            "let per = 0.03125 * f32(textureDimensions(snow_trail).x) / extent / 3.0;",
            "let size = f32(textureDimensions(snow_trail).x);",
            // the print's size: none given is 1
            "return select(1.0, frame.snow_print.x, frame.snow_print.x > 0.0);",
            // as pressed at 1, to the bit
            "if (size == 1.0) { return xy; }",
            "if (oval >= 0.0) { return stamp.xy + d / size; }",
            "let half_wide = max(stamp.w * -oval, 0.03);",
            "let straight = max(stamp.w - half_wide, 0.0);",
            "let on = clamp(u, -straight, straight);",
            "return stamp.xy + along * (on + (u - on) / size) + side * (dot(d, side) / size);",
            // the dent and the pushed snow at the same place of the print
            "let at = snow_print_place(in.world, in.stamp, in.oval, snow_print_size());",
            "var d = snow_trail_stamp(at, in.stamp, in.oval) * in.depth;",
            "var pushed = snow_print_push(at, in.stamp, in.oval) * in.depth;",
            // and the quad that holds them
            "let print_size = snow_print_size();",
            "let straight = select(0.0, max(a.w - max(a.w * -b.w, 0.03), 0.0), b.w < 0.0);",
            "reach = straight + (reach - straight) * print_size;",
            "half_wide *= print_size;",
        ] {
            assert!(env.contains(line), "env.wgsl no longer has: {line}");
        }
        // no other reader of the map's size (upstream's carry of the kept
        // map is the fourth: it reads the size too, never a constant)
        assert_eq!(env.matches("textureDimensions(snow_trail)").count(), 4);
        assert!(crate::common_shader().contains("    snow_print: vec4<f32>,"));
    }

    /// env.wgsl `snow_print_place`, in Rust: where `xy` reads a print (`stamp`:
    /// x, y, heading, half length) drawn `size` times as large.
    fn print_at(xy: Vec2, stamp: [f32; 4], oval: f32, size: f32) -> Vec2 {
        if size == 1.0 {
            return xy;
        }
        let centre = Vec2::new(stamp[0], stamp[1]);
        let d = xy - centre;
        if oval >= 0.0 {
            return centre + d / size;
        }
        let along = Vec2::from_angle(stamp[2]);
        let side = along.perp();
        let half_wide = (stamp[3] * -oval).max(0.03);
        let straight = (stamp[3] - half_wide).max(0.0);
        let u = d.dot(along);
        let on = u.clamp(-straight, straight);
        centre + along * (on + (u - on) / size) + side * (d.dot(side) / size)
    }

    #[test]
    fn a_print_scales_about_its_centre_and_a_drag_keeps_its_length() {
        let near = |a: Vec2, b: Vec2| a.distance(b) < 1e-5;
        let centre = Vec2::new(10.0, 20.0);
        let sole = [10.0, 20.0, 0.0, 0.14];
        // as pressed: every place reads itself, to the bit
        let p = Vec2::new(10.137, 19.951);
        assert_eq!(print_at(p, sole, 0.0, 1.0), p);
        assert_eq!(print_at(p, sole, -0.4, 1.0), p);
        // half as large: the print's edge 14 cm out is read 7 cm out, on
        // every side; one and a half times: 21 cm out
        for (size, oval) in [(0.5, 0.0), (1.5, 0.0), (0.5, 0.6), (1.5, 1.0)] {
            for way in [Vec2::X, Vec2::Y, -Vec2::X, Vec2::new(0.6, -0.8)] {
                assert!(
                    near(print_at(centre + way * 0.14 * size, sole, oval, size), centre + way * 0.14),
                    "{size} {oval}"
                );
            }
            assert!(near(print_at(centre, sole, oval, size), centre));
        }
        // a drag 30 cm long (half) and 6 cm wide (half), along x: its
        // straight part is 24 cm each way
        let drag = [10.0, 20.0, 0.0, 0.3];
        for size in [0.5, 1.5] {
            // along its axis the move reads itself, end to end: the trench
            // is as long as the foot was dragged
            for u in [-0.24, -0.1, 0.0, 0.2, 0.24] {
                assert!(
                    near(print_at(centre + Vec2::X * u, drag, -0.2, size), centre + Vec2::X * u),
                    "{size} {u}"
                );
            }
            // its width scales all along
            let wall = centre + Vec2::new(0.1, 0.06 * size);
            assert!(near(print_at(wall, drag, -0.2, size), centre + Vec2::new(0.1, 0.06)), "{size}");
            // and so do its round ends, past the move
            let tip = centre + Vec2::X * (0.24 + 0.06 * size);
            assert!(near(print_at(tip, drag, -0.2, size), centre + Vec2::X * 0.3), "{size}");
            let back = centre - Vec2::X * (0.24 + 0.06 * size);
            assert!(near(print_at(back, drag, -0.2, size), centre - Vec2::X * 0.3), "{size}");
        }
    }

    #[test]
    fn a_print_drawn_larger_has_larger_bounds() {
        let b = [1.0, 2.0, 3.0, 6.0];
        assert_eq!(print_bounds(b, 1.0), b);
        assert_eq!(print_bounds(b, 0.5), b, "smaller: the bounds as pressed");
        assert_eq!(print_bounds(b, f32::NAN), b);
        assert_eq!(print_bounds(b, 1.5), [0.5, 1.0, 3.5, 7.0]);
        assert_eq!(print_bounds(b, 9.0), [0.5, 1.0, 3.5, 7.0], "within the range");
    }
}
