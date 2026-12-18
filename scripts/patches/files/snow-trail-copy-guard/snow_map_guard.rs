//! Aurora Weather: whether the snow footprints' map can be drawn and copied
//! this frame.
//!
//! The footprints' pass draws into the map's target and copies
//! `SNOW_TRAIL_SIZE` texels a side from it. The renderer gives the map that
//! size early in the frame, but `WaterGpu::prepare` runs later in the same
//! frame and makes the whole of the water effects again when the ripple
//! field's resolution changes (an arrival, the water effects turned on or
//! off, the scene paused and resumed, a logout): the maps it makes are one
//! texel a side until the next frame sizes them. The copy then read past
//! the map, wgpu refused it and the frame's single submit with it. Deep
//! snow's maps are asked the same question (`base_made`, renderer.rs).
// aurora-local-patch: snow-trail-copy-guard-module

/// The footprints' map (`WaterGpu::snow_trail_size` texels a side) is the
/// size the pass draws and copies (`wanted`).
pub(crate) fn map_made(texels: u32, wanted: u32) -> bool {
    texels == wanted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_one_texel_map_is_neither_drawn_nor_copied() {
        let wanted = crate::water_effects::SNOW_TRAIL_SIZE;
        // (what `WaterGpu::new` makes, until the next frame sizes it)
        assert!(!map_made(1, wanted));
        assert!(!map_made(0, wanted));
        assert!(!map_made(wanted / 2, wanted));
        assert!(map_made(wanted, wanted));
    }

    /// The question is asked before the redraw is taken: asked after, a
    /// frame left out would still count as drawn, and the map would stay
    /// empty until the next redraw was due.
    #[test]
    fn the_pass_asks_for_the_map_before_it_takes_the_redraw() {
        let source = include_str!("renderer.rs");
        let takes = source.find(".redraw(prints_drawn").expect("the footprints' pass takes its redraw");
        let asked = source
            .find("let trail_made = crate::snow_map_guard::map_made(self.water_effects.snow_trail_size, ")
            .expect("the pass asks for the map");
        assert!(asked < takes);
        let condition = &source[source[..takes].rfind("if ").expect("its condition")..takes];
        assert!(condition.starts_with("if trail_made && "), "{condition}");
        // one pass, one copy: nothing else copies the map's target
        assert_eq!(source.matches("snow_trail_target.as_image_copy()").count(), 1);
    }
}
