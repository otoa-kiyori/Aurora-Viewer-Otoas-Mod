// aurora-local-patch: map-tilt-parcels-module
//! The tilted map's parcel boundaries, near: the lines of the parcel overlays
//! the connected regions sent (the mini-map's), as fainter and shorter
//! curtains of light than the region boundaries'.

use super::TiltView;
use super::borders::{Glow, PARCEL};
use crate::theme::Palette;
use crate::ui::worldmap::projection::Projection;
use crate::world::World;
use std::collections::HashMap;

/// Points a region at which the lines start to show, and are whole.
const FROM: f32 = 192.0;
const WHOLE: f32 = 256.0;
/// Overlay cells (4 m) along a 256 m cell.
const SPAN: u32 = 64;

/// A line's two ends, global meters.
type Run = [(f64, f64); 2];

/// The parcel lines of the connected regions.
pub(super) struct Parcels {
    /// The lines of each 256 m cell.
    runs: HashMap<(u32, u32), Vec<Run>>,
    glow: Glow,
}

/// A region's lines from its overlay (0x80 a south line, 0x40 a west one),
/// each inside one 256 m cell. Those on the region's own edge are left to the
/// region boundaries.
fn lines(runs: &mut HashMap<(u32, u32), Vec<Run>>, (ox, oy): (u32, u32), (cx, cy): (u32, u32), data: &[u8]) {
    for (bit, west) in [(0x80u8, false), (0x40, true)] {
        let (rows, along) = if west { (cx, cy) } else { (cy, cx) };
        for row in 1..rows {
            let mut from = None;
            for k in 0..=along {
                let index = if west { k * cx + row } else { row * cx + k };
                let on = k < along && data.get(index as usize).is_some_and(|b| b & bit != 0);
                if let Some(start) = from
                    && (!on || k % SPAN == 0)
                {
                    let point = |k: u32| {
                        let (i, j) = if west { (row, k) } else { (k, row) };
                        (f64::from(ox + i * 4), f64::from(oy + j * 4))
                    };
                    let (a, b) = (point(start), point(k));
                    let cell = ((a.0 / 256.0) as u32, (a.1 / 256.0) as u32);
                    runs.entry(cell).or_default().push([a, b]);
                    from = None;
                }
                if on && from.is_none() {
                    from = Some(k);
                }
            }
        }
    }
}

impl Projection {
    /// With the tilted map's parcel lines for this frame: near, while the
    /// mini-map's property lines are on (`wanted`), under its rules.
    pub(in crate::ui::worldmap) fn with_parcels(mut self, world: &World, p: &Palette, wanted: bool, ppm: f32) -> Projection {
        let fade = ((ppm * 256.0 - FROM) / (WHOLE - FROM)).clamp(0.0, 1.0);
        if let Projection::Tilt(t) = &mut self
            && wanted
            && fade > 0.0
            && crate::ui::minimap::header_image_shown(world)
        {
            let mut runs = HashMap::new();
            for (handle, (cx, cy, data)) in &world.map.overlays {
                if world.regions.contains_key(handle) {
                    lines(&mut runs, aurora_net::handle_to_origin(*handle), (*cx, *cy), data);
                }
            }
            t.parcels = Some(Parcels {
                runs,
                glow: PARCEL.lit(p.violet, fade, ppm),
            });
        }
        self
    }
}

impl TiltView {
    /// The parcel lines on a tile just drawn.
    pub(super) fn paint_parcels(&self, painter: &egui::Painter, x: f64, y: f64, size: f64) {
        let Some(parcels) = &self.parcels else { return };
        let first = |v: f64| (v / 256.0) as u32;
        for i in first(x)..first(x + size) {
            for j in first(y)..first(y + size) {
                for &[a, b] in parcels.runs.get(&(i, j)).into_iter().flatten() {
                    self.curtain(painter, a, b, parcels.glow);
                }
            }
        }
    }
}
