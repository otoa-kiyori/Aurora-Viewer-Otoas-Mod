// aurora-local-patch: map-tilt-borders-module
//! The tilted map's region boundaries: a curtain of dim light standing on
//! each, a glowing line at its foot on the land and a sheet rising from it
//! that fades out. Light only, added to what is behind and never covering it,
//! each drawn with the tile it stands on. Only around the regions the map
//! knows.

use super::TiltView;
use super::relief::RAISE;
use crate::theme::Palette;
use crate::ui::worldmap::projection::Projection;
use crate::world::World;
use egui::{Color32, Mesh, Pos2, Rect, Stroke};
use std::collections::HashMap;

const NORTH: u8 = 1;
const EAST: u8 = 2;
const SOUTH: u8 = 4;
const WEST: u8 = 8;
/// Points a region at which the lines start to show, and are whole.
const FROM: f32 = 24.0;
const WHOLE: f32 = 96.0;
/// Points between two points of a curtain.
const STEP: f32 = 12.0;

/// A curtain's look: its height in the world (m, raised as the land is) and
/// the share of the light's color at its foot and in its ground line.
#[derive(Clone, Copy)]
pub(super) struct Curtain {
    height: f32,
    sheet: f32,
    line: f32,
}

// The curtains' strengths and heights, to tune by eye.
/// Regions.
const REGION: Curtain = Curtain {
    height: 20.0,
    sheet: 0.24,
    line: 0.40,
};

/// A curtain as this frame draws it.
#[derive(Clone, Copy)]
pub(super) struct Glow {
    sheet: Color32,
    line: Color32,
    /// Its height, points.
    rise: f32,
}

impl Curtain {
    /// In `color`'s light, `fade` of its strength, at `ppm` points a meter.
    pub(super) fn lit(self, color: Color32, fade: f32, ppm: f32) -> Glow {
        Glow {
            sheet: color.gamma_multiply(self.sheet * fade).additive(),
            line: color.gamma_multiply(self.line * fade).additive(),
            rise: self.height * RAISE * ppm,
        }
    }
}

/// The boundaries in view.
pub(super) struct Borders {
    /// The known 256 m cells, and which of their sides are a region's edge.
    cells: HashMap<(u32, u32), u8>,
    glow: Glow,
}

impl Projection {
    /// With the tilted map's region boundaries for this frame; unchanged
    /// elsewhere.
    pub(in crate::ui::worldmap) fn with_borders(mut self, world: &World, p: &Palette, rect: Rect, ppm: f32, wanted: bool) -> Projection {
        let fade = ((ppm * 256.0 - FROM) / (WHOLE - FROM)).clamp(0.0, 1.0);
        if let Projection::Tilt(t) = &mut self
            && wanted
            && fade > 0.0
            && let Some((lo, hi)) = t.bounds(rect)
        {
            let cell = |v: f64| (v.max(0.0) / 256.0) as u32;
            let (x0, y0, x1, y1) = (cell(lo.0), cell(lo.1), cell(hi.0), cell(hi.1));
            let mut cells = HashMap::new();
            for (&(x, y), sim) in &world.map.sims {
                let (nx, ny) = ((sim.size_x / 256).max(1), (sim.size_y / 256).max(1));
                if x > x1 || y > y1 || x + nx <= x0 || y + ny <= y0 {
                    continue;
                }
                for i in 0..nx {
                    for j in 0..ny {
                        let mut sides = 0;
                        for (side, edge) in [(NORTH, j + 1 == ny), (EAST, i + 1 == nx), (SOUTH, j == 0), (WEST, i == 0)] {
                            if edge {
                                sides |= side;
                            }
                        }
                        cells.insert((x + i, y + j), sides);
                    }
                }
            }
            t.borders = Some(Borders {
                cells,
                glow: REGION.lit(p.violet, fade, ppm),
            });
        }
        self
    }
}

impl TiltView {
    /// The boundaries of the regions on a tile just drawn. Each cell draws
    /// the sides turned away from the eye, which nothing drawn later covers,
    /// and a near side only where no neighbour is known to draw it.
    pub(super) fn paint_borders(&self, painter: &egui::Painter, x: f64, y: f64, size: f64) {
        let Some(borders) = &self.borders else { return };
        let (sin, cos) = self.yaw;
        let away = if cos >= 0.0 { NORTH } else { SOUTH } | if sin >= 0.0 { EAST } else { WEST };
        let first = |v: f64| (v / 256.0) as u32;
        for i in first(x)..first(x + size) {
            for j in first(y)..first(y + size) {
                let Some(&sides) = borders.cells.get(&(i, j)) else { continue };
                let (w, s) = (f64::from(i) * 256.0, f64::from(j) * 256.0);
                let (e, n) = (w + 256.0, s + 256.0);
                for (side, neighbour, a, b) in [
                    (NORTH, Some((i, j + 1)), (w, n), (e, n)),
                    (EAST, Some((i + 1, j)), (e, s), (e, n)),
                    (SOUTH, j.checked_sub(1).map(|j| (i, j)), (w, s), (e, s)),
                    (WEST, i.checked_sub(1).map(|i| (i, j)), (w, s), (w, n)),
                ] {
                    let theirs = neighbour.is_some_and(|c| borders.cells.contains_key(&c));
                    if sides & side != 0 && (away & side != 0 || !theirs) {
                        self.curtain(painter, a, b, borders.glow);
                    }
                }
            }
        }
    }

    /// A curtain along a line on the land, broken at the horizon.
    pub(super) fn curtain(&self, painter: &egui::Painter, a: (f64, f64), b: (f64, f64), glow: Glow) {
        let along = |f: f64| self.ground(a.0 + (b.0 - a.0) * f, a.1 + (b.1 - a.1) * f);
        // thinner far off
        let depth = (along(0.5).y * self.pitch.0 + self.eye).max(self.eye * 0.1);
        let line = Stroke::new(1.5 * (self.eye / depth).clamp(0.35, 1.4), glow.line);
        let length = (b.0 - a.0).hypot(b.1 - a.1) as f32 * self.ppm;
        let steps = (length / STEP).ceil().clamp(1.0, 32.0) as u8;
        let (mut foot, mut sheet) = (Vec::new(), Mesh::default());
        let flush = |foot: &mut Vec<Pos2>, sheet: &mut Mesh| {
            if foot.len() > 1 {
                painter.add(egui::Shape::mesh(std::mem::take(sheet)));
                painter.add(egui::Shape::line(std::mem::take(foot), line));
            }
            foot.clear();
            sheet.clear();
        };
        for i in 0..=steps {
            let g = along(f64::from(i) / f64::from(steps));
            let top = self.place(g, self.lift(g) - 0.5 * self.bend * g.length_sq() + glow.rise);
            match (self.project(g), top) {
                (Some((p, true)), Some(top)) => {
                    let n = sheet.vertices.len() as u32;
                    sheet.colored_vertex(p, glow.sheet);
                    sheet.colored_vertex(top, Color32::TRANSPARENT);
                    if n > 0 {
                        sheet.add_triangle(n - 2, n - 1, n);
                        sheet.add_triangle(n - 1, n + 1, n);
                    }
                    foot.push(p);
                }
                _ => flush(&mut foot, &mut sheet),
            }
        }
        flush(&mut foot, &mut sheet);
    }
}
