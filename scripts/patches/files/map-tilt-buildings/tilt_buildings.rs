// aurora-local-patch: map-tilt-buildings-module
//! The tilted map's buildings: the boxes the surveys of the regions seen
//! hold (far_terrain/survey.rs), as plain blocks in their roof's color,
//! drawn with the tile they stand on.

use super::TiltView;
use super::relief::RAISE;
use crate::far_terrain::Cell;
use crate::far_terrain::map_buildings::{Building, MOST, MapBuildings};
use crate::ui::worldmap::WorldMapUi;
use crate::ui::worldmap::projection::Projection;
use crate::world::World;
use egui::{Color32, Mesh, Rect, Vec2, vec2};
use std::collections::HashMap;
use std::sync::Arc;

/// Points a region at which the boxes start to show, and are whole.
const FROM: f32 = 48.0;
const WHOLE: f32 = 64.0;
/// Boxes drawn in a frame, about.
const BUDGET: usize = 6000;
/// A box narrower than that on screen is left out (points).
const SMALLEST: f32 = 2.0;
/// Regions past which the view is too wide for boxes.
const REGIONS: u64 = 1024;

/// The boxes of the regions in view.
pub(super) struct Buildings {
    regions: HashMap<Cell, Arc<Vec<Building>>>,
    /// Boxes drawn of each region, the biggest.
    each: usize,
    /// Points a meter of height.
    rise: f32,
    fade: f32,
}

/// Where the map's buildings come from, for this session.
#[derive(Default)]
pub struct Source {
    /// The grid we are on, once its name is sure.
    grid: Option<String>,
    read: Option<MapBuildings>,
    /// AURORA_DEMO_MAP=tilt: made-up houses (nothing is kept in the demo).
    demo: bool,
    /// The last frame the boxes were wanted in.
    frame: u64,
}

impl Source {
    pub(super) fn demo(&mut self) {
        self.demo = true;
    }

    /// The boxes of what `view` shows, as far as they have been read.
    fn gather(&mut self, ctx: &egui::Context, view: &TiltView, rect: Rect, ppm: f32, fade: f32) -> Option<Buildings> {
        let (lo, hi) = view.bounds(rect)?;
        let first = |v: f64| (v.max(0.0) / 256.0) as u32;
        let (x0, y0, x1, y1) = (first(lo.0), first(lo.1), first(hi.0), first(hi.1));
        if u64::from(x1 - x0 + 1) * u64::from(y1 - y0 + 1) > REGIONS {
            return None;
        }
        let cells = (x0..=x1).flat_map(|x| (y0..=y1).map(move |y| (x, y)));
        let regions: HashMap<Cell, Arc<Vec<Building>>> = if self.demo {
            cells.map(|c| (c, Arc::new(demo_region(c)))).collect()
        } else {
            let grid = self.grid.as_deref()?;
            // read again after the map was closed or seen from above: the
            // region may have been visited since
            let frame = ctx.cumulative_frame_nr_for(egui::ViewportId::ROOT);
            if frame > self.frame + 1 || self.read.as_ref().is_some_and(|r| r.grid() != grid) {
                self.read = None;
            }
            self.frame = frame;
            let read = self
                .read
                .get_or_insert_with(|| MapBuildings::new(grid, crate::settings::asset_cache_dir()));
            read.update();
            let mut waiting = false;
            let regions = cells
                .filter_map(|c| {
                    let boxes = read.get(c);
                    waiting |= boxes.is_none();
                    boxes.filter(|b| !b.is_empty()).map(|b| (c, b))
                })
                .collect();
            if waiting {
                ctx.request_repaint();
            }
            regions
        };
        Some(Buildings {
            each: (BUDGET / regions.len().max(1)).clamp(8, MOST),
            regions,
            rise: ppm * RAISE,
            fade,
        })
    }
}

/// A few houses in each region, around the demo's.
fn demo_region((x, y): Cell) -> Vec<Building> {
    (0..9u32)
        .map(|k| {
            let n = x * 31 + y * 17 + k * 13;
            let (x0, y0) = ((30 + 80 * (k % 3) + n % 5 * 4) as f32, (30 + 80 * (k / 3) + n % 7 * 3) as f32);
            let side = (16 + n % 4 * 8) as f32;
            Building {
                x0,
                y0,
                x1: x0 + side,
                y1: y0 + side * 0.75,
                height: (5 + n % 6 * 3) as f32,
                roof: [(150 + n % 3 * 30) as u8, 110, (90 + n % 5 * 20) as u8],
            }
        })
        .collect()
}

impl WorldMapUi {
    /// The grid whose kept surveys the side view may read; none in the demo
    /// or before its name is sure.
    pub fn set_buildings_grid(&mut self, grid: Option<String>) {
        self.buildings.grid = grid;
    }

    /// The projection with the tilted map's buildings for this frame, while
    /// their layer is on (`wanted`): they show the surroundings, as the far
    /// terrain, under the same restrictions.
    pub(in crate::ui::worldmap) fn with_buildings(
        &mut self,
        mut proj: Projection,
        ctx: &egui::Context,
        world: &World,
        wanted: bool,
        rect: Rect,
        ppm: f32,
    ) -> Projection {
        let fade = ((ppm * 256.0 - FROM) / (WHOLE - FROM)).clamp(0.0, 1.0);
        if let Projection::Tilt(t) = &mut proj
            && wanted
            && fade > 0.0
            && crate::ui::minimap::header_image_shown(world)
        {
            t.buildings = self.buildings.gather(ctx, t, rect, ppm, fade);
        }
        proj
    }
}

impl TiltView {
    /// The boxes of the regions on a tile just drawn, the farther first.
    pub(super) fn paint_buildings(&self, painter: &egui::Painter, x: f64, y: f64, size: f64) {
        let Some(buildings) = &self.buildings else { return };
        let first = |v: f64| (v / 256.0) as u32;
        let mut shown = Vec::new();
        for i in first(x)..first(x + size) {
            for j in first(y)..first(y + size) {
                let (west, south) = (f64::from(i) * 256.0, f64::from(j) * 256.0);
                for b in buildings
                    .regions
                    .get(&(i, j))
                    .into_iter()
                    .flat_map(|r| r.iter().take(buildings.each))
                {
                    if (b.x1 - b.x0).min(b.y1 - b.y0) * self.ppm < SMALLEST {
                        continue;
                    }
                    // the corners, counter-clockwise from the south-west
                    let corners = [(b.x0, b.y0), (b.x1, b.y0), (b.x1, b.y1), (b.x0, b.y1)]
                        .map(|(x, y)| self.ground(west + f64::from(x), south + f64::from(y)));
                    shown.push((corners, *b));
                }
            }
        }
        shown.sort_by(|a, b| (b.0[0].y + b.0[2].y).total_cmp(&(a.0[0].y + a.0[2].y)));
        let mut mesh = Mesh::default();
        for (corners, b) in shown {
            self.block(&mut mesh, corners, b.height * buildings.rise, b.roof, buildings.fade);
        }
        painter.add(egui::Shape::mesh(mesh));
    }

    /// A box on the land: the walls turned to the eye, then its flat roof.
    fn block(&self, mesh: &mut Mesh, corners: [Vec2; 4], rise: f32, roof: [u8; 3], fade: f32) {
        let curve = |g: Vec2| -0.5 * self.bend * g.length_sq();
        // the roof stands over the land under its middle
        let middle = (corners[0] + corners[2]) * 0.5;
        let top = self.lift(middle) + rise;
        // the walls stand level, on the lowest land of the corners
        let low = corners.iter().map(|&g| self.lift(g)).fold(f32::INFINITY, f32::min);
        if low >= top {
            return; // the land stands over the whole roof
        }
        let feet = corners.map(|g| self.project(g).filter(|p| p.1).and_then(|_| self.place(g, low + curve(g))));
        let roofs = corners.map(|g| self.place(g, top + curve(g)));
        let ([Some(a), Some(b), Some(c), Some(d)], [Some(e), Some(f), Some(g), Some(h)]) = (feet, roofs) else {
            return;
        };
        let (feet, roofs) = ([a, b, c, d], [e, f, g, h]);
        let mut quad = |points: [egui::Pos2; 4], shade: f32| {
            let [r, g, b] = roof.map(|c| (f32::from(c) * shade) as u8);
            let color = Color32::from_rgb(r, g, b).gamma_multiply(fade);
            let n = mesh.vertices.len() as u32;
            for p in points {
                mesh.colored_vertex(p, color);
            }
            mesh.add_triangle(n, n + 1, n + 2);
            mesh.add_triangle(n, n + 2, n + 3);
        };
        let eye = vec2(0.0, self.eye_at()[1]);
        for k in 0..4 {
            let (from, to) = (corners[k], corners[(k + 1) % 4]);
            let out = vec2(to.y - from.y, from.x - to.x);
            if out.dot((from + to) * 0.5 - eye) < 0.0 {
                // the wall facing us is lighter than a side one
                let shade = 0.5 + 0.25 * (-out.normalized().y).max(0.0);
                quad([feet[k], feet[(k + 1) % 4], roofs[(k + 1) % 4], roofs[k]], shade);
            }
        }
        quad(roofs, 1.0);
    }
}
