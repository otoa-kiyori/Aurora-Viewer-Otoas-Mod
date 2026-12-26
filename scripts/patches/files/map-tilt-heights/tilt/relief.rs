// aurora-local-patch: map-tilt-heights-module
//! The side view's land: regions raised by the heights kept of them on this
//! PC (far_terrain/heights.rs). Nothing is asked of the grid; a region never
//! kept stays flat.

use super::TiltView;
use crate::far_terrain::map_heights::MapHeights;
use crate::far_terrain::survey::sample_at;
use crate::far_terrain::{Cell, RegionHeights, SAMPLES};
use crate::ui::worldmap::WorldMapUi;
use egui::{Pos2, Rect, Vec2, vec2};
use std::collections::HashMap;
use std::sync::Arc;

/// Heights are drawn this much taller than they are, to read from afar.
pub(super) const RAISE: f32 = 1.5;
/// Heights are counted from Second Life's sea level (m).
const SEA: f32 = 20.0;
/// Points a region at which the land starts to rise, and stands whole.
const FROM: f32 = 16.0;
const WHOLE: f32 = 32.0;
/// Steps along a ray, to find the hill it meets.
const STEPS: u8 = 96;
/// How near a region line a point is on it (m): well over the rounding of
/// the view's turns, well under what a map shows.
const LINE: f64 = 0.05;
/// Regions past which the view is too wide to raise.
const REGIONS: u64 = 10_000;

/// The heights of the regions in view.
pub(super) struct Relief {
    regions: HashMap<Cell, Arc<RegionHeights>>,
    /// Points a meter of height.
    rise: f32,
    /// The highest of them, points.
    top: f32,
}

impl Relief {
    /// How high the land stands at a global position, points.
    fn height(&self, x: f64, y: f64) -> f32 {
        if x < 0.0 || y < 0.0 {
            return 0.0;
        }
        // a point within rounding of a region line is on it: the view's
        // turns and moves change its last digits (tile and curtain corners
        // lie on the lines), and it must not change region with them
        let on_line = |v: f64| {
            let line = (v / 256.0).round() * 256.0;
            if (v - line).abs() < LINE { line } else { v }
        };
        let (x, y) = (on_line(x), on_line(y));
        let cell = ((x / 256.0) as u32, (y / 256.0) as u32);
        self.regions.get(&cell).map_or(0.0, |h| {
            let (lx, ly) = ((x % 256.0) as f32, (y % 256.0) as f32);
            // between the samples, as RegionHeights::between, but each
            // sample through `sample`
            let ((i, fx), (j, fy)) = (sample_at(lx), sample_at(ly));
            let at = |i: usize, j: usize| self.sample(cell, h, i, j);
            let a = at(i, j) + (at(i + 1, j) - at(i, j)) * fx;
            let b = at(i, j + 1) + (at(i + 1, j + 1) - at(i, j + 1)) * fx;
            ((a + (b - a) * fy).max(h.water) - SEA).max(0.0) * self.rise
        })
    }

    /// A sample of a region's grid. On the region's rim it is the mean of
    /// the samples that meet there (up to four at a corner; the region's
    /// own where a neighbour is not kept). Each region keeps its own edge,
    /// and the two sides of a line differ; a point on the line is given to
    /// either region by rounding, so it took either height as the view
    /// turned. Read this way, both sides give the same one.
    fn sample(&self, cell: Cell, own: &RegionHeights, i: usize, j: usize) -> f32 {
        let last = SAMPLES - 1;
        // the regions that share a sample of this index, next to this one
        // (offset in regions, index in theirs)
        let side = |k: usize| -> ([(i64, usize); 2], usize) {
            if k == 0 {
                ([(-1, last), (0, 0)], 2)
            } else if k == last {
                ([(0, last), (1, 0)], 2)
            } else {
                ([(0, k), (0, k)], 1)
            }
        };
        let ((xs, nx), (ys, ny)) = (side(i), side(j));
        let (mut sum, mut count) = (0.0, 0u32);
        for &(dx, x) in &xs[..nx] {
            for &(dy, y) in &ys[..ny] {
                let neighbour = || {
                    let c = (
                        u32::try_from(i64::from(cell.0) + dx).ok()?,
                        u32::try_from(i64::from(cell.1) + dy).ok()?,
                    );
                    self.regions.get(&c)
                };
                let kept = if (dx, dy) == (0, 0) { Some(own) } else { neighbour().map(|h| &**h) };
                if let Some(h) = kept {
                    sum += h.at(x, y);
                    count += 1;
                }
            }
        }
        // (the region's own is always one of them)
        sum / count.max(1) as f32
    }
}

/// Where the map's heights come from, for this session.
#[derive(Default)]
pub struct Source {
    /// The grid we are on, once its name is sure.
    grid: Option<String>,
    read: Option<MapHeights>,
    /// AURORA_DEMO_MAP=tilt: made-up hills (nothing is kept in the demo).
    demo: bool,
    /// The last frame the heights were wanted in.
    frame: u64,
}

impl Source {
    pub(super) fn demo(&mut self) {
        self.demo = true;
    }

    /// The heights of what `view` shows, as far as they have been read; none
    /// when the regions are too small on screen.
    pub(super) fn gather(&mut self, ctx: &egui::Context, view: &TiltView, rect: Rect, ppm: f32) -> Option<Relief> {
        let fade = ((ppm * 256.0 - FROM) / (WHOLE - FROM)).clamp(0.0, 1.0);
        if fade == 0.0 {
            return None;
        }
        let (lo, hi) = view.bounds(rect)?;
        let first = |v: f64| (v.max(0.0) / 256.0) as u32;
        let (x0, y0, x1, y1) = (first(lo.0), first(lo.1), first(hi.0), first(hi.1));
        if u64::from(x1 - x0 + 1) * u64::from(y1 - y0 + 1) > REGIONS {
            return None;
        }
        let cells = (x0..=x1).flat_map(|x| (y0..=y1).map(move |y| (x, y)));
        let regions: HashMap<Cell, Arc<RegionHeights>> = if self.demo {
            cells.filter_map(|c| Some((c, Arc::new(demo_region(c)?)))).collect()
        } else {
            let grid = self.grid.as_deref()?;
            // read again after the map was closed or seen from above: the
            // land may have been visited since
            let frame = ctx.cumulative_frame_nr_for(egui::ViewportId::ROOT);
            if frame > self.frame + 1 || self.read.as_ref().is_some_and(|r| r.grid() != grid) {
                self.read = None;
            }
            self.frame = frame;
            let read = self
                .read
                .get_or_insert_with(|| MapHeights::new(grid, crate::settings::asset_cache_dir()));
            read.update();
            let mut waiting = false;
            let regions = cells
                .filter_map(|c| match read.get(c) {
                    Some(h) => Some((c, h?)),
                    None => {
                        waiting = true;
                        None
                    }
                })
                .collect();
            if waiting {
                ctx.request_repaint();
            }
            regions
        };
        let rise = ppm * RAISE * fade;
        let highest = regions
            .values()
            .flat_map(|h| (0..SAMPLES * SAMPLES).step_by(3).map(move |k| h.at(k % SAMPLES, k / SAMPLES)))
            .fold(SEA, f32::max);
        Some(Relief {
            regions,
            rise,
            top: (highest - SEA) * rise,
        })
    }
}

/// A hill in most regions, around the demo's.
fn demo_region((x, y): Cell) -> Option<RegionHeights> {
    let tall = ((x * 7 + y * 13) % 11) as f32;
    let heights: Vec<f32> = (0..SAMPLES * SAMPLES)
        .map(|k| {
            let at = |i: usize| (i as f32 / (SAMPLES - 1) as f32 * std::f32::consts::PI).sin();
            18.0 + tall * 9.0 * at(k % SAMPLES) * at(k / SAMPLES)
        })
        .collect();
    RegionHeights::new(&heights, 20.0, 0)
}

impl TiltView {
    /// How high the land stands at a ground point.
    pub(super) fn lift(&self, g: Vec2) -> f32 {
        self.relief.as_ref().map_or(0.0, |r| {
            let (x, y) = self.global(g);
            r.height(x, y)
        })
    }

    /// The global position under a screen point, on the land: the first hill
    /// along the ray, else the ground.
    pub(in crate::ui::worldmap) fn pick(&self, p: Pos2) -> Option<(f64, f64)> {
        let Some(relief) = &self.relief else { return self.to_global(p) };
        let d = self.ray(p);
        let [_, ey, ez] = self.eye_at();
        let at = |t: f32| vec2(t * d[0], ey + t * d[1]);
        let above = |t: f32| {
            let g = at(t);
            ez + t * d[2] - (self.lift(g) - 0.5 * self.bend * g.length_sq())
        };
        let ground = self.ground_hit(d);
        let end = ground.unwrap_or(self.eye * 4.0);
        let start = if d[2] < 0.0 {
            ((ez - relief.top) / -d[2]).clamp(0.0, end)
        } else {
            0.0
        };
        let mut last = start;
        for i in 1..=STEPS {
            let mut t = start + (end - start) * f32::from(i) / f32::from(STEPS);
            if above(t) <= 0.0 {
                for _ in 0..10 {
                    let mid = 0.5 * (last + t);
                    if above(mid) <= 0.0 { t = mid } else { last = mid }
                }
                return Some(self.global(at(t)));
            }
            last = t;
        }
        ground.map(|t| self.global(at(t)))
    }

    /// How far from the eye a global position lies, for drawing back to
    /// front.
    pub(in crate::ui::worldmap) fn far(&self, x: f64, y: f64) -> f32 {
        self.ground(x, y).y
    }
}

impl WorldMapUi {
    /// The grid whose kept heights the side view may read; none in the demo
    /// or before its name is sure.
    pub fn set_relief_grid(&mut self, grid: Option<String>) {
        self.relief.grid = grid;
    }
}
