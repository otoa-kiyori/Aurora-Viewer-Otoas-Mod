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
/// Regions raised to each side of the middle of the view at most (99 by 99
/// in all). A wider view (a strong tilt shows out to the horizon) keeps the
/// land beyond flat: it is small on screen there.
const AROUND_MIDDLE: u32 = 49;
/// The view follows the height of the land under its middle with this time
/// constant (s).
const LEVEL_TAU: f32 = 0.12;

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
    /// The height the view looks at (raised meters): the land under its
    /// middle, followed smoothly; and the last frame it was followed in.
    level: f32,
    shown: u64,
}

impl Source {
    pub(super) fn demo(&mut self) {
        self.demo = true;
    }

    /// The heights of what `view` shows, and the view set to look at the
    /// land under its middle: what the map centres on is drawn there, at the
    /// height it stands at. With no heights the view looks at sea level.
    pub(super) fn raise(&mut self, ctx: &egui::Context, view: &mut TiltView, rect: Rect, ppm: f32) -> Option<Relief> {
        let frame = ctx.cumulative_frame_nr_for(egui::ViewportId::ROOT);
        if frame > self.shown + 1 {
            self.level = 0.0;
        }
        self.shown = frame;
        // (kept in meters: a zoom scales it with the land, at once)
        view.level = self.level * ppm;
        let relief = self.gather(ctx, view, rect, ppm);
        let target = relief.as_ref().map_or(0.0, |r| r.height(view.origin.0, view.origin.1) / ppm);
        let dt = ctx.input(|i| i.stable_dt).min(0.1);
        self.level += (target - self.level) * (1.0 - (-dt / LEVEL_TAU).exp());
        if (target - self.level).abs() * ppm < 0.25 {
            self.level = target;
        } else {
            ctx.request_repaint();
        }
        view.level = self.level * ppm;
        relief
    }

    /// The heights of what `view` shows, as far as they have been read; none
    /// when the regions are too small on screen.
    fn gather(&mut self, ctx: &egui::Context, view: &TiltView, rect: Rect, ppm: f32) -> Option<Relief> {
        let fade = ((ppm * 256.0 - FROM) / (WHOLE - FROM)).clamp(0.0, 1.0);
        if fade == 0.0 {
            return None;
        }
        let (lo, hi) = view.bounds(rect)?;
        let first = |v: f64| (v.max(0.0) / 256.0) as u32;
        let (x0, y0, x1, y1) = (first(lo.0), first(lo.1), first(hi.0), first(hi.1));
        // the nearest part of a view too wide to raise whole
        let (cx, cy) = (first(view.origin.0).clamp(x0, x1), first(view.origin.1).clamp(y0, y1));
        let (x0, y0) = (x0.max(cx.saturating_sub(AROUND_MIDDLE)), y0.max(cy.saturating_sub(AROUND_MIDDLE)));
        let (x1, y1) = (x1.min(cx + AROUND_MIDDLE), y1.min(cy + AROUND_MIDDLE));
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
            // (a region asked about again is read while its old answer
            // stands: the frame that takes the new one must come)
            if waiting || read.busy() {
                ctx.request_repaint();
            } else if read.has_misses() {
                ctx.request_repaint_after(MapHeights::AGAIN);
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
    /// How high the land stands at a ground point, over the height the view
    /// looks at.
    pub(super) fn lift(&self, g: Vec2) -> f32 {
        let land = self.relief.as_ref().map_or(0.0, |r| {
            let (x, y) = self.global(g);
            r.height(x, y)
        });
        land - self.level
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
            ((ez - (relief.top - self.level)) / -d[2]).clamp(0.0, end)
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

#[cfg(test)]
mod tests {
    use super::super::{Angles, PITCH_MAX};
    use super::*;

    #[test]
    fn the_point_centred_on_is_drawn_in_the_middle_at_its_height() {
        let ctx = egui::Context::default();
        let mut source = Source::default();
        source.demo();
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(1900.0, 1000.0));
        // the top of a demo hill
        let origin = (1000.5 * 256.0, 1001.5 * 256.0);
        // the second is a view of far more regions than are raised
        for ppm in [0.5, 32.0 / 256.0] {
            let mut view = TiltView::new(rect, origin, ppm, Angles::default().turned(0.7, PITCH_MAX));
            let mut relief = None;
            for _ in 0..200 {
                relief = source.raise(&ctx, &mut view, rect, ppm);
            }
            assert!(view.level > 0.0, "the hill is raised at {ppm}");
            view.relief = relief;
            let at = view.to_screen(origin.0, origin.1).expect("seen");
            assert!(at.distance(rect.center()) < 0.5, "{at:?} at {ppm}");
            let back = view.pick(rect.center()).expect("land");
            assert!((back.0 - origin.0).hypot(back.1 - origin.1) < 4.0, "{back:?} at {ppm}");
        }
    }
}
