// aurora-local-patch: map-tilt-module
//! The flat world map looked at from the side: turned (yaw) and tilted
//! (pitch) about the middle of the view, its ground curved like the ball of
//! `globe.rs`. A drawing effect only: everything the map shows goes through
//! `projection::Projection`, and picking gives back flat global meters.
//! Turned by dragging with the right button or with the buttons; never saved.

use super::projection::Projection;
use super::{OCEAN, View, WorldMapUi};
use crate::theme::Palette;
use crate::ui::map_tiles::{MAP_LEVELS, MapTiles};
use crate::ui::widgets::{self, ActionKind};
use egui::{Color32, Pos2, Rect, Vec2, pos2, vec2};

/// The radius of the globe's ball (`globe.rs`: a quarter turn is 1024
/// regions), meters.
const RADIUS: f64 = 256.0 * 1024.0 / std::f64::consts::FRAC_PI_2;
/// The steepest tilt: past it the far ground of a near view is a smear.
const PITCH_MAX: f32 = 60.0 * std::f32::consts::PI / 180.0;
/// The tilt at which the ground's curve is complete. It comes in with the
/// tilt, so that leaving the view from above does not jump.
const CURVE_IN: f32 = 20.0 * std::f32::consts::PI / 180.0;
/// One press of a button.
const STEP: f32 = 15.0 * std::f32::consts::PI / 180.0;
/// Radians a point of a right-button drag.
const DRAG: f32 = 0.005;
/// The eye's distance from the middle of the view, in view heights.
const EYE: f32 = 1.5;
/// Tiles are cut in squares of about this many points, at most `CUTS` a side.
const CUT: f32 = 64.0;
const CUTS: usize = 16;

/// The turn (counter-clockwise as seen) and the tilt (from straight above).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Angles {
    yaw: f32,
    pitch: f32,
}

impl Angles {
    fn turned(self, yaw: f32, pitch: f32) -> Angles {
        use std::f32::consts::{PI, TAU};
        let yaw = (self.yaw + yaw + PI).rem_euclid(TAU) - PI;
        let pitch = (self.pitch + pitch).clamp(0.0, PITCH_MAX);
        let still = |a: f32| if a.abs() < 0.01 { 0.0 } else { a };
        Angles {
            yaw: still(yaw),
            pitch: still(pitch),
        }
    }

    /// A movement on screen near the middle, as one over the map from above.
    fn flatten(self, d: Vec2) -> Vec2 {
        let (s, c) = self.yaw.sin_cos();
        let (x, y) = (d.x, -d.y / self.pitch.cos());
        vec2(x * c + y * s, -(y * c - x * s))
    }
}

/// The turned, tilted and curved map. Ground coordinates are points, x to the
/// right and y up before the tilt, from the middle of the view.
pub(super) struct TiltView {
    rect: Rect,
    /// Global meters under the middle.
    origin: (f64, f64),
    /// Points a meter at the middle.
    ppm: f32,
    yaw: (f32, f32),
    pitch: (f32, f32),
    /// The eye's distance, points.
    eye: f32,
    /// The ground's curvature, 1 / points.
    bend: f32,
}

impl TiltView {
    pub(super) fn new(rect: Rect, origin: (f64, f64), ppm: f32, angles: Angles) -> TiltView {
        let t = (angles.pitch / CURVE_IN).clamp(0.0, 1.0);
        TiltView {
            rect,
            origin,
            ppm,
            yaw: angles.yaw.sin_cos(),
            pitch: angles.pitch.sin_cos(),
            eye: rect.height().max(1.0) * EYE,
            bend: t * t * (3.0 - 2.0 * t) / (RADIUS as f32 * ppm),
        }
    }

    /// Ground coordinates of a global position, turned.
    fn ground(&self, x: f64, y: f64) -> Vec2 {
        let (s, c) = self.yaw;
        let gx = (x - self.origin.0) as f32 * self.ppm;
        let gy = (y - self.origin.1) as f32 * self.ppm;
        vec2(gx * c - gy * s, gx * s + gy * c)
    }

    /// How far the ground faces the eye, towards the unit direction `dir`.
    fn horizon(&self, dir: Vec2) -> f32 {
        if self.bend <= 0.0 {
            return f32::INFINITY;
        }
        let (sp, cp) = self.pitch;
        let k = self.eye * sp * dir.y;
        -k + (k * k + 2.0 * self.eye * cp / self.bend).sqrt()
    }

    /// The screen point of a ground point; past the horizon, that of the
    /// horizon on its way (`false`). None behind the eye.
    fn project(&self, mut g: Vec2) -> Option<(Pos2, bool)> {
        let r = g.length();
        let mut seen = true;
        if r > 0.0 {
            let limit = self.horizon(g / r);
            if r > limit {
                g *= limit / r;
                seen = false;
            }
        }
        let z = -0.5 * self.bend * g.length_sq();
        Some((self.place(g, z)?, seen))
    }

    /// The screen point of a ground point at the height `z`, points; none
    /// behind the eye.
    fn place(&self, g: Vec2, z: f32) -> Option<Pos2> {
        let (sp, cp) = self.pitch;
        let depth = g.y * sp - z * cp + self.eye;
        if depth < self.eye * 0.1 {
            return None;
        }
        let k = self.eye / depth;
        let mid = self.rect.center();
        Some(pos2(mid.x + g.x * k, mid.y - (g.y * cp + z * sp) * k))
    }

    pub(super) fn to_screen(&self, x: f64, y: f64) -> Option<Pos2> {
        let (p, seen) = self.project(self.ground(x, y))?;
        seen.then_some(p)
    }

    /// The global position of a ground point.
    fn global(&self, g: Vec2) -> (f64, f64) {
        let (s, c) = self.yaw;
        let (gx, gy) = (g.x * c + g.y * s, g.y * c - g.x * s);
        (self.origin.0 + f64::from(gx / self.ppm), self.origin.1 + f64::from(gy / self.ppm))
    }

    /// Where the eye is (ground coordinates, then height).
    fn eye_at(&self) -> [f32; 3] {
        [0.0, -self.eye * self.pitch.0, self.eye * self.pitch.1]
    }

    /// The direction from the eye through a screen point.
    fn ray(&self, p: Pos2) -> [f32; 3] {
        let mid = self.rect.center();
        let (u, v) = ((p.x - mid.x) / self.eye, (mid.y - p.y) / self.eye);
        let (sp, cp) = self.pitch;
        [u, sp + v * cp, -cp + v * sp]
    }

    /// How far along a ray the curved ground is; None past it.
    fn ground_hit(&self, [dx, dy, dz]: [f32; 3]) -> Option<f32> {
        let [_, ey, ez] = self.eye_at();
        let a = 0.5 * self.bend * (dx * dx + dy * dy);
        let b = dz + self.bend * ey * dy;
        let c = ez + 0.5 * self.bend * ey * ey;
        let disc = b * b - 4.0 * a * c;
        (b < 0.0 && disc >= 0.0).then(|| 2.0 * c / (-b + disc.sqrt()))
    }

    pub(super) fn to_global(&self, p: Pos2) -> Option<(f64, f64)> {
        let d = self.ray(p);
        let t = self.ground_hit(d)?;
        Some(self.global(vec2(t * d[0], self.eye_at()[1] + t * d[1])))
    }

    /// The box the size of a global box's middle lines, around its middle: a
    /// place for a region's name and count.
    pub(super) fn box_rect(&self, x0: f64, y0: f64, x1: f64, y1: f64) -> Option<Rect> {
        let (xm, ym) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5);
        let at = |x, y| self.project(self.ground(x, y));
        let (mid, seen) = at(xm, ym)?;
        let w = at(x0, ym)?.0.distance(at(x1, ym)?.0);
        let h = at(xm, y0)?.0.distance(at(xm, y1)?.0);
        seen.then(|| Rect::from_center_size(mid, vec2(w, h)))
    }

    pub(super) fn fill_box(&self, painter: &egui::Painter, (x0, y0): (f64, f64), (x1, y1): (f64, f64), fill: Color32) {
        let corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
        let points: Vec<Pos2> = corners
            .into_iter()
            .filter_map(|(x, y)| Some(self.project(self.ground(x, y))?.0))
            .collect();
        painter.add(egui::Shape::convex_polygon(points, fill, egui::Stroke::NONE));
    }

    /// The global box of the ground in `rect`.
    pub(super) fn bounds(&self, rect: Rect) -> Option<((f64, f64), (f64, f64))> {
        let mut lo = (f64::MAX, f64::MAX);
        let mut hi = (f64::MIN, f64::MIN);
        let mut add = |(x, y): (f64, f64)| {
            lo = (lo.0.min(x), lo.1.min(y));
            hi = (hi.0.max(x), hi.1.max(y));
        };
        for i in 0..=8u8 {
            for j in 0..=8u8 {
                let f = vec2(f32::from(i), f32::from(j)) / 8.0;
                if let Some(g) = self.to_global(rect.min + rect.size() * f) {
                    add(g);
                }
            }
        }
        // the horizon where it crosses the view, sharper than the rays
        for i in 0..64u8 {
            let dir = Vec2::angled(f32::from(i) / 64.0 * std::f32::consts::TAU);
            let far = self.horizon(dir);
            if far.is_finite() && self.project(dir * far * 0.999).is_some_and(|(p, _)| rect.contains(p)) {
                add(self.global(dir * far));
            }
        }
        (lo.0 <= hi.0).then_some((lo, hi))
    }

    /// Whether a tile may show: one outside the view is neither drawn nor
    /// downloaded.
    pub(super) fn tile_shows(&self, x: f64, y: f64, size: f64) -> bool {
        let mut r = Rect::NOTHING;
        let mut seen = false;
        for i in 0..=4u8 {
            for j in 0..=4u8 {
                let at = self.ground(x + size * f64::from(i) / 4.0, y + size * f64::from(j) / 4.0);
                if let Some((p, s)) = self.project(at) {
                    r.extend_with(p);
                    seen |= s;
                }
            }
        }
        seen && r.intersects(self.rect)
    }

    pub(super) fn paint_tile(&self, painter: &egui::Painter, tex: egui::TextureId, x: f64, y: f64, size: f64) {
        let n = ((size as f32 * self.ppm / CUT).ceil() as usize).clamp(1, CUTS);
        let mut mesh = egui::Mesh::with_texture(tex);
        let mut points = Vec::with_capacity((n + 1) * (n + 1));
        for j in 0..=n {
            for i in 0..=n {
                let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
                let at = self.project(self.ground(x + size * f64::from(u), y + size * f64::from(v)));
                let (pos, seen) = at.unwrap_or((Pos2::ZERO, false));
                points.push((at.is_some(), seen));
                mesh.vertices.push(egui::epaint::Vertex {
                    pos,
                    uv: pos2(u, 1.0 - v),
                    color: Color32::WHITE, // theme-guard: content — the tile as it is
                });
            }
        }
        let row = n + 1;
        for j in 0..n {
            for i in 0..n {
                let a = j * row + i;
                for t in [[a, a + 1, a + row], [a + 1, a + row + 1, a + row]] {
                    if t.iter().all(|&k| points[k].0) && t.iter().any(|&k| points[k].1) {
                        mesh.indices.extend(t.map(|k| k as u32));
                    }
                }
            }
        }
        // egui-wgpu panics on a mesh whose vertices come with no index
        // ("buffer slice can not be empty", globe.rs's `tile_mesh`): a tile
        // with no triangle in sight is left wholly empty, egui drops it
        if mesh.indices.is_empty() {
            mesh.vertices.clear();
        }
        painter.add(egui::Shape::mesh(mesh));
    }

    /// The sky, and the sea up to the horizon.
    fn paint_ground(&self, painter: &egui::Painter, sea: Color32, sky: Color32) {
        const SPOKES: usize = 96;
        const RINGS: usize = 12;
        painter.rect_filled(self.rect, 0.0, sky);
        let mut mesh = egui::Mesh::default();
        for spoke in 0..SPOKES {
            let dir = Vec2::angled(spoke as f32 / SPOKES as f32 * std::f32::consts::TAU);
            let mut far = self.horizon(dir).min(self.eye * 20.0);
            if dir.y < 0.0 && self.pitch.0 > 0.0 {
                // towards the eye: stop short of passing under it
                far = far.min(self.eye * 0.8 / (self.pitch.0 * -dir.y));
            }
            for ring in 0..=RINGS {
                let f = ring as f32 / RINGS as f32;
                let at = self.project(dir * far * f * f);
                mesh.colored_vertex(at.map_or(self.rect.center_bottom(), |p| p.0), sea);
            }
        }
        let row = (RINGS + 1) as u32;
        for spoke in 0..SPOKES as u32 {
            let next = (spoke + 1) % SPOKES as u32;
            for ring in 0..RINGS as u32 {
                let (a, b) = (spoke * row + ring, next * row + ring);
                mesh.add_triangle(a, a + 1, b);
                mesh.add_triangle(b, a + 1, b + 1);
            }
        }
        painter.add(egui::Shape::mesh(mesh));
    }
}

impl WorldMapUi {
    /// Whether the flat map is seen turned or tilted.
    pub(super) fn tilted(&self) -> bool {
        self.globe.is_none() && self.tilt != Angles::default()
    }

    /// The turn the map is drawn with, for the compass and our direction.
    pub(super) fn heading(&self) -> f32 {
        if self.globe.is_some() { 0.0 } else { self.tilt.yaw }
    }

    /// A movement on screen as one over the map from above.
    pub(super) fn flatten(&self, d: Vec2) -> Vec2 {
        if self.tilted() { self.tilt.flatten(d) } else { d }
    }

    /// A right-button drag: sideways turns, up tilts.
    pub(super) fn turn_by_drag(&mut self, d: Vec2) {
        self.tilt = self.tilt.turned(d.x * DRAG, -d.y * DRAG);
    }

    /// The flat map's projection, with its ground painted.
    pub(super) fn flat_or_tilted(&self, painter: &egui::Painter, p: &Palette, rect: Rect, origin: (f64, f64), ppm: f32) -> Projection {
        let flat = View::new(rect.center() + self.pan, origin, ppm, 0.0);
        if !self.tilted() {
            painter.rect_filled(rect, 0.0, OCEAN);
            return Projection::Flat(flat);
        }
        let view = TiltView::new(rect, flat.to_global(rect.center()), ppm, self.tilt);
        view.paint_ground(painter, OCEAN, p.raised);
        Projection::Tilt(view)
    }

    /// The cube turns the side view on and off; while on, the turns and tilts
    /// follow it. On the globe it leaves it first: the Globe switch goes off
    /// (the same saved choice as in Layers, `map` does it) and the map tilts;
    /// off again, the flat map stays.
    pub(super) fn tilt_buttons(&mut self, ui: &mut egui::Ui, p: &Palette, size: Vec2) {
        let on = self.tilted();
        let kind = if on { ActionKind::Primary } else { ActionKind::Flat };
        if widgets::action_button(ui, p, "cube", "", kind, size)
            .on_hover_text(aurora_i18n::tr!("ui-worldmap-tilt-hint"))
            .clicked()
        {
            self.tilt_leaves_globe = self.globe.is_some();
            self.tilt = if on {
                Angles::default()
            } else {
                Angles::default().turned(0.0, 3.0 * STEP)
            };
        }
        if !on {
            return;
        }
        for (icon, yaw, pitch, tip) in [
            ("rotate", STEP, 0.0, aurora_i18n::tr!("ui-worldmap-turn-left")),
            ("rotate-clockwise", -STEP, 0.0, aurora_i18n::tr!("ui-worldmap-turn-right")),
            ("chevron-up", 0.0, STEP, aurora_i18n::tr!("ui-worldmap-tilt-more")),
            ("chevron-down", 0.0, -STEP, aurora_i18n::tr!("ui-worldmap-tilt-less")),
        ] {
            if widgets::action_button(ui, p, icon, "", ActionKind::Flat, size)
                .on_hover_text(tip)
                .clicked()
            {
                self.tilt = self.tilt.turned(yaw, pitch);
            }
        }
    }

    /// AURORA_DEMO_MAP=tilt: the map turned and tilted, with made-up tiles
    /// (the offline demo has no map server).
    pub fn demo_tilt(&mut self, ctx: &egui::Context, tiles: &mut MapTiles) {
        self.tilt = Angles::default().turned(2.0 * STEP, PITCH_MAX);
        self.demo_flat = true;
        for ((x, y), image) in super::globe::demo_tiles() {
            let tex = ctx.load_texture(format!("demo-tilt-{x}-{y}"), image, egui::TextureOptions::LINEAR);
            tiles.insert_ready(MAP_LEVELS, x, y, tex);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_point_of_the_tilted_map_reads_back_as_its_place() {
        let rect = Rect::from_min_size(Pos2::ZERO, vec2(800.0, 600.0));
        let origin = (256_000.0, 256_000.0);
        let flat = TiltView::new(rect, origin, 0.5, Angles::default());
        let from_above = View::new(rect.center(), origin, 0.5, 0.0);
        let near = (origin.0 + 300.0, origin.1 + 200.0);
        let seen = flat.to_screen(near.0, near.1).unwrap();
        assert!(seen.distance(from_above.to_screen(near.0, near.1)) < 0.01);

        for ppm in [0.006, 0.5] {
            let v = TiltView::new(rect, origin, ppm, Angles::default().turned(0.7, PITCH_MAX));
            for at in [pos2(400.0, 300.0), pos2(120.0, 360.0), pos2(700.0, 540.0)] {
                let g = v.to_global(at).unwrap();
                assert!(v.to_screen(g.0, g.1).unwrap().distance(at) < 0.5, "{at:?} at {ppm}");
            }
        }
        // the top of a wide view is past the curve: sky
        let v = TiltView::new(rect, origin, 0.006, Angles::default().turned(0.0, PITCH_MAX));
        assert_eq!(v.to_global(pos2(400.0, 1.0)), None);
    }
}
