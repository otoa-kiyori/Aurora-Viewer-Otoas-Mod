// aurora-local-patch: map-tilt-figures-module
//! People on the tilted map: small standing figures (a cone and a ball) on
//! the land, ours with a nose that shows where the avatar faces. No names.
//! The others are those of the coarse locations the connected regions send.

use super::TiltView;
use crate::theme::Palette;
use crate::ui::worldmap::projection::Projection;
use crate::world::World;
use egui::{Color32, Painter, Pos2, Stroke, Vec2, vec2};
use std::collections::HashSet;

/// The body's half width and height, the head's radius and the nose's length,
/// points.
const BASE: f32 = 6.0;
const BODY: f32 = 13.0;
const HEAD: f32 = 4.5;
const NOSE: f32 = 6.0;

impl Projection {
    /// In the tilted view, each person near as a figure. Returns the regions
    /// so shown (256 m grid), whose head counts are then left out.
    pub(in crate::ui::worldmap) fn people_figures(&self, painter: &Painter, world: &World, color: Color32) -> HashSet<(u32, u32)> {
        let mut shown = HashSet::new();
        let Projection::Tilt(t) = self else { return shown };
        // what says where residents are stays hidden with the mini-map, as
        // for the contact markers (ui/contact_markers.rs)
        if world.rlva.has("shownearby") || world.rlva.has("showminimap") {
            return shown;
        }
        let mut feet = Vec::new();
        for (handle, list) in &world.coarse {
            if world.region_offset(*handle).is_none() {
                continue;
            }
            let (ox, oy) = aurora_net::handle_to_origin(*handle);
            shown.insert((ox / 256, oy / 256));
            for (id, at) in list {
                if *id != world.agent_id && !world.is_local_copy(id) {
                    feet.extend(t.to_screen(f64::from(ox) + f64::from(at.x), f64::from(oy) + f64::from(at.y)));
                }
            }
        }
        // the nearer over the farther
        feet.sort_by(|a, b| a.y.total_cmp(&b.y));
        for foot in feet {
            t.figure(painter, foot, color, None);
        }
        shown
    }

    /// Ourselves in the tilted view: the figure, its nose along the avatar's
    /// body (`yaw`, from east), not the camera.
    pub(in crate::ui::worldmap) fn own_figure(&self, painter: &Painter, p: &Palette, at: (f64, f64), yaw: f32) {
        let Projection::Tilt(t) = self else { return };
        let Some(foot) = t.to_screen(at.0, at.1) else { return };
        // turned with the map, foreshortened by the tilt
        let (sin, cos) = yaw.sin_cos();
        let (ms, mc) = t.yaw;
        let facing = vec2(cos * mc - sin * ms, -(cos * ms + sin * mc) * t.pitch.1);
        t.figure(painter, foot, p.violet, Some(facing));
    }
}

impl TiltView {
    /// A figure standing on `foot`; `nose` is its facing on screen.
    fn figure(&self, painter: &Painter, foot: Pos2, color: Color32, nose: Option<Vec2>) {
        let rim = Stroke::new(1.0, Color32::from_black_alpha(160)); // theme-guard: content — the people dots' rim
        // the near half of the base ring, then the cone's tip
        let mut body: Vec<Pos2> = (0..=8u8)
            .map(|i| {
                let a = f32::from(i) / 8.0 * std::f32::consts::PI;
                foot + vec2(BASE * a.cos(), BASE * self.pitch.1 * a.sin())
            })
            .collect();
        body.push(foot - vec2(0.0, BODY));
        painter.add(egui::Shape::convex_polygon(body, color, rim));
        let head = foot - vec2(0.0, BODY + 1.0);
        painter.circle(head, HEAD, color, rim);
        // over the head, a fixed length: it reads at every tilt
        if let Some(facing) = nose.filter(|f| f.length() >= 1e-4) {
            let way = facing.normalized();
            let (root, side) = (head + way * (HEAD * 0.6), way.rot90() * 3.0);
            let points = vec![root + side, head + way * (HEAD + NOSE), root - side];
            painter.add(egui::Shape::convex_polygon(points, color, rim));
        }
    }
}
