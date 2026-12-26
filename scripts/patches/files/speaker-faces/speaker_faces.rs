// aurora-local-patch: speaker-faces-app
//! Speaker faces: a small live picture of whoever speaks nearby, head and
//! shoulders from the front, in a column at the right of the world view.
//!
//! Each tile is Inspect's 3D stage (`object_stage`) pointed at that avatar:
//! its own model, the avatar's live pose, the studio's light. A tile is drawn
//! again in turn, at most two a frame, and not at all while nothing moved.
//! Only residents the world draws in full are shown, and never one blocked,
//! hidden from us by RLVa or gone.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{Mat4, Vec3};
use uuid::Uuid;

use super::App;
use super::inspect::{stage_group, worn_roots};
use super::speaker_faces_board::{Board, Heard};
use crate::object_stage::{Frame, Place, Stage, StageModel, Standing};
use crate::theme::Palette;
use crate::world::names::NameScope;

/// The side of a tile's picture, in points.
const SIDE: f32 = 152.0;
/// The room of a tile with its name, in points.
const ROOM: f32 = SIDE + 40.0;
/// Time between two pictures of one tile.
const EVERY: Duration = Duration::from_millis(55);
/// Tiles drawn again in one frame at most.
const AT_ONCE: usize = 2;
/// Seconds the camera takes to follow most of a turn.
const FOLLOW: f32 = 0.25;
/// The camera's distance, in radii of the frame: a frame as high as the view.
const DISTANCE: f32 = 2.539;

#[derive(Default)]
pub(super) struct SpeakerFaces {
    board: Board,
    tiles: HashMap<Uuid, Tile>,
    on: bool,
    /// AURORA_DEMO_SPEAKERS: since when, and the turn already said.
    demo: Option<(Instant, u64)>,
}

#[derive(Default)]
struct Tile {
    stage: Stage,
    picture: Option<Picture>,
}

/// What a tile shows until it is drawn again.
struct Picture {
    model: Arc<aurora_render::preview::Model>,
    view: aurora_render::preview::View,
    pose: aurora_render::preview::Pose,
    serial: u64,
    at: Instant,
    /// Where the camera stands, from the head.
    aim: Vec3,
    bones: Arc<[Mat4]>,
    head: Vec3,
}

/// The direction of the camera from the head: the front of the face, averaged
/// over the chest, the neck and the head, so that a nod or a turn shows as
/// one. Lying or upside down (the chest's up far from the world's), the head's
/// own front. Never far under the chin while upright.
fn aim(chest: Mat4, neck: Mat4, head: Mat4) -> Vec3 {
    let front = |m: Mat4| m.x_axis.truncate().normalize_or(Vec3::X);
    let upright = chest.z_axis.truncate().normalize_or(Vec3::Z).z > 0.5;
    let aim = if upright {
        (front(chest) + front(neck) + front(head)).normalize_or(front(head))
    } else {
        front(head)
    };
    let low = if upright { -0.35 } else { -1.2 };
    let pitch = aim.z.clamp(-1.0, 1.0).asin().clamp(low, 1.2);
    let yaw = aim.y.atan2(aim.x);
    Vec3::new(yaw.cos() * pitch.cos(), yaw.sin() * pitch.cos(), pitch.sin())
}

impl SpeakerFaces {
    fn close(&mut self, scene: &crate::scene::Scene) {
        self.board.clear();
        for (_, mut tile) in self.tiles.drain() {
            tile.stage.clear(scene);
        }
    }
}

impl App {
    /// Whether a resident may have a tile now.
    fn speaker_face_allowed(&self, id: &Uuid) -> bool {
        let w = &self.world;
        !id.is_nil()
            && *id != w.agent_id
            && !w.rlva.second_camera_blocked()
            && !w.rlva.has("shownearby")
            && w.rlva_shows_name(NameScope::World, *id)
            && !w.mutes.is_muted_id(id)
            && !w.nearby_typing_hidden(id)
            && w.objects
                .index_of_uuid(id)
                .is_some_and(|i| w.objects.get(i).is_some_and(|o| o.is_avatar()) && self.scene.speaker_faces_drawn(i))
    }

    /// One frame of the speaker faces: what is heard, then the column, in
    /// the room the last frame's bars left (not with the interface hidden).
    pub(super) fn speaker_faces_frame(&mut self, ctx: &egui::Context, p: &Palette, voice: &HashMap<Uuid, (f32, bool)>) {
        self.speaker_faces_hear(voice);
        if !(self.interface.ui_off || self.director_playing() || self.photo_full_frame()) {
            self.speaker_faces_show(ctx, p, crate::ui::layout::work_area(ctx));
        }
    }

    /// Who speaks, types or has just said a line.
    fn speaker_faces_hear(&mut self, voice: &HashMap<Uuid, (f32, bool)>) {
        let limit = usize::from(self.settings.speaker_faces.min(6));
        let lines = std::mem::take(&mut self.world.heard_lines);
        if self.speaker_faces.on != (limit > 0) {
            self.speaker_faces.on = limit > 0;
            log::info!("speaker faces: {}", if limit > 0 { "on" } else { "off" });
        }
        if limit == 0 {
            self.speaker_faces.close(&self.scene);
            return;
        }
        let now = Instant::now();
        let mut heard: Vec<(Uuid, Heard)> = Vec::new();
        if self.settings.audio.voice_enabled {
            heard.extend(voice.iter().filter(|(_, v)| v.1).map(|(id, _)| (*id, Heard::Voice)));
            // (a map's order is no order)
            heard.sort_unstable_by_key(|(id, _)| *id);
        }
        heard.extend(
            self.world
                .objects
                .avatars()
                .filter(|(_, o)| self.world.is_typing_nearby(&o.full_id))
                .map(|(_, o)| (o.full_id, Heard::Typing)),
        );
        heard.extend(lines.into_iter().map(|(id, chars)| (id, Heard::Line(chars))));
        heard.extend(self.demo_speakers(now));
        for (id, what) in heard {
            if self.speaker_face_allowed(&id) {
                self.speaker_faces.board.hear(id, what, now, limit);
            }
        }
    }

    /// AURORA_DEMO_SPEAKERS: three avatars of the demo speak in turn, one in
    /// voice while the next says a line.
    fn demo_speakers(&mut self, now: Instant) -> Vec<(Uuid, Heard)> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if !self.demo || !*ON.get_or_init(|| std::env::var_os("AURORA_DEMO_SPEAKERS").is_some()) {
            return Vec::new();
        }
        let mut ids: Vec<Uuid> = self.world.objects.avatars().map(|(_, o)| o.full_id).collect();
        ids.retain(|id| self.speaker_face_allowed(id));
        ids.sort_unstable();
        ids.truncate(3);
        if ids.is_empty() {
            return Vec::new();
        }
        let (start, said) = self.speaker_faces.demo.get_or_insert((now, u64::MAX));
        let t = now.duration_since(*start).as_secs_f32();
        let turn = (t / 4.0) as u64;
        let at = (turn % ids.len() as u64) as usize;
        let mut out = Vec::new();
        if t % 4.0 < 2.5 {
            out.push((ids[at], Heard::Voice));
        }
        if std::mem::replace(said, turn) != turn {
            out.push((ids[(at + 1) % ids.len()], Heard::Line(80)));
        }
        out
    }

    /// Keep the tiles up to date and draw their column at the right of `area`.
    fn speaker_faces_show(&mut self, ctx: &egui::Context, p: &Palette, area: egui::Rect) {
        let limit = usize::from(self.settings.speaker_faces.min(6));
        let now = Instant::now();
        let allowed: HashSet<Uuid> = self.speaker_faces.board.ids().filter(|id| self.speaker_face_allowed(id)).collect();
        self.speaker_faces.board.prune(now, limit, |id| allowed.contains(id));
        let ids: Vec<Uuid> = self.speaker_faces.board.ids().collect();
        let scene = &self.scene;
        self.speaker_faces.tiles.retain(|id, tile| {
            let kept = ids.contains(id);
            if !kept {
                tile.stage.clear(scene);
            }
            kept
        });
        if ids.is_empty() {
            return;
        }
        let mut due = Vec::new();
        for id in &ids {
            let w = &self.world;
            let Some(avatar) = w.objects.index_of_uuid(id) else {
                continue;
            };
            let tile = self.speaker_faces.tiles.entry(*id).or_default();
            let mut roots = vec![*id];
            roots.extend(worn_roots(w, id));
            let group = |root: &Uuid| stage_group(w, root);
            tile.stage.update(w, &self.scene, &roots, group, Place::Worn(avatar), ctx, now);
            // (posed every frame, wherever the camera looks)
            self.scene.watched.insert(*id);
            let Ok(model) = tile.stage.model() else {
                continue;
            };
            self.scene.watched.extend(model.own().map(|(root, _)| *root));
            let at = tile.picture.as_ref().map(|p| (p.serial, p.at));
            if at.is_none_or(|(serial, at)| serial != tile.stage.serial() || now.duration_since(at) >= EVERY) {
                due.push((at.map(|(_, at)| at), *id));
            }
        }
        // (those never drawn first, then the longest waiting)
        due.sort_unstable();
        let background = p.bar.to_opaque().to_normalized_gamma_f32();
        for (_, id) in due.into_iter().take(AT_ONCE) {
            self.speaker_face_draw(&id, background, now);
        }
        ctx.request_repaint_after(EVERY);
        self.speaker_faces_column(ctx, p, area);
    }

    /// A new picture of `id` as it stands now.
    fn speaker_face_draw(&mut self, id: &Uuid, background: [f32; 4], now: Instant) {
        let lib = self.world.avatar_lib.clone();
        let Some(tile) = self.speaker_faces.tiles.get_mut(id) else {
            return;
        };
        let serial = tile.stage.serial();
        let Ok(model) = tile.stage.model() else {
            return;
        };
        let model: &StageModel = model;
        let joints = crate::object_stage::shown_joints(&self.world, id, Some(model));
        let bones = joints.as_ref().map_or_else(|| model.still().clone(), |j| model.bones(j));
        // the pose's joint, or the rest's while there is none
        let joint = |name: &str| -> Option<Mat4> {
            let i = *lib.rig.names.get(name)?;
            match &joints {
                Some(j) => j.get(i).copied(),
                None => lib.rig.default_world_inv.get(i).map(|m| m.inverse()),
            }
        };
        let rest = |name: &str| -> Option<Vec3> {
            let i = *lib.rig.names.get(name)?;
            Some(lib.rig.default_world_inv.get(i)?.inverse().w_axis.truncate())
        };
        let (Some(chest), Some(neck), Some(head), Some(rest_neck), Some(rest_head)) =
            (joint("mChest"), joint("mNeck"), joint("mHead"), rest("mNeck"), rest("mHead"))
        else {
            return;
        };
        // the head's size, from the neck's length: small and tall avatars
        let at = head.w_axis.truncate();
        let size = (at.distance(neck.w_axis.truncate()) / rest_head.distance(rest_neck).max(0.01)).clamp(0.5, 3.0);
        // from the upper shoulders to above tall hair
        let radius = 0.31 * size;
        let center = at + head.z_axis.truncate().normalize_or(Vec3::Z) * (0.08 * size);
        let before = tile.picture.as_ref().filter(|p| p.serial == serial);
        let wanted = aim(chest, neck, head);
        let aim = before.map_or(wanted, |p| {
            let follow = 1.0 - (-now.duration_since(p.at).as_secs_f32().min(0.5) / FOLLOW).exp();
            let next = p.aim.lerp(wanted, follow).normalize_or(wanted);
            // (settled: the same picture, not drawn again)
            if p.aim.angle_between(wanted) < 0.01 { p.aim } else { next }
        });
        let frame = Frame {
            center,
            radius,
            low: center.z - radius,
        };
        let pose = match before {
            Some(p) if p.head.distance(center) < 1e-4 && *p.bones == *bones => p.pose.clone(),
            _ => model.pose(Standing::default(), &frame, &bones),
        };
        let view = aurora_render::preview::View {
            yaw: aim.y.atan2(aim.x),
            pitch: aim.z.clamp(-1.0, 1.0).asin(),
            distance: DISTANCE,
            background,
            studio: Some(aurora_render::preview::Studio { floor: None }),
            ..Default::default()
        };
        tile.picture = Some(Picture {
            model: model.model.clone(),
            view,
            pose,
            serial,
            at: now,
            aim,
            bones,
            head: center,
        });
    }

    fn speaker_faces_column(&mut self, ctx: &egui::Context, p: &Palette, area: egui::Rect) {
        // (only as many as the view's height holds, the newest)
        let fit = ((area.height() - 16.0) / ROOM).max(0.0) as usize;
        let mut shown: Vec<Uuid> = (self.speaker_faces.board.ids().rev())
            .filter(|id| self.speaker_faces.tiles.get(id).is_some_and(|t| t.picture.is_some()))
            .take(fit)
            .collect();
        if shown.is_empty() {
            return;
        }
        shown.reverse();
        let names: Vec<String> = shown
            .iter()
            .map(|id| {
                self.world.social.want_name(*id);
                self.world.social.display_name_in(NameScope::World, id)
            })
            .collect();
        egui::Area::new(egui::Id::unique("speaker_faces"))
            .order(egui::Order::Middle)
            .pivot(egui::Align2::RIGHT_BOTTOM)
            .fixed_pos(area.right_bottom() - egui::vec2(8.0, 8.0))
            .show(ctx, |ui| {
                for (id, name) in shown.iter().zip(&names) {
                    let Some(picture) = self.speaker_faces.tiles.get(id).and_then(|t| t.picture.as_ref()) else {
                        continue;
                    };
                    crate::ui::widgets::overlay(ui, p, egui::Margin::same(4), |ui| {
                        ui.set_width(SIDE);
                        let (rect, _) = ui.allocate_exact_size(egui::vec2(SIDE, SIDE), egui::Sense::hover());
                        aurora_render::preview::paint_stage(
                            ui,
                            egui::Id::unique(("speaker_face", id)),
                            picture.model.clone(),
                            picture.view,
                            rect,
                            Some(picture.pose.clone()),
                            None,
                        );
                        ui.add(egui::Label::new(egui::RichText::new(name).color(p.ink)).truncate());
                    });
                }
            });
    }
}
