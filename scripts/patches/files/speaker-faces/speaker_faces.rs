// aurora-local-patch: speaker-faces-app
//! Speaker faces: a small live picture of whoever speaks nearby, the face
//! from the front as on an identity photo, in a row in the world view, oldest
//! on the left, or above the speaker's name tag. A slider under the pointer
//! sets each resident's framing, remembered.
//!
//! Above name tags, no tile covers another or leaves the view: the nearest
//! avatar has its natural place, the others move sideways or up, with a line
//! to their tag when far from it. The camera stands at a portrait's distance
//! and the lens frames the face.
//!
//! Each tile is Inspect's 3D stage (`object_stage`) pointed at that avatar:
//! its own model, the avatar's live pose, the studio's light. A tile is drawn
//! again in turn, at most two a frame, and not at all while nothing moved.
//! Dragging any tile of the row moves the whole row; the place is saved.
//! A speaker's mouth moves slightly in their tile, not in the world.
//! Only residents the world draws in full are shown, and never one blocked,
//! hidden from us by RLVa or gone.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};

use glam::{DVec3, Mat4, Quat, Vec3};
use uuid::Uuid;

use super::App;
use super::inspect::{stage_group, worn_roots};
use super::speaker_faces_board::{Board, Heard, reading};
use crate::object_stage::{Frame, Place, Stage, StageModel, Standing};
use crate::scene::anim::Rig;
use crate::theme::Palette;
use crate::voice::{MAX_AUDIO_DIST, listening_positions};
use crate::world::names::NameScope;
use crate::world::radar::native_position;
use crate::world::speaker_faces_mouth::{Held, Mouth};

/// What a tile takes around its picture, across: its margins and border.
const TILE_AROUND: f32 = 10.0;
/// Between a name tag and the tile above it: the room of its floating badges.
const ABOVE_GAP: f32 = 18.0;
/// Time between two pictures of one tile.
const EVERY: Duration = Duration::from_millis(55);
/// Tiles drawn again in one frame at most.
const AT_ONCE: usize = 2;
/// Seconds the camera takes to follow most of a turn.
const FOLLOW: f32 = 0.25;
/// The camera's distance from the picture's centre, in metres on a head of
/// standard size: a portrait's, so that the nose is not the larger for it. A
/// narrow lens frames the face from there, never a camera walked closer.
const PORTRAIT_DISTANCE: f32 = 1.6;
/// How far in front of the picture's centre is still drawn, likewise.
const NEAR_FRONT: f32 = 0.6;
/// Between two tiles above name tags, in points.
const TILE_GAP: f32 = 4.0;
/// Points by which another place must be better for a moved tile to leave
/// its own.
const HOLD: f32 = 32.0;
/// Seconds a tile takes to make most of a move (all of it in about thrice).
const SLIDE: f32 = 0.05;
/// A tile farther from its tag than `ABOVE_GAP` and this has a line to it.
const LINE_AFTER: f32 = 12.0;
const LINE_WIDTH: f32 = 1.5;
/// The tiles' least distance to the view's edges, in points.
const EDGE: f32 = 8.0;
/// A press that moves less than this is not a drag.
const DRAG_AT_LEAST: f32 = 4.0;
/// Half the height of the picture at zoom 1, in metres on a head of standard
/// size: the face, from the chin to the top of the skull.
const FRAME_RADIUS: f32 = 0.125;
/// The picture's centre above the head joint, likewise. The standard head
/// stands from 0.048 m under the joint to 0.19 m over it.
const FRAME_RISE: f32 = 0.065;
/// A measured face: the picture's half height for half the face's.
const FACE_MARGIN: f32 = 1.25;
/// A measured face is believed from this to that many times the half height
/// the neck's length gives.
const FACE_SANE: std::ops::RangeInclusive<f32> = 0.25..=6.0;
/// A resident's zoom, least and most.
const ZOOM_MIN: f32 = 0.3;
const ZOOM_MAX: f32 = 3.0;
/// Residents whose zoom is remembered at most.
const ZOOMS: usize = 256;

#[derive(Default)]
pub(super) struct SpeakerFaces {
    board: Board,
    tiles: HashMap<Uuid, Tile>,
    on: bool,
    /// AURORA_DEMO_SPEAKERS: since when, and the turn already said.
    demo: Option<(Instant, u64)>,
    drag: Option<Drag>,
    mouths: HashMap<Uuid, Mouth>,
    /// Who is heard in voice this frame, and how loud (0 to 1).
    voices: HashMap<Uuid, f32>,
    /// Whose framing slider the pointer holds, and since when.
    framing: Option<(Uuid, Instant)>,
    zoom_unsaved: bool,
    /// The tiles above name tags, and where the row stood last frame.
    above: HashMap<Uuid, Slide>,
    row: Option<egui::Rect>,
}

/// A tile above a name tag, from one frame to the next.
#[derive(Clone, Copy)]
struct Slide {
    /// From its natural place: where it goes, and where it is shown.
    to: egui::Vec2,
    shown: egui::Vec2,
    /// As last drawn.
    size: egui::Vec2,
}

/// `rect` moved by the least that puts it inside `inner` (its left and top
/// first, should `inner` be too small).
fn inside(rect: egui::Rect, inner: egui::Rect) -> egui::Rect {
    let x = rect.min.x.min(inner.max.x - rect.width()).max(inner.min.x);
    let y = rect.min.y.min(inner.max.y - rect.height()).max(inner.min.y);
    egui::Rect::from_min_size(egui::pos2(x, y), rect.size())
}

/// Where the tiles above name tags go: none over another or over `taken`,
/// all inside `inner`. `tiles` are each one's natural place and how far from
/// it the tile went last frame, the nearest avatar first: it has the first
/// choice.
fn place_above(tiles: &[(egui::Rect, Option<egui::Vec2>)], taken: Option<egui::Rect>, inner: egui::Rect) -> Vec<egui::Rect> {
    let mut busy: Vec<egui::Rect> = taken.into_iter().collect();
    tiles
        .iter()
        .map(|&(natural, before)| {
            let at = free_place(natural, before, &busy, inner);
            busy.push(at);
            at
        })
        .collect()
}

/// The free place nearest the natural one, sideways or up (down only when
/// there is no other); the natural one when none is free at all.
fn free_place(natural: egui::Rect, before: Option<egui::Vec2>, busy: &[egui::Rect], inner: egui::Rect) -> egui::Rect {
    let home = inside(natural, inner);
    let free = |r: egui::Rect, gap: f32| {
        inner.expand(0.5).contains_rect(r)
            && busy.iter().all(|b| {
                let gap = gap - 0.1;
                r.max.x + gap <= b.min.x || b.max.x + gap <= r.min.x || r.max.y + gap <= b.min.y || b.max.y + gap <= r.min.y
            })
    };
    // (how far from home it was, if it was moved)
    let was = before.map(|v| natural.min + v - home.min).filter(|v| v.length() > 1.0);
    // a moved tile comes back once there is room to spare, not at the first
    if free(home, if was.is_some() { TILE_GAP + 6.0 } else { TILE_GAP }) {
        return home;
    }
    let side = |v: egui::Vec2| (v.x > 1.0, v.x < -1.0, v.y < -1.0);
    let cost = |r: egui::Rect| {
        let v = r.min - home.min;
        let turned = was.is_some_and(|w| side(w) != side(v));
        (v.y > 0.5, v.x.abs() + v.y.abs() + if turned { HOLD } else { 0.0 })
    };
    let (w, h) = (home.width(), home.height());
    let mut xs = vec![home.min.x, inner.min.x, inner.max.x - w];
    let mut ys = vec![home.min.y, inner.min.y, inner.max.y - h];
    for b in busy {
        xs.extend([b.min.x - TILE_GAP - w, b.max.x + TILE_GAP]);
        ys.extend([b.min.y - TILE_GAP - h, b.max.y + TILE_GAP]);
    }
    let best = xs
        .iter()
        .flat_map(|&x| ys.iter().map(move |&y| egui::Rect::from_min_size(egui::pos2(x, y), home.size())))
        .filter(|r| (was.is_none() || r.min.distance(home.min) > 0.5) && free(*r, TILE_GAP))
        .map(|r| (cost(r), r))
        .min_by(|a, b| a.0.0.cmp(&b.0.0).then(a.0.1.total_cmp(&b.0.1)));
    let Some(((down, far), best)) = best else {
        return home;
    };
    // its place of last frame, while it serves about as well
    was.map(|w| home.translate(w))
        .filter(|old| free(*old, TILE_GAP))
        .filter(|old| {
            let (old_down, old_far) = cost(*old);
            old_down <= down && old_far <= far + HOLD
        })
        .unwrap_or(best)
}

/// The points of `a` and of `b` nearest each other.
fn closest(a: egui::Rect, b: egui::Rect) -> (egui::Pos2, egui::Pos2) {
    let axis = |a: egui::Rangef, b: egui::Rangef| {
        if a.max < b.min {
            (a.max, b.min)
        } else if b.max < a.min {
            (a.min, b.max)
        } else {
            let middle = (a.min.max(b.min) + a.max.min(b.max)) * 0.5;
            (middle, middle)
        }
    };
    let (ax, bx) = axis(a.x_range(), b.x_range());
    let (ay, by) = axis(a.y_range(), b.y_range());
    (egui::pos2(ax, ay), egui::pos2(bx, by))
}

/// One tile's framing slider: the zoom it shows and sets.
struct Framing {
    zoom: f32,
    /// In: keep it shown. Out: the pointer holds it.
    held: bool,
    changed: bool,
}

/// The zoom remembered for `id`, 1 by default.
fn zoom_of(zooms: &[(Uuid, f32)], id: &Uuid) -> f32 {
    zooms.iter().find(|z| z.0 == *id).map_or(1.0, |z| z.1)
}

/// Remember `zoom` for `id`, the latest last; 1 is forgotten, and so is the
/// oldest past `ZOOMS`.
fn set_zoom(zooms: &mut Vec<(Uuid, f32)>, id: Uuid, zoom: f32) {
    zooms.retain(|z| z.0 != id);
    // (near enough to the default to mean it)
    if (zoom - 1.0).abs() > 0.03 {
        zooms.push((id, zoom.clamp(ZOOM_MIN, ZOOM_MAX)));
    }
    let over = zooms.len().saturating_sub(ZOOMS);
    zooms.drain(..over);
}

/// Put the `held` joints of a mouth on top of the pose in `joints`, each
/// with all that hangs from it. A joint the skeleton lacks is left out.
fn move_mouth(joints: &mut [Mat4], rig: &Rig, held: &[Held]) {
    if held.is_empty() {
        return;
    }
    let held: Vec<(usize, &Held)> = held.iter().filter_map(|h| rig.names.get(h.joint).map(|&i| (i, h))).collect();
    // what each joint has been moved by, its parent's first
    let mut moved = vec![Mat4::IDENTITY; rig.parent.len()];
    for &i in &rig.order {
        let parent = rig.parent[i];
        let mut by = parent.map_or(Mat4::IDENTITY, |p| moved[p]);
        let Some(&posed) = joints.get(i) else {
            continue;
        };
        if let Some((_, h)) = held.iter().find(|(at, _)| *at == i) {
            let axes = |m: Mat4| {
                Quat::from_mat3(&glam::Mat3::from_cols(
                    m.x_axis.truncate().normalize_or(Vec3::X),
                    m.y_axis.truncate().normalize_or(Vec3::Y),
                    m.z_axis.truncate().normalize_or(Vec3::Z),
                ))
            };
            let own = by * posed;
            let pivot = own.w_axis.truncate();
            // the joint's own turn, seen from the world
            let turn = axes(own) * h.turn * axes(own).inverse();
            by = Mat4::from_translation(pivot) * Mat4::from_quat(turn) * Mat4::from_translation(-pivot) * by;
        }
        moved[i] = by;
    }
    for (joint, by) in joints.iter_mut().zip(moved) {
        *joint = by * *joint;
    }
}

/// The row held by the pointer.
struct Drag {
    since: Instant,
    /// Where the pointer was pressed, and the row then.
    press: egui::Pos2,
    from: egui::Rect,
    /// Where it goes (`spot_of`), none until the pointer has really moved.
    to: Option<[f32; 2]>,
}

/// The place of a row standing at `row` in `area`: its left edge, and its
/// top or bottom by the half it is in, as fractions of the area.
fn spot_of(row: egui::Rect, area: egui::Rect) -> [f32; 2] {
    let y = if row.center().y < area.center().y {
        row.top()
    } else {
        row.bottom()
    };
    let at = (egui::pos2(row.left(), y) - area.min) / area.size();
    [at.x.clamp(0.0, 1.0), at.y.clamp(0.0, 1.0)]
}

#[derive(Default)]
struct Tile {
    stage: Stage,
    picture: Option<Picture>,
    /// The face's box in the head joint's space (`StageModel::face_box`),
    /// and the model it was measured on.
    face: Option<(u64, Option<(Vec3, f32)>)>,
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
    radius: f32,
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
        self.drag = None;
        self.above.clear();
        self.row = None;
        self.framing = None;
        self.mouths.clear();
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
            // left in a region a teleport took us away from
            && !self.radar.get(id).is_some_and(|e| e.left_behind)
            && !w.mutes.is_muted_id(id)
            && !w.nearby_typing_hidden(id)
            && w.objects
                .index_of_uuid(id)
                .is_some_and(|i| w.objects.get(i).is_some_and(|o| o.is_avatar()) && self.scene.speaker_faces_drawn(i))
    }

    /// Whether her voice carries to us: tiles follow what she can hear. From
    /// where the viewer says she listens, both heads 1 m up, as voice sends
    /// them. A call is heard at any distance.
    fn speaker_face_in_reach(&self, id: &Uuid) -> bool {
        if self.world.calls.active.is_some() {
            return true;
        }
        let w = &self.world;
        let Some(speaker) = w
            .objects
            .index_of_uuid(id)
            .and_then(|i| w.objects.get(i))
            .and_then(|o| native_position(w, o))
        else {
            return false;
        };
        let here = |at: Vec3| (at.as_dvec3(), Quat::IDENTITY);
        let (_, ear) = listening_positions(here(w.agent.position), here(self.camera.position), self.settings.audio.voice_ear);
        ear.0.distance(speaker.as_dvec3() + DVec3::Z) <= MAX_AUDIO_DIST
    }

    /// What the speaker faces hear this frame, and the pointer on their row.
    /// The tiles are drawn later (`speaker_faces_show`).
    pub(super) fn speaker_faces_frame(&mut self, ctx: &egui::Context, voice: &HashMap<Uuid, (f32, bool)>) {
        self.speaker_faces_drag(ctx, crate::ui::layout::work_area(ctx));
        self.speaker_faces_hear(voice);
    }

    /// Follow the pointer that holds the row, and save the place when it
    /// lets go.
    fn speaker_faces_drag(&mut self, ctx: &egui::Context, area: egui::Rect) {
        // a framing slider let go: saved then, not while it moves
        if !ctx.input(|i| i.pointer.primary_down()) {
            self.speaker_faces.framing = None;
            // the demo leaves the shared demo profile alone
            if std::mem::take(&mut self.speaker_faces.zoom_unsaved) && !self.demo {
                self.settings.save();
            }
        }
        let Some(drag) = self.speaker_faces.drag.as_mut() else {
            return;
        };
        let (down, at) = ctx.input(|i| (i.pointer.primary_down(), i.pointer.latest_pos()));
        if let Some(at) = at {
            let by = at - drag.press;
            if drag.to.is_some() || by.length() >= DRAG_AT_LEAST {
                // (the whole row stays in the view)
                let inner = area.shrink(EDGE);
                let by = egui::vec2(
                    by.x.min(inner.right() - drag.from.right()).max(inner.left() - drag.from.left()),
                    by.y.min(inner.bottom() - drag.from.bottom()).max(inner.top() - drag.from.top()),
                );
                drag.to = Some(spot_of(drag.from.translate(by), area));
            }
        }
        if !down {
            let to = drag.to;
            self.speaker_faces.drag = None;
            if to.is_some() {
                self.settings.speaker_faces_at = to;
                // the demo leaves the shared demo profile alone
                if !self.demo {
                    self.settings.save();
                }
            }
        }
    }

    /// Since when the pointer holds the row or a slider.
    fn speaker_faces_held(&self) -> Option<Instant> {
        let faces = &self.speaker_faces;
        faces.drag.as_ref().map(|d| d.since).or(faces.framing.map(|f| f.1))
    }

    /// What a tile's slider did this frame.
    fn speaker_face_framed(&mut self, id: Uuid, framing: &Framing) {
        if framing.held && self.speaker_faces.framing.is_none() {
            self.speaker_faces.framing = Some((id, Instant::now()));
        }
        if framing.changed {
            set_zoom(&mut self.settings.speaker_faces_zoom, id, framing.zoom);
            self.speaker_faces.zoom_unsaved = true;
        }
    }

    /// The framing slider of `id`'s tile as this frame starts.
    fn speaker_face_framing(&self, id: &Uuid) -> Framing {
        Framing {
            zoom: zoom_of(&self.settings.speaker_faces_zoom, id),
            held: self.speaker_faces.framing.is_some_and(|f| f.0 == *id),
            changed: false,
        }
    }

    /// Who speaks, types or has just said a line.
    fn speaker_faces_hear(&mut self, voice: &HashMap<Uuid, (f32, bool)>) {
        let limit = usize::from(self.settings.speaker_faces.min(6));
        if self.speaker_faces.on != (limit > 0) {
            self.speaker_faces.on = limit > 0;
            log::info!("speaker faces: {}", if limit > 0 { "on" } else { "off" });
        }
        if limit == 0 {
            self.speaker_faces.close(&self.scene);
            self.world.heard_lines.clear();
            return;
        }
        self.speaker_faces.voices.clear();
        // who is speaking near enough for us to hear
        let mut spoken: Vec<(Uuid, f32)> = Vec::new();
        if self.settings.audio.voice_enabled {
            spoken.extend(
                voice
                    .iter()
                    .filter(|(id, v)| v.1 && self.speaker_face_in_reach(id))
                    .map(|(id, v)| (*id, crate::ui::nameplate::voice_level(v.0))),
            );
        }
        // (a map's order is no order)
        spoken.sort_unstable_by_key(|(id, _)| *id);
        self.speaker_faces.voices.extend(spoken.iter().copied());
        // (the tiles hold still under a drag or a slider: none comes or gives
        // way, and the lines wait)
        if self.speaker_faces_held().is_some() {
            return;
        }
        let mut lines = std::mem::take(&mut self.world.heard_lines);
        let now = Instant::now();
        self.speaker_faces.board.extra = Duration::from_secs(u64::from(self.settings.speaker_faces_extra));
        let mut heard: Vec<(Uuid, Heard)> = spoken.iter().map(|(id, _)| (*id, Heard::Voice)).collect();
        // the chat bar's own list of who types in say range (a frame old)
        heard.extend(self.chat_ui.nearby_typing.iter().map(|id| (*id, Heard::Typing)));
        for (id, what) in self.demo_speakers(now) {
            if let Heard::Line(chars) = what {
                lines.push((id, chars, Vec::new()));
            } else {
                // (the demo's voices have no level of their own)
                self.speaker_faces.voices.entry(id).or_insert(0.7);
                heard.push((id, what));
            }
        }
        heard.extend(lines.iter().map(|line| (line.0, Heard::Line(line.1))));
        for (id, what) in heard {
            if self.speaker_face_allowed(&id) {
                self.speaker_faces.board.hear(id, what, now, limit);
            }
        }
        for (id, chars, shapes) in lines {
            if self.speaker_face_allowed(&id) {
                self.speaker_faces.mouths.entry(id).or_default().say(now, reading(chars), shapes);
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

    /// Keep the tiles up to date and draw them, in the room the last frame's
    /// bars left. Called once this frame's name tags are placed and the
    /// world's labels are closed (the labels' layer cannot show a stage), and
    /// not at all with the interface hidden.
    pub(super) fn speaker_faces_show(&mut self, ctx: &egui::Context, p: &Palette) {
        let area = crate::ui::layout::work_area(ctx);
        let limit = usize::from(self.settings.speaker_faces.min(6));
        let now = Instant::now();
        let allowed: HashSet<Uuid> = self.speaker_faces.board.ids().filter(|id| self.speaker_face_allowed(id)).collect();
        // (no tile's time runs out under a drag or a slider; one no longer
        // allowed goes)
        let time = self.speaker_faces_held().unwrap_or(now);
        self.speaker_faces.board.prune(time, limit, |id| allowed.contains(id));
        let ids: Vec<Uuid> = self.speaker_faces.board.ids().collect();
        self.speaker_faces.mouths.retain(|id, _| ids.contains(id));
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
        self.speaker_faces_tiles(ctx, p, area);
    }

    /// A new picture of `id` as it stands now.
    fn speaker_face_draw(&mut self, id: &Uuid, background: [f32; 4], now: Instant) {
        let lib = self.world.avatar_lib.clone();
        let voice = self.speaker_faces.voices.get(id).copied();
        let mouth = self.speaker_faces.mouths.entry(*id).or_default();
        let held = mouth.step(id.as_u128() as u64, voice, now);
        let zoom = zoom_of(&self.settings.speaker_faces_zoom, id);
        let Some(tile) = self.speaker_faces.tiles.get_mut(id) else {
            return;
        };
        let serial = tile.stage.serial();
        let Ok(model) = tile.stage.model() else {
            return;
        };
        let model: &StageModel = model;
        let mut joints = crate::object_stage::shown_joints(&self.world, id, Some(model));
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
        // the speaker's mouth, on this picture's joints only (the wearer's
        // come first)
        if let Some(joints) = joints.as_mut() {
            let own = model.wearer_joints().min(joints.len());
            move_mouth(&mut joints[..own], &lib.rig, held);
        }
        let bones = joints.as_ref().map_or_else(|| model.still().clone(), |j| model.bones(j));
        // the face as this model's rigging shows it, once per model
        let face = match tile.face {
            Some((of, face)) if of == serial => face,
            _ => {
                let face = model.face_box(&lib.rig);
                log::debug!("speaker faces: face box {}", if face.is_some() { "found" } else { "none" });
                tile.face = Some((serial, face));
                face
            }
        };
        let face =
            face.filter(|(centre, half)| centre.is_finite() && half.is_finite() && FACE_SANE.contains(&(half / (FRAME_RADIUS * size))));
        // the head's size by what is framed: the face, else the neck
        let scale = face.map_or(size, |(_, half)| half * FACE_MARGIN / FRAME_RADIUS);
        // the face alone at zoom 1; tall hair and hats may be cut
        let radius = FRAME_RADIUS * scale / zoom;
        let center = face.map_or_else(
            || at + head.z_axis.truncate().normalize_or(Vec3::Z) * (FRAME_RISE * size),
            |(centre, _)| head.transform_point3(centre),
        );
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
            Some(p) if p.head.distance(center) < 1e-4 && p.radius == radius && *p.bones == *bones => p.pose.clone(),
            _ => model.pose(Standing::default(), &frame, &bones),
        };
        let view = aurora_render::preview::View {
            yaw: aim.y.atan2(aim.x),
            pitch: aim.z.clamp(-1.0, 1.0).asin(),
            distance: PORTRAIT_DISTANCE * scale / radius,
            fov: 2.0 * (radius / (PORTRAIT_DISTANCE * scale)).atan(),
            near: (PORTRAIT_DISTANCE - NEAR_FRONT) * scale / radius,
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
            radius,
        });
    }

    /// The tiles above name tags, `tagged` being each one's distance from
    /// the camera, resident, name and tag.
    fn speaker_faces_above(
        &mut self,
        ctx: &egui::Context,
        p: &Palette,
        inner: egui::Rect,
        side: f32,
        mut tagged: Vec<(f32, Uuid, String, egui::Rect)>,
        framed: &mut Vec<(Uuid, Framing)>,
    ) {
        tagged.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        let places: Vec<(egui::Rect, Option<egui::Vec2>)> = tagged
            .iter()
            .map(|(_, id, _, tag)| {
                let before = self.speaker_faces.above.get(id);
                // (a new one's height is a guess, for its first frame)
                let size = before.map_or(egui::vec2(side + TILE_AROUND, side + TILE_AROUND + 20.0), |s| s.size);
                let corner = egui::pos2(tag.center().x - size.x * 0.5, tag.top() - ABOVE_GAP - size.y);
                (egui::Rect::from_min_size(corner, size), before.map(|s| s.to))
            })
            .collect();
        let placed = place_above(&places, self.speaker_faces.row, inner);
        self.speaker_faces.above.retain(|id, _| tagged.iter().any(|t| t.1 == *id));
        let step = 1.0 - (-ctx.input(|i| i.stable_dt).min(0.1) / SLIDE).exp();
        // (the layer of the world's labels, before the bars: over the labels,
        // under the tiles and the windows, no pointer input)
        let lines = ctx.layer_painter(egui::LayerId::background());
        for (((_, id, name, tag), (natural, _)), place) in tagged.into_iter().zip(places).zip(placed) {
            let to = place.min - natural.min;
            let mut shown = self.speaker_faces.above.get(&id).map_or(to, |s| s.shown);
            shown += (to - shown) * step;
            if (to - shown).length() < 0.5 {
                shown = to;
            } else {
                ctx.request_repaint();
            }
            let at = inside(natural.translate(shown), inner);
            let (from, end) = closest(at, tag);
            if from.distance(end) > ABOVE_GAP + LINE_AFTER {
                lines.line_segment([from, end], egui::Stroke::new(LINE_WIDTH, p.ink.gamma_multiply(0.6)));
            }
            let Some(picture) = self.speaker_faces.tiles.get(&id).and_then(|t| t.picture.as_ref()) else {
                continue;
            };
            let mut framing = self.speaker_face_framing(&id);
            // (the row's order: on the background one, a click would reach
            // the world through it)
            let response = egui::Area::new(egui::Id::unique(("speaker_face_above", id)))
                .order(egui::Order::Middle)
                .fade_in(false)
                .fixed_pos(at.min)
                .constrain(false)
                .show(ctx, |ui| {
                    let (_, pictured) = speaker_face_tile(ui, p, picture, &id, &name, side);
                    speaker_face_zoom(ui, &id, pictured, &mut framing);
                })
                .response;
            let size = response.rect.size();
            self.speaker_faces.above.insert(id, Slide { to, shown, size });
            framed.push((id, framing));
        }
    }

    /// The tiles: above the speakers' name tags when asked for and drawn,
    /// the others in the row.
    fn speaker_faces_tiles(&mut self, ctx: &egui::Context, p: &Palette, area: egui::Rect) {
        let side = f32::from(self.settings.speaker_faces_size);
        static DEMO_ABOVE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let above = self.settings.speaker_faces_place == 1
            || (self.demo && *DEMO_ABOVE.get_or_init(|| std::env::var("AURORA_DEMO_SPEAKERS").is_ok_and(|v| v == "above")));
        let inner = area.shrink(EDGE);
        let ids: Vec<Uuid> = (self.speaker_faces.board.ids())
            .filter(|id| self.speaker_faces.tiles.get(id).is_some_and(|t| t.picture.is_some()))
            .collect();
        let mut row: Vec<(Uuid, String)> = Vec::new();
        let mut tagged: Vec<(f32, Uuid, String, egui::Rect)> = Vec::new();
        let mut framed: Vec<(Uuid, Framing)> = Vec::new();
        for id in ids {
            self.world.social.want_name(id);
            let name = self.world.social.display_name_in(NameScope::World, &id);
            // (only a tag drawn this frame, so never one RLVa hides)
            let tag = above
                .then(|| self.name_tags.iter().find(|t| t.id == id))
                .flatten()
                .filter(|t| area.intersects(t.rect));
            match tag {
                Some(tag) => tagged.push((tag.at.distance(self.camera.position), id, name, tag.rect)),
                None => row.push((id, name)),
            }
        }
        self.speaker_faces_above(ctx, p, inner, side, tagged, &mut framed);
        // (only as many as the view's width holds, the newest)
        let spacing = ctx.global_style().spacing.item_spacing.x;
        let fit = ((inner.width() + spacing) / (side + TILE_AROUND + spacing)).max(0.0) as usize;
        let shown = &row[row.len().saturating_sub(fit)..];
        if shown.is_empty() {
            self.speaker_faces.row = None;
            for (id, framing) in &framed {
                self.speaker_face_framed(*id, framing);
            }
            return;
        }
        // where it was dragged to, else the view's bottom right. Its left
        // edge stays put, so that it grows to the right until the view's edge
        // pushes it back; up or down by the half it is in
        let dragged = self.speaker_faces.drag.as_ref().and_then(|d| d.to);
        let (pivot, at) = match dragged.or(self.settings.speaker_faces_at) {
            Some([x, y]) => {
                let vertical = if y < 0.5 { egui::Align::Min } else { egui::Align::Max };
                (
                    egui::Align2([egui::Align::Min, vertical]),
                    area.min + egui::vec2(x, y) * area.size(),
                )
            }
            None => (egui::Align2::RIGHT_BOTTOM, inner.right_bottom()),
        };
        let mut grabbed = false;
        let response = egui::Area::new(egui::Id::unique("speaker_faces"))
            .order(egui::Order::Middle)
            .pivot(pivot)
            .fixed_pos(at)
            .constrain_to(inner)
            .show(ctx, |ui| {
                ui.horizontal_top(|ui| {
                    for (id, name) in shown {
                        let Some(picture) = self.speaker_faces.tiles.get(id).and_then(|t| t.picture.as_ref()) else {
                            continue;
                        };
                        let mut framing = self.speaker_face_framing(id);
                        let (tile, pictured) = speaker_face_tile(ui, p, picture, id, name, side);
                        // (over the picture and the name; a click does nothing)
                        let grab = ui
                            .interact(
                                tile.rect,
                                egui::Id::unique(("speaker_face_grab", id)),
                                egui::Sense::click_and_drag(),
                            )
                            .on_hover_and_drag_cursor(egui::CursorIcon::Move);
                        grabbed |= grab.drag_started_by(egui::PointerButton::Primary);
                        // (made after the grab, so over it: it never moves the row)
                        speaker_face_zoom(ui, id, pictured, &mut framing);
                        framed.push((*id, framing));
                    }
                });
            })
            .response;
        self.speaker_faces.row = Some(response.rect);
        for (id, framing) in &framed {
            self.speaker_face_framed(*id, framing);
        }
        if grabbed
            && self.speaker_faces.drag.is_none()
            && let Some(press) = ctx.input(|i| i.pointer.press_origin())
        {
            self.speaker_faces.drag = Some(Drag {
                since: Instant::now(),
                press,
                from: response.rect,
                to: None,
            });
        }
    }
}

/// One tile: the picture, `side` points square, and the name under it. The
/// tile's response and the picture's place.
fn speaker_face_tile(ui: &mut egui::Ui, p: &Palette, picture: &Picture, id: &Uuid, name: &str, side: f32) -> (egui::Response, egui::Rect) {
    let tile = crate::ui::widgets::overlay(ui, p, egui::Margin::same(4), |ui| {
        ui.vertical(|ui| {
            ui.set_width(side);
            let (rect, _) = ui.allocate_exact_size(egui::vec2(side, side), egui::Sense::hover());
            aurora_render::preview::paint_stage(
                ui,
                egui::Id::unique(("speaker_face", id)),
                picture.model.clone(),
                picture.view,
                rect,
                Some(picture.pose.clone()),
                None,
            );
            ui.add(
                egui::Label::new(egui::RichText::new(name).color(p.ink))
                    .truncate()
                    .selectable(false),
            );
            rect
        })
        .inner
    });
    (tile.response, tile.inner)
}

/// The framing slider over the lower edge of `picture`, while the pointer is
/// on the picture or holds it. It takes no room of its own.
fn speaker_face_zoom(ui: &mut egui::Ui, id: &Uuid, picture: egui::Rect, framing: &mut Framing) {
    let shown = framing.held || ui.rect_contains_pointer(picture);
    framing.held = false;
    if !shown {
        return;
    }
    let bar = egui::Rect::from_min_max(
        egui::pos2(picture.left() + 8.0, picture.bottom() - 22.0),
        egui::pos2(picture.right() - 8.0, picture.bottom() - 4.0),
    );
    let mut over = ui.new_child(egui::UiBuilder::new().id_salt(("speaker_face_zoom", id)).max_rect(bar));
    over.spacing_mut().slider_width = bar.width();
    let slider = over.add(
        egui::Slider::new(&mut framing.zoom, ZOOM_MIN..=ZOOM_MAX)
            .logarithmic(true)
            .trailing_fill(true)
            .show_value(false),
    );
    framing.held = slider.is_pointer_button_down_on();
    framing.changed = slider.changed();
}
