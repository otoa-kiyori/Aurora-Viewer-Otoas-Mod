// aurora-local-patch: speaker-faces-mouth
//! The mouth of a speaker face: four mild vowel shapes, blended, for the
//! tile's picture only. Pure: the clock is the caller's.
//!
//! A chat line is reduced once to a run of shapes (the text is not kept) and
//! played over its reading time. A voice has only its level, so its shapes
//! are a seeded walk over the four, opened by the level.
//!
//! What each shape does to the face is its animation file (`posed`), and
//! nothing else.

use std::sync::OnceLock;
use std::time::{Duration, Instant};

use aurora_assets::anim::parse_animation;
use glam::Quat;

/// A mouth shape: a pause, or a vowel.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shape {
    Rest,
    A,
    O,
    U,
    Ie,
}

/// One joint of a shape: its rotation away from rest, in the joint's own
/// axes (the face joints rest unturned, so it is the file's local rotation).
pub struct Posed {
    pub joint: String,
    pub turn: Quat,
}

/// When each file is read: the middle of its hold (frame 10 of 30 a second),
/// in seconds. Its eases, priority and length are not used.
const HELD_AT: f32 = 10.0 / 30.0;

/// The joints of one shape as its file holds them; a file that cannot be
/// read leaves the shape empty.
fn read(name: &str, file: &[u8]) -> Vec<Posed> {
    match parse_animation(file) {
        Ok(animation) => animation
            .joints
            .into_iter()
            .filter_map(|joint| {
                let held = joint
                    .rot_keys
                    .iter()
                    .min_by(|a, b| (a.time - HELD_AT).abs().total_cmp(&(b.time - HELD_AT).abs()))?;
                Some(Posed {
                    turn: held.rotation,
                    joint: joint.joint_name,
                })
            })
            .collect(),
        Err(e) => {
            log::warn!("speaker faces: mouth shape {name} cannot be read ({e})");
            Vec::new()
        }
    }
}

/// What a shape does to the face: the four files beside this module (short
/// partial animations made for it), read once. Replacing a file changes its
/// shape.
fn posed(shape: Shape) -> &'static [Posed] {
    static SHAPES: OnceLock<[Vec<Posed>; 4]> = OnceLock::new();
    let shapes = SHAPES.get_or_init(|| {
        [
            read("A", include_bytes!("speaker_faces_mouth_shapes/mouth_A.anim")),
            read("O", include_bytes!("speaker_faces_mouth_shapes/mouth_O.anim")),
            read("U", include_bytes!("speaker_faces_mouth_shapes/mouth_U.anim")),
            read("E/I", include_bytes!("speaker_faces_mouth_shapes/mouth_EI.anim")),
        ]
    });
    match shape {
        Shape::Rest => &[],
        Shape::A => &shapes[0],
        Shape::O => &shapes[1],
        Shape::U => &shapes[2],
        Shape::Ie => &shapes[3],
    }
}

/// The time constant of the smoothing, in seconds.
const EASE: f32 = 0.1;
/// Shapes a second at most along a line.
const PACE: f32 = 6.0;
/// Shapes a second of the guessed walk.
const GUESS_PACE: f32 = 3.5;
/// Shapes kept of one line at most.
const MOST: usize = 1024;

/// The vowel a character stands for, or a pause; None for any other.
fn shape_of(c: char) -> Option<Shape> {
    // (katakana reads as the hiragana 0x60 below it)
    let c = match c {
        '\u{30a1}'..='\u{30f6}' => char::from_u32(u32::from(c) - 0x60).unwrap_or(c),
        _ => c.to_lowercase().next().unwrap_or(c),
    };
    if c.is_whitespace() || c.is_ascii_punctuation() || "、。！？…・「」（）".contains(c) {
        Some(Shape::Rest)
    } else if "aàáâãäåāăąæぁあかがさざただなはばぱまゃやらゎわ".contains(c) {
        Some(Shape::A)
    } else if "oòóôõöøōőœぉおこごそぞとどのほぼぽもょよろを".contains(c) {
        Some(Shape::O)
    } else if "uùúûüūůűųぅうくぐすずつづぬふぶぷむゅゆるゔ".contains(c) {
        Some(Shape::U)
    } else if "eèéêëēėęěiìíîïīįıyýÿぃいきぎしじちぢにひびぴみりゐぇえけげせぜてでねへべぺめれゑ".contains(c)
    {
        Some(Shape::Ie)
    } else {
        None
    }
}

/// A line of chat as a run of shapes, empty when its script gives no vowel.
pub fn codes(text: &str) -> Vec<Shape> {
    let mut out: Vec<Shape> = Vec::new();
    for shape in text.chars().filter_map(shape_of) {
        if shape != Shape::Rest || out.last().is_some_and(|last| *last != Shape::Rest) {
            out.push(shape);
        }
        if out.len() >= MOST {
            break;
        }
    }
    if out.last() == Some(&Shape::Rest) {
        out.pop();
    }
    out
}

/// The walk's shape `t` seconds in, A the most often.
fn guess(seed: u64, t: f32) -> Shape {
    let step = (t * GUESS_PACE) as u64;
    match (seed ^ step).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 56 {
        0..=101 => Shape::A,
        102..=152 => Shape::O,
        153..=203 => Shape::U,
        _ => Shape::Ie,
    }
}

/// A chat line being said.
struct Line {
    since: Instant,
    length: Duration,
    shapes: Vec<Shape>,
}

/// Where one joint of a mouth stands now, as `Posed`.
pub struct Held {
    pub joint: &'static str,
    pub turn: Quat,
}

/// One speaker's mouth.
#[derive(Default)]
pub struct Mouth {
    line: Option<Line>,
    born: Option<Instant>,
    at: Option<Instant>,
    held: Vec<Held>,
}

impl Mouth {
    /// A line to say over `length`, thinned to the pace it can be shown at.
    pub fn say(&mut self, now: Instant, length: Duration, mut shapes: Vec<Shape>) {
        let room = (length.as_secs_f32() * PACE) as usize;
        if shapes.len() > room {
            shapes = (0..room).map(|i| shapes[i * shapes.len() / room]).collect();
        }
        self.line = Some(Line {
            since: now,
            length,
            shapes,
        });
    }

    /// The joints away from rest now: toward the voice's shape when `voice`
    /// (0 to 1) is heard, else the line's, else rest. Each joint eases from
    /// where it is, so that one shape runs into the next.
    pub fn step(&mut self, seed: u64, voice: Option<f32>, now: Instant) -> &[Held] {
        let t = now.duration_since(*self.born.get_or_insert(now)).as_secs_f32();
        self.line.take_if(|line| now.duration_since(line.since) >= line.length);
        let (shape, strength) = match (voice, &self.line) {
            (Some(level), _) if level > 0.0 => (guess(seed, t), level.min(1.0)),
            (_, Some(line)) => {
                let along = now.duration_since(line.since).as_secs_f32() / line.length.as_secs_f32().max(0.1);
                let at = (along * line.shapes.len() as f32) as usize;
                (line.shapes.get(at).copied().unwrap_or_else(|| guess(seed, t)), 1.0)
            }
            _ => (Shape::Rest, 0.0),
        };
        let target = posed(shape);
        for p in target {
            if !self.held.iter().any(|h| h.joint == p.joint) {
                self.held.push(Held {
                    joint: &p.joint,
                    turn: Quat::IDENTITY,
                });
            }
        }
        let dt = self.at.replace(now).map_or(0.0, |at| now.duration_since(at).as_secs_f32().min(0.5));
        let follow = 1.0 - (-dt / EASE).exp();
        self.held.retain_mut(|h| {
            let to = target
                .iter()
                .find(|p| p.joint == h.joint)
                .map_or(Quat::IDENTITY, |p| Quat::IDENTITY.slerp(p.turn, strength));
            h.turn = h.turn.slerp(to, follow);
            // (settled at rest: the pose is kept, not made again)
            let rest = |q: Quat| q.angle_between(Quat::IDENTITY) < 1e-3;
            !(rest(to) && rest(h.turn))
        });
        &self.held
    }
}
