//! AURORA_DEMO_SNOW_PRINTS=<count>[,<half length m>[,every|once[,<round
//! m>]]]: the region's list of footprints filled at once with wide prints
//! round the avatar (with `AURORA_SNOW` and `AURORA_SNOW_LYING`), to
//! measure what the footprints' map costs to draw at a full list: `count`
//! prints (16384 at most, what a region keeps), each a round one of this
//! half length (2 m when not given, the widest a moving prim presses; 0.04
//! to 2), spread over the `round` m about the avatar (12 when not given;
//! 0: all at one place, as a linkset turning where it stands pressed
//! them), on the ground. With `every`, the list is marked changed on every
//! frame from then on, as while someone walks: the map is drawn again each
//! frame, its worst case. With `AURORA_PROFILE=1`,
//! the `snow prints:` line of each second tells how many the renderer draws
//! and the texels of their quads, and `g_weather_memory` what they cost.
// aurora-local-patch: snow-print-bound-demo

use super::*;
use glam::Vec2;

/// The frame the prints are pressed, as the footprints demo's trail (the
/// region's first prints are made: a region change before them clears it).
const PRESS_FRAME: u64 = 300;
/// The most prints a region keeps (scene/snow_trail.rs `MAX_PRINTS`).
const MOST: usize = 16384;
/// The half length of the widest print a moving prim presses, and how hard
/// it presses (scene/snow_trail.rs `OBJECT_WIDEST`, `OBJECT_PRESS`).
const WIDEST: f32 = 2.0;
const PRESS: f32 = 0.7;
/// How far round the avatar the prints are spread (m): inside the map.
const ROUND: f32 = 12.0;

/// What the variable asks for: how many prints, their half length (m),
/// whether the list is marked changed on every frame, and how far round
/// the avatar they are spread (m).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Asked {
    count: usize,
    half: f32,
    every: bool,
    round: f32,
}

fn parse(text: &str) -> Option<Asked> {
    let mut parts = text.split(',').map(str::trim);
    let count = parts.next()?.parse::<usize>().ok().filter(|n| *n > 0)?.min(MOST);
    let half = match parts.next() {
        Some(h) => h.parse::<f32>().ok().filter(|h| h.is_finite())?.clamp(0.04, WIDEST),
        None => WIDEST,
    };
    let every = match parts.next() {
        Some("every") => true,
        Some("once") | None => false,
        Some(_) => return None,
    };
    let round = match parts.next() {
        Some(r) => r.parse::<f32>().ok().filter(|r| r.is_finite())?.clamp(0.0, ROUND),
        None => ROUND,
    };
    Some(Asked { count, half, every, round })
}

/// What the variable asks for, read once.
fn asked() -> Option<Asked> {
    static ASKED: std::sync::OnceLock<Option<Asked>> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| std::env::var("AURORA_DEMO_SNOW_PRINTS").ok().and_then(|v| parse(&v)))
}

/// Where print `i` of `count` lies round `centre`: a sunflower's seeds
/// over `round` m, the first at the middle.
fn place(i: usize, count: usize, centre: Vec2, round: f32) -> Vec2 {
    let far = round * ((i as f32 + 0.5) / count as f32).sqrt();
    centre + Vec2::from_angle(i as f32 * 2.399_963) * far
}

/// From `PRESS_FRAME`, once the avatar stands somewhere (`centre`), the
/// prints added to the region's, as `SnowTrails::press` keeps them (pressed
/// now, round, on the demo's floor); then, with `every`, the list marked
/// changed each frame.
pub fn tick(scene: &mut crate::scene::Scene, frame: u64, centre: Vec3) {
    static PRESSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let Some(Asked { count, half, every, round }) = asked() else {
        return;
    };
    if frame < PRESS_FRAME || !centre.is_finite() || centre == Vec3::ZERO {
        return;
    }
    let trails = &mut scene.snow_trails;
    if PRESSED.swap(true, std::sync::atomic::Ordering::Relaxed) {
        if every {
            trails.generation += 1;
        }
        return;
    }
    let fallen = trails.fallen;
    let prints = std::sync::Arc::make_mut(&mut trails.prints);
    for i in 0..count {
        let at = place(i, count, centre.truncate(), round);
        prints.push([at.x, at.y, 0.0, half, floor_at(at.x, at.y), fallen, PRESS, 1.0]);
    }
    if prints.len() > MOST {
        let extra = prints.len() - MOST;
        prints.drain(..extra);
    }
    trails.generation += 1;
    log::info!("demo snow prints: {count} prints of {half} m pressed round the avatar at frame {frame}");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_variable_gives_a_count_a_half_length_and_how_often() {
        let asked = |count, half, every, round| Some(Asked { count, half, every, round });
        assert_eq!(parse("16384"), asked(16384, 2.0, false, 12.0));
        assert_eq!(parse(" 500 , 0.6 "), asked(500, 0.6, false, 12.0));
        assert_eq!(parse("500,0.6,every"), asked(500, 0.6, true, 12.0));
        assert_eq!(parse("500,0.6,once,0"), asked(500, 0.6, false, 0.0));
        assert_eq!(parse("500,0.6,every,99"), asked(500, 0.6, true, 12.0));
        // no more than a region keeps, no wider than a prim presses
        assert_eq!(parse("99999,9"), asked(16384, 2.0, false, 12.0));
        assert_eq!(parse("10,0"), asked(10, 0.04, false, 12.0));
        assert_eq!(parse("0"), None);
        assert_eq!(parse("many"), None);
        assert_eq!(parse("10,wide"), None);
        assert_eq!(parse("10,nan"), None);
        assert_eq!(parse("10,1,often"), None);
        assert_eq!(parse("10,1,every,far"), None);
    }

    #[test]
    fn the_prints_lie_round_the_avatar_inside_the_map() {
        let centre = Vec2::new(132.0, 128.0);
        let places: Vec<Vec2> = (0..16384).map(|i| place(i, 16384, centre, ROUND)).collect();
        assert!(places.iter().all(|p| p.distance(centre) <= ROUND), "the map is 16 m each way");
        // spread: every quarter of the disc has its share
        let east = places.iter().filter(|p| p.x > centre.x).count();
        let far = places.iter().filter(|p| p.distance(centre) > ROUND * 0.5).count();
        assert!((7500..8900).contains(&east) && (11500..13000).contains(&far), "{east} {far}");
        assert!(place(0, 1, centre, ROUND).distance(centre) < ROUND);
        // all at one place
        assert_eq!(place(77, 100, centre, 0.0), centre);
    }
}
