//! AURORA_DEMO_SLOPE_RAMP=1: a ramp of objects south of the arrival (15°,
//! 3 m wide, up to a flat top 2.7 m high) to walk up and down, for "Follow
//! the slope" and its "Objects count as ground".
// aurora-local-patch: follow-slope-demo-file

use super::*;

const RAMP: u32 = 3_990_101;
const TOP: u32 = 3_990_102;

/// The ramp's foot, its middle.
const FOOT: (f32, f32) = (128.0, 122.0);
/// Its pitch (radians, 15°).
const PITCH: f32 = 0.2618;
/// Its length on the ground, then the flat top's, both towards -y.
const RUN: f32 = 10.0;
const FLAT: f32 = 3.0;
const WIDTH: f32 = 3.0;
const THICK: f32 = 0.2;

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("AURORA_DEMO_SLOPE_RAMP").is_ok_and(|v| v.trim() == "1"))
}

/// The ramp's walkable top over (x, y), for the demo's movement stand-in.
pub fn floor_under(x: f32, y: f32) -> Option<f32> {
    let along = FOOT.1 - y;
    let on = enabled() && (x - FOOT.0).abs() <= WIDTH * 0.5 && (0.0..=RUN + FLAT).contains(&along);
    on.then(|| base_floor(FOOT.0, FOOT.1) + along.min(RUN) * PITCH.tan())
}

pub fn tick(world: &mut crate::world::World, frame: u64) {
    if !enabled() || frame != 60 {
        return;
    }
    let base = base_floor(FOOT.0, FOOT.1);
    let rise = RUN * PITCH.tan();
    let slab = |id: u32, at: Vec3, rot: Quat, size: Vec3| {
        let boxp = shape(LL_PCODE_PATH_LINE, LL_PCODE_PROFILE_SQUARE, 100, 0, 0);
        prim(
            id,
            at,
            rot,
            size,
            boxp,
            te([0.55, 0.5, 0.42, 1.0], 0, false, 0.0),
            ExtraParams::default(),
            "",
        )
    };
    let ramp = Vec3::new(FOOT.0, FOOT.1 - RUN * 0.5, base + rise * 0.5 - THICK * 0.5 / PITCH.cos());
    let top = Vec3::new(FOOT.0, FOOT.1 - RUN - FLAT * 0.5, base + rise - THICK * 0.5);
    let objects = vec![
        slab(
            RAMP,
            ramp,
            Quat::from_rotation_x(-PITCH),
            Vec3::new(WIDTH, RUN / PITCH.cos(), THICK),
        ),
        slab(TOP, top, Quat::IDENTITY, Vec3::new(WIDTH, FLAT, THICK)),
    ];
    log::info!("demo slope ramp: 15° ramp south of the arrival");
    world.apply(NetEvent::ObjectUpdates { handle: HANDLE, objects });
}
