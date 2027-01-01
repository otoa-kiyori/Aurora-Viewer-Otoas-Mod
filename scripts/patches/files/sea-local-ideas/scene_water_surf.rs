//! Avatars at the surface kept on top of the sea (local patch set).
//!
//! With the saved switch `water_effects.ocean_ride` on, our avatar and the
//! others near the camera that are at the water's surface are drawn on the
//! sea's long swell (`Sea::long_waves` through the shaders' `surface_level`;
//! floating objects ride every wave), with their own weight
//! (movement/water_surf.rs): never under the surface, thrown by a wave that
//! gives way faster than gravity, carried a little by a steep face. Drawing
//! only: no position is changed and nothing is sent.
// aurora-local-patch: sea-local-ideas-surf-scene-file

use super::Scene;
use crate::world::World;
use aurora_render::water_sea::Sea;
use aurora_render::{WaterEffects, WaterGround};
use glam::{Vec2, Vec3};
use std::time::Instant;

/// How far from the camera avatars are kept on the sea (m), and how many
/// at most (the nearest).
const RANGE: f32 = 96.0;
const MOST: usize = 16;
/// How far each side of an avatar the sea is read for its slope (m).
const SLOPE_REACH: f32 = 0.6;

/// Whether an avatar the simulator has at height `z` (its middle), `tall`
/// m tall, is at the surface of water at `level` over ground at `floor`:
/// its body crosses the water line (a swimmer, a floater) or its feet are
/// on it (walking on the water), and it does not stand on the bottom.
/// Someone on a jetty a step over the water, on the beach or walking on
/// the sea bed is not.
pub fn afloat(z: f32, tall: f32, level: f32, floor: f32) -> bool {
    let (feet, head) = (z - tall * 0.5, z + tall * 0.5);
    z.is_finite() && tall.is_finite() && feet <= level + 0.3 && head >= level - 0.3 && feet - floor > 0.5
}

/// Advance the avatars on `sea` to `time`, around `eye`.
pub fn update(world: &mut World, settings: WaterEffects, sea: &Sea, ground: &WaterGround, time: f32, eye: Vec3) {
    if !world.water_ride.keyframed.on {
        world.water_ride.surf.clear();
        return;
    }
    let now = Instant::now();
    let own = world.agent_id;
    let own_out = world.teleporting || !world.movement_complete || world.agent.is_sitting();
    let own_afloat = !own_out && world.water_float.surfaced();
    let region = world.main_region.unwrap_or(0);
    let mut near: Vec<(f32, uuid::Uuid, Vec3, f32, bool)> = Vec::new();
    for (i, o) in world.objects.avatars() {
        if o.parent_id != 0 {
            continue;
        }
        let Some((p, _, _)) = Scene::object_transform_raw(world, i, now, 0, None) else {
            continue;
        };
        let d = p.truncate().distance_squared(eye.truncate());
        let ours = o.full_id == own;
        if !ours && d > RANGE * RANGE {
            continue;
        }
        let Some([floor, level]) = ground.sample(p.truncate()) else {
            continue;
        };
        let at_surface = if ours {
            own_afloat
        } else {
            afloat(p.z, o.scale.z.abs(), level, floor)
        };
        // (our own first)
        near.push((if ours { -1.0 } else { d }, o.full_id, p, level, at_surface));
    }
    near.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    if own_out {
        world.water_ride.surf.drop_now(&own);
    }
    for (_, id, p, level, at_surface) in near.into_iter().take(MOST) {
        let reading = at_surface.then(|| {
            let height = |q: Vec2| {
                let floor = ground.sample(q).map_or(level - 20.0, |g| g[0]);
                let at = ground.sea_point(q, sea, level - floor);
                aurora_render::water_effects::surface_level(q, time, settings, sea, level, &at) - level
            };
            // where it is drawn: carried by the faces
            let q = p.truncate() + world.water_ride.surf.push(&id);
            let slope = Vec2::new(
                height(q + Vec2::X * SLOPE_REACH) - height(q - Vec2::X * SLOPE_REACH),
                height(q + Vec2::Y * SLOPE_REACH) - height(q - Vec2::Y * SLOPE_REACH),
            ) / (2.0 * SLOPE_REACH);
            (height(q), slope)
        });
        world.water_ride.surf.step(id, region, p, time, reading);
    }
    world.water_ride.surf.sweep(time);
}

#[cfg(test)]
mod tests {
    use super::afloat;

    #[test]
    fn swimmers_and_water_walkers_are_at_the_surface_others_are_not() {
        let (level, deep) = (20.0, 5.0);
        // a swimmer half in the water, a floater, feet on the water
        assert!(afloat(20.0, 1.9, level, deep));
        assert!(afloat(19.4, 1.9, level, deep));
        assert!(afloat(20.95, 1.9, level, deep));
        // on a jetty a step over the water; flying over it
        assert!(!afloat(21.6, 1.9, level, deep));
        assert!(!afloat(40.0, 1.9, level, deep));
        // deep under; standing on the bottom in shallow water; on the beach
        assert!(!afloat(15.0, 1.9, level, deep));
        assert!(!afloat(19.9, 1.9, level, 18.9));
        assert!(!afloat(20.9, 1.9, level, 20.0));
        assert!(!afloat(f32::NAN, 1.9, level, deep));
    }
}
