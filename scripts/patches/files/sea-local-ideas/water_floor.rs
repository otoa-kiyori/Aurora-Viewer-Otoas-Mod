// aurora-local-patch: sea-local-ideas-floor-file
//! A wave never draws an avatar below what it stands on (local patch set):
//! standing in the shallows or on a low platform, the trough of a passing
//! wave lowered it into the ground. The drawn avatar goes down with the water
//! only as far as its floor, the higher of the land and of the simulator's
//! contact plane (a solid object's top), and stays there until the water
//! rises again. Both are already held for it: no search of the scene. A
//! swimmer just above a submerged object it does not touch has no plane, and
//! may still dip into it.

use std::time::Instant;

use glam::{Vec2, Vec4};

use crate::scene::Scene;
use crate::world::World;

/// How near an avatar's feet the contact plane must lie to be what it stands
/// on (m): the plane is kept through updates without one
/// (LLVOAvatar::mFootPlane), so a swimmer still holds the plane of a floor
/// left long ago.
const NEAR: f32 = 0.3;

/// The lowest the water may draw an avatar whose feet are at `feet`, over the
/// `land` and the `contact` plane's height there (m): 0 on its floor or under
/// it, negative above, no limit with neither known.
fn lowest(feet: f32, land: Option<f32>, contact: Option<f32>) -> f32 {
    if !feet.is_finite() {
        return f32::NEG_INFINITY;
    }
    let contact = contact.filter(|z| (z - feet).abs() <= NEAR);
    land.into_iter()
        .chain(contact)
        .filter(|z| z.is_finite())
        .map(|z| (z - feet).min(0.0))
        .fold(f32::NEG_INFINITY, f32::max)
}

/// The height of the simulator's contact `plane` at `p` (both in the region's
/// coordinates); none for no contact or a wall.
fn plane_height(plane: Vec4, p: Vec2) -> Option<f32> {
    (plane.is_finite() && plane.z > 0.1).then(|| (plane.w - plane.x * p.x - plane.y * p.y) / plane.z)
}

/// The floor of every avatar the water lifts or lowers this frame
/// (`World::water_visual_dz` reads them).
pub fn update(world: &mut World) {
    let now = Instant::now();
    let own = world.agent_id;
    let floating = world.water_float.offset() != 0.0;
    let mut floors = std::mem::take(&mut world.water_ride.floors);
    floors.clear();
    for (i, o) in world.objects.avatars() {
        let id = o.full_id;
        if o.parent_id != 0 || !(world.water_ride.surf.shift(&id).is_some() || floating && id == own) {
            continue;
        }
        let Some((p, _, _)) = Scene::object_transform_raw(world, i, now, 0, None) else {
            continue;
        };
        // the plane where the simulator has the avatar, the land under where
        // the waves have carried the drawn one
        let contact = o
            .foot_plane
            .zip(world.region_offset(o.key.region))
            .and_then(|(plane, off)| plane_height(plane, (p - off).truncate()));
        let land = world.ground_height(p + world.water_ride.surf.push(&id).extend(0.0));
        floors.insert(id, lowest(p.z - o.scale.z.abs() * 0.5, land, contact));
    }
    world.water_ride.floors = floors;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_trough_stops_at_the_land_below_at_and_above_the_feet() {
        // 0.4 m of water under the feet: the wave takes it, not more
        assert!((lowest(10.0, Some(9.6), None) + 0.4).abs() < 1e-5);
        assert_eq!(lowest(10.0, Some(10.0), None), 0.0);
        // feet a little into a slope: never lowered, never raised
        assert_eq!(lowest(10.0, Some(10.2), None), 0.0);
        assert_eq!(lowest(10.0, None, None), f32::NEG_INFINITY);
    }

    #[test]
    fn an_object_stood_on_holds_the_avatar_and_an_old_plane_does_not() {
        assert_eq!(lowest(10.0, Some(2.0), Some(10.0)), 0.0);
        assert!((lowest(10.0, Some(2.0), Some(9.8)) + 0.2).abs() < 1e-5);
        // swimming 4 m under, or 5 m over, a floor left long ago
        assert_eq!(lowest(10.0, Some(2.0), Some(14.0)), -8.0);
        assert_eq!(lowest(10.0, Some(2.0), Some(5.0)), -8.0);
    }

    #[test]
    fn the_height_comes_back_to_the_wave_without_a_jump() {
        let low = lowest(10.0, Some(9.75), None);
        let wave = [-0.6_f32, -0.4, -0.25, -0.1, 0.0, 0.3];
        assert_eq!(wave.map(|dz| dz.max(low)), [-0.25, -0.25, -0.25, -0.1, 0.0, 0.3]);
    }

    #[test]
    fn a_contact_plane_gives_its_height_and_a_wall_none() {
        assert_eq!(plane_height(Vec4::new(0.0, 0.0, 1.0, 22.0), Vec2::new(5.0, 7.0)), Some(22.0));
        let slope = Vec4::new(-0.6, 0.0, 0.8, 8.0);
        assert!((plane_height(slope, Vec2::new(4.0, 0.0)).expect("a floor") - 13.0).abs() < 1e-5);
        assert_eq!(plane_height(Vec4::new(1.0, 0.0, 0.0, 3.0), Vec2::ZERO), None);
        assert_eq!(plane_height(Vec4::ZERO, Vec2::ZERO), None);
    }
}
