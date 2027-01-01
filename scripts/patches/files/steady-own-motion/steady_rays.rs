// aurora-local-patch: steady-own-motion-rays-file
//! The walls and floors the Steady movement stops at and stands on
//! (`crate::steady_motion`): what one collides with, so no phantom object,
//! attachment, avatar or physical object, and faces that are not drawn count.

use std::time::Instant;

use glam::Vec3;

use super::Scene;
use super::picking::ray_may_hit;
use crate::build::edits::FLAGS_PHANTOM;
use crate::world::World;

impl Scene {
    /// The first solid face within `far` m along `dir` (unit) from `from`:
    /// how far it is, and the height part of its normal (1: flat ground).
    pub(crate) fn solid_within(&self, world: &World, from: Vec3, dir: Vec3, far: f32) -> Option<(f32, f32)> {
        let ray = (from, dir);
        let mut candidates = Vec::new();
        self.pick.ray_candidates(ray, &mut candidates);
        let now = Instant::now();
        let phantom = |o: &crate::world::objects::Object| o.update_flags & FLAGS_PHANTOM != 0;
        candidates
            .into_iter()
            .filter_map(|idx| {
                let (g, o) = (self.gpu.get(idx)?, world.objects.get(idx)?);
                if g.hud
                    || g.rigged
                    || g.physical
                    || g.is_avatar
                    || g.owner_avatar.is_some()
                    || o.pcode != aurora_prim::params::LL_PCODE_VOLUME
                    || !ray_may_hit(g, ray)
                    || phantom(o)
                    || world.objects.get(world.objects.linkset_root(idx)).is_some_and(phantom)
                {
                    return None;
                }
                let hit = self.face_hit(world, idx, ray, now, true)?;
                (hit.t.is_finite() && hit.t >= 0.0 && hit.t <= far).then_some((hit.t, hit.normal.z))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
    }

    /// The height of the terrain or of the highest solid face under `from`,
    /// at most `far` down.
    pub(crate) fn solid_floor(&self, world: &World, from: Vec3, far: f32) -> Option<f32> {
        let object = self.solid_within(world, from, -Vec3::Z, far).map(|(t, _)| from.z - t);
        let land = world.ground_height(from).filter(|h| *h <= from.z && from.z - *h <= far);
        object.into_iter().chain(land).reduce(f32::max)
    }
}
