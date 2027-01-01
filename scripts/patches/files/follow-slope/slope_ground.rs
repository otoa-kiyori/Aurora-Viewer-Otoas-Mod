//! Follow the slope (local patch set): the surface the avatar can stand on
//! under a point, for the camera (camera/slope_follow.rs).
//!
//! `Scene::ground_below` counts phantom objects and worn attachments, and
//! skips faces that are not drawn; this one leaves out what one walks
//! through and keeps invisible ramps.
// aurora-local-patch: follow-slope-ground-file

use std::time::Instant;

use glam::Vec3;

use super::Scene;
use super::picking::ray_may_hit;
use crate::build::edits::FLAGS_PHANTOM;
use crate::world::World;

impl Scene {
    /// The height of the terrain or of the highest solid object under `from`,
    /// at most `far` down, leaving out avatars, attachments, phantom and
    /// physical objects and the linkset `skip` (the vehicle one sits on).
    pub(crate) fn standable_below(&self, world: &World, from: Vec3, far: f32, skip: Option<usize>) -> Option<f32> {
        let ray = (from, -Vec3::Z);
        let mut candidates = Vec::new();
        self.pick.ray_candidates(ray, &mut candidates);
        let now = Instant::now();
        let mut best = world.ground_height(from).filter(|h| *h <= from.z && from.z - *h <= far);
        for idx in candidates {
            let (Some(g), Some(o)) = (self.gpu.get(idx), world.objects.get(idx)) else {
                continue;
            };
            if g.hud
                || g.rigged
                || g.physical
                || g.is_avatar
                || g.owner_avatar.is_some()
                || o.pcode != aurora_prim::params::LL_PCODE_VOLUME
                || !ray_may_hit(g, ray)
            {
                continue;
            }
            let root = world.objects.linkset_root(idx);
            let phantom = |o: &crate::world::objects::Object| o.update_flags & FLAGS_PHANTOM != 0;
            if Some(root) == skip || phantom(o) || world.objects.get(root).is_some_and(phantom) {
                continue;
            }
            if let Some(hit) = self.face_hit(world, idx, ray, now, true)
                && hit.t.is_finite()
                && hit.t >= 0.0
                && hit.t <= far
            {
                let z = from.z - hit.t;
                best = Some(best.map_or(z, |b| b.max(z)));
            }
        }
        best
    }
}
