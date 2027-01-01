// aurora-local-patch: speaker-faces-face-box
//! Where a worn model's face is, for the speaker faces: the box of what the
//! Bento face and eye joints move, in the head joint's rest space. Hair, horns
//! and hats hang on `mHead` or are not rigged, so they stay out; so do the
//! face's ear joints, which long ears hang on. A child of the stage's build,
//! whose clusters it reads; no other stage asks for it.

use glam::Vec3;

use super::{Driver, StageModel};
use crate::object_stage::layout::Bounds;
use crate::scene::anim::Rig;

impl StageModel {
    /// The face's box: its centre in the head joint's space, and half its
    /// height (m). None without Bento face rigging.
    pub fn face_box(&self, rig: &Rig) -> Option<(Vec3, f32)> {
        let head = *rig.names.get("mHead")?;
        // the head at rest, from any bone on it: at rest a bone is its joint
        let on_head = self.drivers.iter().position(|d| matches!(d, Driver::Joint(j) if *j == head))?;
        let head_inv = self.still.get(on_head)?.inverse();
        let mut bounds = Bounds::default();
        // (the system body's eyeballs alone are no face)
        let mut rigged = false;
        for cluster in &self.clusters {
            let Some(Driver::Joint(joint)) = self.drivers.get(cluster.bone) else {
                continue;
            };
            let name = rig.canonical_names.get(*joint).map_or("", String::as_str);
            let face = name.starts_with("mFace") && !name.starts_with("mFaceEar");
            if !face && !name.starts_with("mEye") {
                continue;
            }
            rigged |= face;
            let at = head_inv * *self.still.get(cluster.bone)? * *self.bind.get(cluster.bone)?;
            for corner in cluster.bounds.corners() {
                bounds.add(at.transform_point3(corner));
            }
        }
        (rigged && !bounds.empty()).then(|| (bounds.center(), (bounds.hi.z - bounds.lo.z) * 0.5))
    }
}
