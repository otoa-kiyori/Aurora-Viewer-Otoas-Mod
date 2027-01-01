// aurora-local-patch: speaker-faces-drawn
//! For the speaker faces (app/speaker_faces.rs): whether the world draws an
//! avatar in full.

use aurora_render::gpu_cull::avatar_state;

use super::Scene;

impl Scene {
    /// Drawn in full: not an impostor, not too complex, not still loading.
    pub(crate) fn speaker_faces_drawn(&self, idx: usize) -> bool {
        self.gpu
            .get(idx)
            .is_some_and(|a| a.cull_state & avatar_state::FULL != 0 && a.cull_state & avatar_state::TOO_COMPLEX == 0)
            && !self.loading.blocks(idx, self.hide_loading)
    }
}
