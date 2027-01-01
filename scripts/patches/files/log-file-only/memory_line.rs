//! The `memory:` line of the log: the process's memory and what the viewer
//! counts of it, once a minute (local patch set).
// aurora-local-patch: log-file-only-memory
//!
//! It tells a large scene from a leak: whether the memory comes back down
//! after a crowded place, and which part stayed. Every figure is one the
//! viewer keeps already (the crash report's state, the resource monitor,
//! AURORA_PROFILE's `memory summary`); nothing is counted for it. Numbers
//! only: no id, no name, no place.

use std::fmt::Write as _;
use std::sync::Mutex;

use super::*;

const EVERY: Duration = Duration::from_secs(60);

/// When the last line was written.
static WRITTEN: Mutex<Option<Instant>> = Mutex::new(None);

impl App {
    /// From `crash_state`, every two seconds: one small file of `/proc` read
    /// when a minute has passed, no wait on the graphics card.
    pub(super) fn memory_line(&self, renderer: &aurora_render::Renderer, now: Instant) {
        {
            let Ok(mut written) = WRITTEN.lock() else { return };
            if written.is_some_and(|at| now.saturating_duration_since(at) < EVERY) {
                return;
            }
            *written = Some(now);
        }
        let Ok(status) = std::fs::read_to_string("/proc/self/status") else {
            return;
        };
        let Some(process) = crate::sys_probe::proc_text::parse_status(&status) else {
            return;
        };
        let mb = |bytes: u64| bytes >> 20;
        // (the rest of the resident memory is mapped files and shared memory)
        let mut line = format!(
            "memory: resident_mb={} peak_mb={} anon_mb={} file_mb={} swap_mb={}",
            mb(process.rss),
            mb(process.peak_rss),
            mb(process.anon),
            mb(process.rss.saturating_sub(process.anon)),
            mb(process.swap),
        );
        // (the sampler's last reading)
        if let Some(video) = renderer.video_memory.read(&renderer.device) {
            let _ = write!(line, " | video_mb={} allocated_mb={}", mb(video.usage), mb(video.allocated));
        }
        let drawn = &self.last_render;
        let _ = write!(
            line,
            " | textures={} texture_mb={} pages_mb={} geometry_mb={} geometry_used_mb={}",
            drawn.textures,
            mb(drawn.texture_bytes),
            mb(drawn.texture_page_bytes),
            mb(drawn.geometry_bytes),
            mb(drawn.geometry_used),
        );
        if let Some(held) = self.scene.meshes.held_counted() {
            let _ = write!(
                line,
                " | mesh_files={} mesh_files_mb={} unused_mb={}",
                held.meshes,
                held.bytes >> 20,
                held.unused >> 20
            );
        }
        let _ = write!(
            line,
            " | objects={} avatars={} regions={}",
            self.world.objects.len(),
            self.scene.stats.avatars.total,
            self.world.regions.len()
        );
        log::info!("{line}");
    }
}
