// aurora-local-patch: mesh-unused-bytes-module
//! The bytes of the meshes nothing uses any more are let go. Without this,
//! every mesh asset downloaded or read stayed in memory until exit, and a
//! session with many teleports ran the system out of memory.
//!
//! The pass that adds up what the meshes hold (`count_held`) dates each
//! unused mesh. Once the unused bytes pass the limit, those unused longest,
//! and for at least [`GRACE`], are freed down to three quarters of it, a step
//! a second, dropped on the trash thread. Only the bytes go: the header and
//! the skin stay: the mesh rests in the disk cache as upstream's `rest` has
//! it (`idle.rs`, which does the same past a much higher limit), so wanted
//! again it is read back (downloaded if no longer there). A mesh with a
//! geometry on the graphics card is in the scene, hence in use.
//!
//! The reference viewers were not followed here: their mesh repository keeps
//! headers and drops unused data by rules of its own, and this store is this
//! viewer's own.

use std::collections::VecDeque;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use uuid::Uuid;

use super::super::jobs::Jobs;
use super::{MeshEntry, MeshStreamer, Stage};

/// Unused bytes stay at least this long: a teleport back or a turn of the
/// camera costs nothing.
const GRACE: Duration = Duration::from_secs(180);
/// The limit of unused bytes, in MB (`AURORA_MESH_UNUSED_MB`).
const LIMIT_MB: usize = 512;
/// At most about this much is freed per step.
const STEP_BYTES: usize = 64 << 20;
const STEP_EVERY: Duration = Duration::from_secs(1);
const LOG_EVERY: Duration = Duration::from_secs(30);

/// The limit of unused bytes, and the mark they are freed down to.
fn marks() -> (usize, usize) {
    static LIMIT: OnceLock<usize> = OnceLock::new();
    let limit = *LIMIT.get_or_init(|| {
        let set = std::env::var("AURORA_MESH_UNUSED_MB").ok();
        let mb = set.and_then(|mb| mb.trim().parse().ok()).unwrap_or(LIMIT_MB);
        mb.saturating_mul(1 << 20)
    });
    (limit, limit / 4 * 3)
}

#[derive(Clone, Copy)]
struct Candidate {
    since: Instant,
    id: Uuid,
    bytes: usize,
}

#[derive(Default)]
pub(super) struct Release {
    /// The unused meshes the pass under way found.
    found: Vec<Candidate>,
    /// Those to free, the longest unused first.
    queue: VecDeque<Candidate>,
    /// The unused bytes of the last whole pass, less those freed since.
    unused: usize,
    stepped: Option<Instant>,
    logged: Option<Instant>,
    /// Meshes and bytes freed since the last log line.
    freed: (usize, usize),
}

impl Release {
    /// The pass came to a mesh that holds `bytes`.
    pub(super) fn seen(&mut self, id: Uuid, e: &mut MeshEntry, unused: bool, bytes: usize, now: Instant) {
        if !unused {
            e.unused_since = None;
            return;
        }
        let since = *e.unused_since.get_or_insert(now);
        if e.releasable() {
            self.found.push(Candidate { since, id, bytes });
        }
    }

    /// The pass is whole: `unused` bytes in all.
    pub(super) fn pass_done(&mut self, unused: usize, now: Instant) {
        let found = std::mem::take(&mut self.found);
        self.queue = choose(found, unused, marks(), now);
        self.unused = unused;
    }
}

/// What to free of `candidates` when `unused` bytes pass `limit`: the longest
/// unused first, none younger than the grace, until no more than `low` are
/// left.
fn choose(mut candidates: Vec<Candidate>, mut unused: usize, (limit, low): (usize, usize), now: Instant) -> VecDeque<Candidate> {
    if unused <= limit {
        return VecDeque::new();
    }
    candidates.retain(|c| now.saturating_duration_since(c.since) >= GRACE);
    candidates.sort_unstable_by_key(|c| c.since);
    candidates
        .into_iter()
        .take_while(|c| {
            let more = unused > low;
            unused = unused.saturating_sub(c.bytes);
            more
        })
        .collect()
}

impl MeshEntry {
    /// Its bytes can go: nothing uses it, nothing is left to write to the
    /// disk cache, and no retry counts on what is held.
    fn releasable(&self) -> bool {
        self.unused()
            && self.stage == Stage::Known
            && self.retry_at.is_none()
            && !self.save_pending
            && self.save_after.is_none()
            && self.saving.strong_count() == 0
    }
}

impl MeshStreamer {
    /// A step of the freeing, once a second while there is something to do.
    pub(super) fn release_unused(&mut self, jobs: &Jobs, now: Instant) {
        let release = &mut self.release;
        if (release.queue.is_empty() && release.freed.0 == 0)
            || release.stepped.is_some_and(|at| now.saturating_duration_since(at) < STEP_EVERY)
        {
            return;
        }
        release.stepped = Some(now);
        let mut dropped = Vec::new();
        let mut step = 0;
        while step < STEP_BYTES
            && let Some(c) = release.queue.pop_front()
        {
            // (wanted since the pass: its date is gone)
            let Some(e) = self
                .entries
                .get_mut(&c.id)
                .filter(|e| e.unused_since == Some(c.since) && e.releasable())
            else {
                continue;
            };
            // (upstream's: the mesh rests in the disk cache; None: it may not)
            let Some(bytes) = e.rest() else {
                continue;
            };
            e.unused_since = None;
            let held = bytes.held();
            step += held;
            release.freed.0 += 1;
            release.freed.1 += held;
            release.unused = release.unused.saturating_sub(held);
            dropped.push(bytes);
        }
        if !dropped.is_empty() {
            jobs.discard(dropped);
        }
        if release.freed.0 > 0 && release.logged.is_none_or(|at| now.saturating_duration_since(at) >= LOG_EVERY) {
            log::info!(
                "mesh memory: {} unused meshes freed ({:.1} MB) since the last line, {:.1} MB unused kept",
                release.freed.0,
                release.freed.1 as f64 / f64::from(1 << 20),
                release.unused as f64 / f64::from(1 << 20)
            );
            release.freed = (0, 0);
            release.logged = Some(now);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_longest_unused_past_the_grace_go_down_to_the_lower_mark() {
        let now = Instant::now() + Duration::from_secs(1000);
        let of = |n: u128, age: u64| Candidate {
            since: now - Duration::from_secs(age),
            id: Uuid::from_u128(n),
            bytes: 100,
        };
        let found = vec![of(1, 200), of(2, 900), of(3, 400), of(4, 10)];
        let chosen = |marks| -> Vec<u128> { choose(found.clone(), 600, marks, now).iter().map(|c| c.id.as_u128()).collect() };
        assert_eq!(chosen((500, 400)), [2, 3], "the oldest first, down to the lower mark");
        assert_eq!(chosen((500, 0)), [2, 3, 1], "one still in its grace stays");
        assert!(chosen((600, 400)).is_empty(), "nothing under the limit");
    }
}
