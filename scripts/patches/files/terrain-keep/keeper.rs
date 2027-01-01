// aurora-local-patch: terrain-keep-module
//! The heights of the regions around kept with Far terrain on or off, and a
//! region whose land has only partly come merged into what was kept of it,
//! so that no file stays older than what was seen.
//!
//! Upstream keeps a region only while Far terrain is on and only once all of
//! its land has come. Same store (the cache's `terrain` folder), same file,
//! same rules on when a grid's name is sure.

use super::heights::{self, Cell, Queued, RegionHeights, SAMPLES, STEP, Store};
use super::{LOOK, STILL, unix_now};
use crate::world::World;
use crate::world::terrain::Heightmap;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// The points whose mean is a sample, around it (m), as `of_region`'s.
const AROUND: [(i32, i32); 5] = [(0, 0), (-3, 0), (3, 0), (0, -3), (0, 3)];

/// The land's revision of each region around, since when, and whether kept.
type Seen = HashMap<Cell, (u64, Instant, bool)>;

/// What keeps the land while no far land is drawn (drawn, it keeps with its
/// own store, which this would leave behind).
#[derive(Default)]
pub struct LandKeeper {
    store: Option<Store<RegionHeights>>,
    seen: Seen,
    looked: Option<Instant>,
}

impl LandKeeper {
    /// Once a frame while no far land is drawn, `grid` being sure.
    pub fn keep(&mut self, dir: impl FnOnce() -> PathBuf, grid: &str, world: &World) {
        let seen = &mut self.seen;
        let store = self.store.get_or_insert_with(|| {
            seen.clear();
            Store::new(Some(dir()))
        });
        if store.set_grid(grid) {
            self.seen.clear();
        }
        store.update();
        keep_land(store, &mut self.seen, &mut self.looked, world, Instant::now());
    }

    /// Far land is drawn, or the cache cleared: what was read here would be
    /// out of date after it.
    pub fn hand_over(&mut self) {
        self.store = None;
    }

    /// A region of `grid` forgotten (Saved regions › Forget).
    pub fn forget(&mut self, grid: &str, cell: Cell) {
        if let Some(store) = self.store.as_mut().filter(|s| s.on_grid(grid)) {
            store.forget(cell);
            self.seen.remove(&cell);
        }
    }
}

/// The land of the regions around, kept once it is still: all of it, or
/// what has come of it over the kept heights.
pub(super) fn keep_land(store: &mut Store<RegionHeights>, seen: &mut Seen, looked: &mut Option<Instant>, world: &World, now: Instant) {
    if looked.is_some_and(|t| now.duration_since(t) < LOOK) {
        return;
    }
    *looked = Some(now);
    for (handle, region) in &world.regions {
        let (x, y) = aurora_net::handle_to_origin(*handle);
        let cell = (x / 256, y / 256);
        let revision = region.terrain_revision;
        let entry = seen.entry(cell).or_insert((revision, now, false));
        if entry.0 != revision {
            *entry = (revision, now, false);
        }
        if entry.2 || now.duration_since(entry.1) < STILL {
            continue;
        }
        let Some(info) = &region.info else { continue };
        let land = &region.heightmap;
        if let Some(whole) = RegionHeights::of_region(land, info.water_height, unix_now()) {
            store.put(cell, whole);
        } else if (land.size_x, land.size_y) == (256, 256) {
            // (still being read: looked at again)
            let Some(kept) = store.get(cell) else { continue };
            if let Some(merged) = kept.and_then(|old| old.merged(land, info.water_height, unix_now())) {
                store.put(cell, merged);
            }
        }
        entry.2 = true;
    }
    seen.retain(|cell, _| {
        world
            .regions
            .contains_key(&aurora_net::origin_to_handle(cell.0 * 256, cell.1 * 256))
    });
}

/// Writes a kept `file` unless it already holds these heights: the small file
/// `beside` it holds their mark, so that telling reads nothing of the region
/// and a visit that changes nothing writes nothing. The writing itself, and
/// what stops it, is `heights::write_kept`'s. Whether it wrote.
pub(super) fn write_kept(file: &Path, beside: &Path, queued: Queued, data: &[u8], mark: Option<u64>) -> std::io::Result<bool> {
    let Some(mark) = mark.map(u64::to_le_bytes) else {
        return heights::write_kept(file, queued, data);
    };
    // (a file forgotten is written again, even before its deletion has run)
    if !heights::gone(file) && crate::cache::size(file).is_some() && crate::cache::read(beside).is_ok_and(|old| old == mark) {
        return Ok(false);
    }
    // the old mark goes first: it must never speak for newer heights
    match crate::cache::remove(beside) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e),
        _ => {}
    }
    if !heights::write_kept(file, queued, data)? {
        return Ok(false);
    }
    crate::cache::write(beside, &mark).map(|()| true)
}

impl RegionHeights {
    /// These heights with what has come of `land`: a sample takes the mean
    /// of those of its points that have come, or stays. None: nothing has.
    fn merged(&self, land: &Heightmap, water: f32, seen: u64) -> Option<RegionHeights> {
        let mut heights = Vec::with_capacity(SAMPLES * SAMPLES);
        let mut came = false;
        for j in 0..SAMPLES {
            for i in 0..SAMPLES {
                let (x, y) = (i as i32 * STEP as i32, j as i32 * STEP as i32);
                let (mut sum, mut n) = (0.0, 0u8);
                for (dx, dy) in AROUND {
                    let (px, py) = ((x + dx).clamp(0, 255) as u32, (y + dy).clamp(0, 255) as u32);
                    if let Some(h) = land.received_height(px, py) {
                        sum += h;
                        n += 1;
                    }
                }
                came |= n > 0;
                heights.push(if n > 0 { sum / f32::from(n) } else { self.at(i, j) });
            }
        }
        came.then(|| RegionHeights::new(&heights, water, seen)).flatten()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_heights_take_the_land_as_it_comes_and_keep_the_rest() {
        let kept = RegionHeights::new(&[10.0; SAMPLES * SAMPLES], 20.0, 1).expect("kept");
        let mut land = Heightmap::new(256, 256);
        assert!(kept.merged(&land, 20.0, 2).is_none(), "nothing has come");
        // the western half comes, raised
        for py in 0..16 {
            for px in 0..8 {
                land.apply_patch(px, py, 16, &[30.0; 256]);
            }
        }
        let half = kept.merged(&land, 20.0, 2).expect("half");
        assert!((half.at(4, 16) - 30.0).abs() < 0.01 && (half.at(28, 16) - 10.0).abs() < 0.01);
        // the sample on the edge: the mean of its points that have come
        assert!((half.at(16, 16) - 30.0).abs() < 0.01);
        for py in 0..16 {
            for px in 8..16 {
                land.apply_patch(px, py, 16, &[40.0; 256]);
            }
        }
        let whole = half.merged(&land, 20.0, 3).expect("whole");
        assert_eq!(Some(&whole), RegionHeights::of_region(&land, 20.0, 3).as_ref());

        // kept twice, the same heights are written once
        let dir = std::env::temp_dir().join(format!("aurora-keeper-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("folder");
        let (file, beside) = (dir.join("a.far"), dir.join("a.mark"));
        let keep = |data: &[u8], mark| write_kept(&file, &beside, heights::queue(&file), data, Some(mark)).expect("written");
        assert!(keep(b"seen at one", 7));
        assert!(!keep(b"seen at two", 7), "the same heights");
        assert!(keep(b"raised", 8));
        assert_eq!(crate::cache::read(&file).expect("kept"), b"raised");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
