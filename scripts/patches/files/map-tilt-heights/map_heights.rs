// aurora-local-patch: map-tilt-heights-store
//! The kept heights, read for the world map's side view. Reads only what
//! this PC already holds, and leaves the files' times alone: looking at the
//! map is not a visit.

use super::heights::{self, Cell, Kept, RegionHeights};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Files read at once, off the main thread.
const BATCH: usize = 256;

type Read = Vec<(Cell, Option<RegionHeights>)>;

pub struct MapHeights {
    grid: String,
    dir: PathBuf,
    /// None while a region is being read; Some(None): nothing is kept.
    known: HashMap<Cell, Option<Option<Arc<RegionHeights>>>>,
    wanted: Vec<Cell>,
    /// The regions found with nothing kept, and when: a visit may have kept
    /// them since.
    missed: HashMap<Cell, Instant>,
    reading: bool,
    tx: crossbeam_channel::Sender<Read>,
    rx: crossbeam_channel::Receiver<Read>,
}

impl MapHeights {
    /// How long a region with nothing kept stays so before it is read again.
    pub const AGAIN: Duration = Duration::from_secs(10);

    pub fn new(grid: &str, dir: PathBuf) -> MapHeights {
        let (tx, rx) = crossbeam_channel::unbounded();
        MapHeights {
            grid: grid.to_owned(),
            dir,
            known: HashMap::new(),
            wanted: Vec::new(),
            missed: HashMap::new(),
            reading: false,
            tx,
            rx,
        }
    }

    pub fn grid(&self) -> &str {
        &self.grid
    }

    /// Whether a read is running or waiting to.
    pub fn busy(&self) -> bool {
        self.reading || !self.wanted.is_empty()
    }

    /// Whether a region will be asked about again.
    pub fn has_misses(&self) -> bool {
        !self.missed.is_empty()
    }

    /// What is kept of a region, None until it has been read. One with
    /// nothing kept is read again `AGAIN` later if this session wrote it
    /// since, and says so meanwhile.
    pub fn get(&mut self, cell: Cell) -> Option<Option<Arc<RegionHeights>>> {
        let wanted = &mut self.wanted;
        // (taken out until that read is back: not asked twice)
        if self.missed.get(&cell).is_some_and(|at| at.elapsed() >= Self::AGAIN) {
            self.missed.remove(&cell);
            wanted.push(cell);
        }
        self.known
            .entry(cell)
            .or_insert_with(|| {
                wanted.push(cell);
                None
            })
            .clone()
    }

    /// What has been read, and the next batch sent. Once a frame.
    pub fn update(&mut self) {
        while let Ok(read) = self.rx.try_recv() {
            self.reading = false;
            for (cell, kept) in read {
                if kept.is_none() {
                    self.missed.insert(cell, Instant::now());
                }
                self.known.insert(cell, Some(kept.map(Arc::new)));
            }
        }
        if self.reading || self.wanted.is_empty() {
            return;
        }
        self.reading = true;
        // (one already found with nothing kept: looked for on the disk only
        // once something was written of it)
        let batch: Vec<(Cell, bool)> = (self.wanted.drain(..self.wanted.len().min(BATCH)))
            .map(|cell| (cell, matches!(self.known.get(&cell), Some(Some(None)))))
            .collect();
        let (grid, dir, tx) = (self.grid.clone(), self.dir.clone(), self.tx.clone());
        rayon::spawn(move || {
            let key = heights::grid_key(&grid);
            let read = batch
                .into_iter()
                .map(|(cell, missed)| {
                    let file = heights::path(&dir, &grid, cell, RegionHeights::EXTENSION);
                    let there = !heights::gone(&file) && (!missed || heights::written(&file));
                    let data = there.then(|| crate::cache::read(file).ok()).flatten();
                    (cell, data.and_then(|d| RegionHeights::decode(&d, key, heights::handle(cell))))
                })
                .collect();
            let _ = tx.send(read);
        });
    }
}
