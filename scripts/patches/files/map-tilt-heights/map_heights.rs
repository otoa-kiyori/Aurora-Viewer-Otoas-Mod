// aurora-local-patch: map-tilt-heights-store
//! The kept heights, read for the world map's side view. Reads only what
//! this PC already holds, and leaves the files' times alone: looking at the
//! map is not a visit.

use super::heights::{self, Cell, Kept, RegionHeights};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

/// Files read at once, off the main thread.
const BATCH: usize = 256;

type Read = Vec<(Cell, Option<RegionHeights>)>;

pub struct MapHeights {
    grid: String,
    dir: PathBuf,
    /// None while a region is being read; Some(None): nothing is kept.
    known: HashMap<Cell, Option<Option<Arc<RegionHeights>>>>,
    wanted: Vec<Cell>,
    reading: bool,
    tx: crossbeam_channel::Sender<Read>,
    rx: crossbeam_channel::Receiver<Read>,
}

impl MapHeights {
    pub fn new(grid: &str, dir: PathBuf) -> MapHeights {
        let (tx, rx) = crossbeam_channel::unbounded();
        MapHeights {
            grid: grid.to_owned(),
            dir,
            known: HashMap::new(),
            wanted: Vec::new(),
            reading: false,
            tx,
            rx,
        }
    }

    pub fn grid(&self) -> &str {
        &self.grid
    }

    /// What is kept of a region, None until it has been read.
    pub fn get(&mut self, cell: Cell) -> Option<Option<Arc<RegionHeights>>> {
        let wanted = &mut self.wanted;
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
                self.known.insert(cell, Some(kept.map(Arc::new)));
            }
        }
        if self.reading || self.wanted.is_empty() {
            return;
        }
        self.reading = true;
        let batch: Vec<Cell> = self.wanted.drain(..self.wanted.len().min(BATCH)).collect();
        let (grid, dir, tx) = (self.grid.clone(), self.dir.clone(), self.tx.clone());
        rayon::spawn(move || {
            let key = heights::grid_key(&grid);
            let read = batch
                .into_iter()
                .map(|cell| {
                    let file = heights::path(&dir, &grid, cell, RegionHeights::EXTENSION);
                    let data = crate::cache::read(file).ok();
                    (cell, data.and_then(|d| RegionHeights::decode(&d, key, heights::handle(cell))))
                })
                .collect();
            let _ = tx.send(read);
        });
    }
}
