// aurora-local-patch: map-tilt-buildings-store
//! The surveys' boxes (survey.rs) of the regions seen, read for the world
//! map's side view. Reads only what this PC already holds, off the main
//! thread, and leaves the files' times alone: looking at the map is not a
//! visit.

use super::heights::{self, Cell, Kept, RegionHeights};
use super::survey::RegionSurvey;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

/// Boxes kept of a region, the biggest.
pub const MOST: usize = 64;
/// Regions read at once.
const BATCH: usize = 64;
/// The side of a survey's picture (m and pixels).
const SIDE: usize = 256;

/// A box standing on a region: its corners (m from the region's), its height
/// (m) and its roof's color.
#[derive(Clone, Copy)]
pub struct Building {
    pub x0: f32,
    pub y0: f32,
    pub x1: f32,
    pub y1: f32,
    pub height: f32,
    pub roof: [u8; 3],
}

/// The biggest boxes of a region's survey, on its land.
fn boxes(survey: &RegionSurvey, land: &RegionHeights) -> Vec<Building> {
    let Some(colors) = survey.colors() else { return Vec::new() };
    let mut boxes: Vec<Building> = survey
        .blocks(|x, y| land.between(x, y).max(land.water))
        .into_iter()
        .map(|b| {
            // (a block's corner and sides count 2 m)
            let (x0, y0) = ((b.x * 2) as f32, (b.y * 2) as f32);
            let (x1, y1) = (x0 + (b.w * 2) as f32, y0 + (b.h * 2) as f32);
            // the picture's color at its middle, north up
            let (x, y) = ((b.x * 2 + b.w).min(SIDE - 1), (b.y * 2 + b.h).min(SIDE - 1));
            let at = ((SIDE - 1 - y) * SIDE + x) * 3;
            let roof = colors.get(at..at + 3).map_or([128; 3], |c| [c[0], c[1], c[2]]);
            Building {
                x0,
                y0,
                x1,
                y1,
                height: (b.top - b.foot).max(0.0),
                roof,
            }
        })
        .collect();
    let volume = |b: &Building| (b.x1 - b.x0) * (b.y1 - b.y0) * b.height;
    boxes.sort_by(|a, b| volume(b).total_cmp(&volume(a)));
    boxes.truncate(MOST);
    boxes
}

type Read = Vec<(Cell, Vec<Building>)>;

pub struct MapBuildings {
    grid: String,
    dir: PathBuf,
    /// None while a region is being read.
    known: HashMap<Cell, Option<Arc<Vec<Building>>>>,
    wanted: Vec<Cell>,
    reading: bool,
    tx: crossbeam_channel::Sender<Read>,
    rx: crossbeam_channel::Receiver<Read>,
}

impl MapBuildings {
    pub fn new(grid: &str, dir: PathBuf) -> MapBuildings {
        let (tx, rx) = crossbeam_channel::unbounded();
        MapBuildings {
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

    /// The boxes of a region (none when nothing is kept of it), None until it
    /// has been read.
    pub fn get(&mut self, cell: Cell) -> Option<Arc<Vec<Building>>> {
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
            for (cell, boxes) in read {
                self.known.insert(cell, Some(Arc::new(boxes)));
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
                    // (a region forgotten is not read, even before its files are deleted)
                    let data = |extension| {
                        let file = heights::path(&dir, &grid, cell, extension);
                        (!heights::gone(&file)).then(|| crate::cache::read(file).ok()).flatten()
                    };
                    let handle = heights::handle(cell);
                    let survey = data(RegionSurvey::EXTENSION).and_then(|d| RegionSurvey::decode(&d, key, handle));
                    let boxes = survey.and_then(|survey| {
                        let land = data(RegionHeights::EXTENSION).and_then(|d| RegionHeights::decode(&d, key, handle))?;
                        Some(boxes(&survey, &land))
                    });
                    (cell, boxes.unwrap_or_default())
                })
                .collect();
            let _ = tx.send(read);
        });
    }
}
