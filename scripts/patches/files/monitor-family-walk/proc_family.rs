//! The families of the processes the resource monitor watches (the media
//! plugins), read on Linux without looking at any other process (local
//! patch set).
// aurora-local-patch: monitor-family-walk-module
//!
//! The monitor needs each watched process with everything it started. The
//! list of all the machine's processes with their parents gives that, but
//! it means reading the `stat` of every process, twice a second: a look at
//! each program the user runs, and where those are confined each look is
//! a ptrace check their profile refuses and the system's audit log
//! records (40 lines a second with one browser open).
//!
//! The kernel tells a process's children directly, in
//! `/proc/<pid>/task/<tid>/children` (one file for each of its threads: a
//! child belongs to the thread that started it). [`Family::trees`] follows
//! those from the watched processes down and touches nothing else. The
//! result is the one the full list gave: the same processes, the parent
//! before its children.
//!
//! Two things the kernel leaves open are covered here:
//! - it may skip a child in one reading while another child ends (its
//!   documentation says so): a process of the last answer that is missing
//!   stays when its own `stat` still names a parent in the family, so its
//!   load does not drop out for a sample;
//! - a kernel built without these files (CONFIG_PROC_CHILDREN), or a
//!   system that does not let them be read: the full list is then read as
//!   before, but once every [`RESCAN`] at most instead of twice a second,
//!   and between two readings only the family's own `stat` files are
//!   looked at. A process started meanwhile is counted from the next
//!   reading on.

use super::{descendants, proc_text};
use std::collections::HashMap;
use std::path::Path;
use std::time::{Duration, Instant};

/// Most processes followed in one family (the bound of [`descendants`]).
const MOST: usize = 256;

/// How often the whole process list is read where the kernel does not tell
/// a process's children.
pub const RESCAN: Duration = Duration::from_secs(30);

/// What the last answer was, to carry over what one reading misses.
#[derive(Default)]
pub struct Family {
    last: HashMap<u32, Vec<u32>>,
    /// When the whole process list was last read (the fallback).
    scanned: Option<Instant>,
    /// The fallback's log line was written.
    told: bool,
}

impl Family {
    /// Each of `roots` that still runs, with every process it started
    /// (directly or not), itself first; `proc` is `/proc`.
    pub fn trees(&mut self, proc: &Path, roots: &[u32], now: Instant) -> HashMap<u32, Vec<u32>> {
        let running: Vec<u32> = roots.iter().copied().filter(|&root| parent(proc, root).is_some()).collect();
        let out: HashMap<u32, Vec<u32>> = if running.iter().all(|&root| tells_children(proc, root)) {
            let before = |root: &u32| self.last.get(root).map_or(&[][..], Vec::as_slice);
            running.iter().map(|&root| (root, walk(proc, root, before(&root)))).collect()
        } else {
            if self.scanned.is_none_or(|at| now.saturating_duration_since(at) >= RESCAN) {
                self.scanned = Some(now);
                if !self.told {
                    self.told = true;
                    log::info!(
                        "resource monitor: the system does not tell a process's children; the process list is read every {} s instead",
                        RESCAN.as_secs()
                    );
                }
                self.last = descendants(&running, &scan(proc));
            }
            // a root watched since the last reading stands alone until the next
            let known = |root: u32| self.last.get(&root).map_or_else(|| vec![root], |tree| still(proc, tree));
            running.iter().map(|&root| (root, known(root))).collect()
        };
        self.last = out.clone();
        out
    }
}

/// The parent of `pid`, None once it has ended.
fn parent(proc: &Path, pid: u32) -> Option<u32> {
    let text = std::fs::read_to_string(proc.join(pid.to_string()).join("stat")).ok()?;
    proc_text::parse_stat(&text).map(|stat| stat.ppid)
}

/// Whether the kernel tells the children of `pid`: its first thread (the
/// one with the process's own id, there as long as the process is) has
/// the file and it can be read.
fn tells_children(proc: &Path, pid: u32) -> bool {
    let id = pid.to_string();
    std::fs::read(proc.join(&id).join("task").join(&id).join("children")).is_ok()
}

/// The processes the threads of `pid` started, lowest id first (none once
/// it has ended).
fn children(proc: &Path, pid: u32) -> Vec<u32> {
    let Ok(threads) = std::fs::read_dir(proc.join(pid.to_string()).join("task")) else {
        return Vec::new();
    };
    let mut out: Vec<u32> = threads
        .flatten()
        // (a thread that ended since the listing has no file left: nothing of its own to add)
        .filter_map(|thread| std::fs::read_to_string(thread.path().join("children")).ok())
        .flat_map(|text| {
            text.split_ascii_whitespace()
                .filter_map(|pid| pid.parse().ok())
                .collect::<Vec<u32>>()
        })
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// `root` and its descendants, the parent before its children. `before`
/// is the last answer for this root.
fn walk(proc: &Path, root: u32, before: &[u32]) -> Vec<u32> {
    let mut tree = vec![root];
    let mut next = 0;
    loop {
        while next < tree.len() && tree.len() < MOST {
            for pid in children(proc, tree[next]) {
                if !tree.contains(&pid) {
                    tree.push(pid);
                }
            }
            next += 1;
        }
        // The kernel may skip a child in a reading taken while another
        // one ends: what the last answer had and this one lacks stays if
        // its own stat still names a parent in the tree (an ended process
        // has none; an unrelated one that took its id has another parent).
        let skipped = before
            .iter()
            .copied()
            .find(|pid| !tree.contains(pid) && parent(proc, *pid).is_some_and(|p| tree.contains(&p)));
        match skipped {
            Some(pid) if tree.len() < MOST => tree.push(pid),
            _ => return tree,
        }
    }
}

/// (pid, parent pid) of every process, lowest id first as `/proc` lists
/// them: the whole list, for the fallback.
fn scan(proc: &Path) -> Vec<(u32, u32)> {
    let Ok(dir) = std::fs::read_dir(proc) else {
        return Vec::new();
    };
    let mut out: Vec<(u32, u32)> = dir
        .flatten()
        .filter_map(|e| e.file_name().to_str().and_then(|n| n.parse::<u32>().ok()))
        .filter_map(|pid| Some((pid, parent(proc, pid)?)))
        .collect();
    out.sort_unstable();
    out
}

/// What is left of a tree read earlier: its root, and the members whose
/// parent is still in it.
fn still(proc: &Path, tree: &[u32]) -> Vec<u32> {
    let mut out: Vec<u32> = tree.first().copied().into_iter().collect();
    for &pid in tree.iter().skip(1) {
        if parent(proc, pid).is_some_and(|p| out.contains(&p)) {
            out.push(pid);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A `/proc` made of files, with what the walk reads of the real one.
    struct FakeProc(PathBuf);

    impl FakeProc {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("aurora-proc-family-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("folder");
            // what a real /proc also holds beside the processes
            std::fs::write(dir.join("meminfo"), "MemTotal: 1 kB\n").expect("file");
            Self(dir)
        }

        /// A process: its parent, and each of its threads with the children
        /// the kernel lists under it (None: a kernel without the file).
        fn process(&self, pid: u32, parent: u32, threads: &[(u32, Option<&str>)]) {
            let dir = self.0.join(pid.to_string());
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).expect("folder");
            let stat = format!(
                "{pid} (fake (one) {pid}) S {parent} {pid} {pid} 0 -1 4194368 120 0 0 0 731 52 0 0 20 0 1 0 9001 10485760 2560 \
                 18446744073709551615 1 1 0 0 0 0 0 4096 0 0 0 0 -1 7 0 0 0 0 0\n"
            );
            std::fs::write(dir.join("stat"), stat).expect("file");
            for (tid, children) in threads {
                let task = dir.join("task").join(tid.to_string());
                std::fs::create_dir_all(&task).expect("folder");
                if let Some(children) = children {
                    std::fs::write(task.join("children"), children).expect("file");
                }
            }
        }

        fn end(&self, pid: u32) {
            std::fs::remove_dir_all(self.0.join(pid.to_string())).expect("removed");
        }

        /// The answer the monitor took before: the whole list, then its
        /// descendants.
        fn by_the_whole_list(&self, roots: &[u32]) -> HashMap<u32, Vec<u32>> {
            descendants(roots, &scan(&self.0))
        }
    }

    impl Drop for FakeProc {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    /// Two plugins among other programs: 100 (two threads, a child under
    /// each, a grandchild) and 500 (alone).
    fn machine(proc: &FakeProc) {
        proc.process(1, 0, &[(1, Some("2 100 500 900"))]);
        proc.process(2, 1, &[(2, Some(""))]);
        proc.process(900, 1, &[(900, Some("901"))]);
        proc.process(901, 900, &[(901, Some(""))]);
        proc.process(100, 1, &[(100, Some("200 201 ")), (101, Some("202\n"))]);
        proc.process(200, 100, &[(200, Some("300")), (205, Some(""))]);
        proc.process(201, 100, &[(201, Some(""))]);
        proc.process(202, 100, &[(202, Some(""))]);
        proc.process(300, 200, &[(300, Some(""))]);
        proc.process(500, 1, &[(500, Some(""))]);
    }

    #[test]
    fn the_families_are_those_of_the_whole_list() {
        let proc = FakeProc::new("same");
        machine(&proc);
        let mut family = Family::default();
        let now = Instant::now();
        let trees = family.trees(&proc.0, &[100, 500, 777], now);
        assert_eq!(trees.get(&100), Some(&vec![100, 200, 201, 202, 300]));
        assert_eq!(trees.get(&500), Some(&vec![500]));
        assert!(!trees.contains_key(&777), "a watched process that has ended is not listed");
        assert_eq!(
            trees,
            proc.by_the_whole_list(&[100, 500, 777]),
            "the answer of the list of every process"
        );
        assert!(family.scanned.is_none(), "the whole list was not read");
        // the same at the next sample, and after a process started and one ended
        proc.process(300, 200, &[(300, Some("301"))]);
        proc.process(301, 300, &[(301, Some(""))]);
        proc.process(100, 1, &[(100, Some("200 201")), (101, Some(""))]);
        proc.end(202);
        let trees = family.trees(&proc.0, &[100, 500], now + Duration::from_millis(500));
        assert_eq!(trees.get(&100), Some(&vec![100, 200, 201, 300, 301]));
        assert_eq!(trees, proc.by_the_whole_list(&[100, 500]));
    }

    /// Only the family is looked at: a process outside it is not found by
    /// its `stat`, whatever that says, and one whose folder cannot even be
    /// read does not matter.
    #[test]
    fn no_other_process_is_looked_at() {
        let proc = FakeProc::new("others");
        machine(&proc);
        // its stat names the plugin as its parent, but the plugin's threads
        // do not list it: only a reader of every stat finds it
        proc.process(950, 100, &[(950, Some("951"))]);
        proc.process(951, 950, &[(951, Some(""))]);
        let mut family = Family::default();
        let trees = family.trees(&proc.0, &[100], Instant::now());
        assert_eq!(trees.get(&100), Some(&vec![100, 200, 201, 202, 300]));
        assert!(proc.by_the_whole_list(&[100])[&100].contains(&950), "the whole list reads it");
        assert!(family.scanned.is_none());
    }

    /// A child the kernel skips in one reading stays while its own stat
    /// names a parent in the family; an ended one goes, and so does one
    /// whose id another program took.
    #[test]
    fn a_child_skipped_in_one_reading_stays() {
        let proc = FakeProc::new("skipped");
        machine(&proc);
        let mut family = Family::default();
        let now = Instant::now();
        assert_eq!(family.trees(&proc.0, &[100], now)[&100], [100, 200, 201, 202, 300]);
        // 200 (and with it 300, only reached through it) and 202 are skipped
        proc.process(100, 1, &[(100, Some("201")), (101, Some(""))]);
        let later = family.trees(&proc.0, &[100], now + Duration::from_millis(500));
        let mut sorted = later[&100].clone();
        sorted.sort_unstable();
        assert_eq!(sorted, [100, 200, 201, 202, 300]);
        assert_eq!(later[&100][0], 100, "itself first");
        // 202 has ended; 200's id now belongs to a child of another program
        proc.end(202);
        proc.process(200, 900, &[(200, Some(""))]);
        let last = family.trees(&proc.0, &[100], now + Duration::from_secs(1));
        assert_eq!(
            last[&100],
            [100, 201],
            "300 went with its parent: nothing in the family leads to it"
        );
    }

    /// Without the kernel's `children` files the whole list is read, once
    /// every RESCAN; between two readings only the family is looked at.
    #[test]
    fn without_children_files_the_whole_list_is_read_rarely() {
        let proc = FakeProc::new("fallback");
        proc.process(1, 0, &[(1, None)]);
        proc.process(100, 1, &[(100, None), (101, None)]);
        proc.process(200, 100, &[(200, None)]);
        proc.process(300, 200, &[(300, None)]);
        proc.process(500, 1, &[(500, None)]);
        let mut family = Family::default();
        let t0 = Instant::now();
        let first = family.trees(&proc.0, &[100], t0);
        assert_eq!(first, proc.by_the_whole_list(&[100]));
        assert_eq!(first[&100], [100, 200, 300]);
        assert_eq!(family.scanned, Some(t0));
        // a process starts, one ends, a plugin is watched from now on
        proc.process(201, 100, &[(201, None)]);
        proc.end(300);
        let soon = family.trees(&proc.0, &[100, 500], t0 + RESCAN - Duration::from_secs(1));
        assert_eq!(
            soon[&100],
            [100, 200],
            "the ended one is gone, the new one waits for the next reading"
        );
        assert_eq!(soon[&500], [500]);
        assert_eq!(family.scanned, Some(t0), "no second reading yet");
        let after = family.trees(&proc.0, &[100, 500], t0 + RESCAN);
        assert_eq!(after, proc.by_the_whole_list(&[100, 500]));
        assert_eq!(after[&100], [100, 200, 201]);
        assert_eq!(family.scanned, Some(t0 + RESCAN));
    }

    /// Past its bound a family is not followed further down, as before.
    #[test]
    fn a_family_is_bounded() {
        let proc = FakeProc::new("bound");
        let many: Vec<String> = (1000..1400u32).map(|pid| pid.to_string()).collect();
        proc.process(100, 1, &[(100, Some(&many.join(" ")))]);
        for pid in 1001..1400 {
            proc.process(pid, 100, &[(pid, Some(""))]);
        }
        proc.process(1000, 100, &[(1000, Some("2000"))]);
        proc.process(2000, 1000, &[(2000, Some(""))]);
        let mut family = Family::default();
        let trees = family.trees(&proc.0, &[100], Instant::now());
        assert!(trees[&100].len() > MOST && !trees[&100].contains(&2000));
        assert_eq!(trees, proc.by_the_whole_list(&[100]));
    }
}
