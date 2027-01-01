//! Two launch variables for long automated runs (a soak: the same view for
//! minutes, to see what a frame costs over time):
//!
//! - `AURORA_FULLSCREEN=largest|<index>|<W>x<H>`: the window opens borderless
//!   full screen on that screen (the largest by its pixels, the one at this
//!   place in the system's list, or the first of this size), for the launch
//!   only: no setting is read or written. A capture's window otherwise opens
//!   at a fixed size wherever the system puts it, and what a frame costs
//!   depends on the pixels drawn.
//! - `AURORA_CAPTURE_EVERY_S=<seconds>[,<count>]`: with `AURORA_CAPTURE`, a
//!   picture more every so many seconds from the first frame, named
//!   `<name>-t<nn>.<ext>` (`AURORA_CAPTURE_FRAMES` counts frames, and a
//!   minute's frames change as the frame rate does). With a count and
//!   `AURORA_CAPTURE_EXIT`, the run ends after the last of them.
// aurora-local-patch: soak-tools-file

use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

/// The screen `AURORA_FULLSCREEN` asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Screen {
    Largest,
    Index(usize),
    Size(u32, u32),
}

fn parse_screen(text: &str) -> Option<Screen> {
    let text = text.trim();
    if text.eq_ignore_ascii_case("largest") {
        return Some(Screen::Largest);
    }
    if let Some((w, h)) = text.split_once(['x', 'X']) {
        let w = w.trim().parse::<u32>().ok().filter(|v| *v > 0)?;
        let h = h.trim().parse::<u32>().ok().filter(|v| *v > 0)?;
        return Some(Screen::Size(w, h));
    }
    text.parse::<usize>().ok().map(Screen::Index)
}

/// Which of the screens (their sizes in pixels, in the system's order) is
/// asked for; none when there is no such screen.
fn pick(sizes: &[(u32, u32)], want: Screen) -> Option<usize> {
    match want {
        Screen::Index(i) => (i < sizes.len()).then_some(i),
        Screen::Size(w, h) => sizes.iter().position(|s| *s == (w, h)),
        // (the first of the largest: `max_by_key` gives the last)
        Screen::Largest => {
            let most = sizes.iter().map(|(w, h)| u64::from(*w) * u64::from(*h)).max().filter(|a| *a > 0)?;
            sizes.iter().position(|(w, h)| u64::from(*w) * u64::from(*h) == most)
        }
    }
}

/// The full screen `AURORA_FULLSCREEN` asks for, among the system's
/// screens; none without the variable, or when it names no screen there is.
pub fn fullscreen(monitors: impl Iterator<Item = winit::monitor::MonitorHandle>) -> Option<winit::window::Fullscreen> {
    let asked = std::env::var("AURORA_FULLSCREEN").ok()?;
    let Some(want) = parse_screen(&asked) else {
        log::warn!("AURORA_FULLSCREEN: `{asked}` is not largest, an index or <W>x<H>");
        return None;
    };
    let monitors: Vec<_> = monitors.collect();
    let sizes: Vec<(u32, u32)> = monitors
        .iter()
        .map(|m| crate::screen_info::size(m).map_or((0, 0), |s| (s.width, s.height)))
        .collect();
    let Some(i) = pick(&sizes, want) else {
        log::warn!("AURORA_FULLSCREEN: no such screen among {sizes:?}");
        return None;
    };
    log::info!("AURORA_FULLSCREEN: screen {i} of {} ({}x{})", sizes.len(), sizes[i].0, sizes[i].1);
    crate::screen_info::borderless(monitors.get(i).cloned())
}

/// What `AURORA_CAPTURE_EVERY_S` asks for.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Every {
    secs: f32,
    count: Option<u32>,
}

fn parse_every(text: &str) -> Option<Every> {
    let mut parts = text.split(',').map(str::trim);
    let secs = parts
        .next()?
        .parse::<f32>()
        .ok()
        .filter(|s| s.is_finite() && *s >= 1.0)?
        .min(3600.0);
    let count = match parts.next() {
        Some(c) => Some(c.parse::<u32>().ok().filter(|c| *c > 0)?),
        None => None,
    };
    Some(Every { secs, count })
}

/// Whether the next timed picture is due `elapsed` seconds after the first
/// frame, `taken` of them asked for so far.
fn due(every: Every, elapsed: f32, taken: u32) -> bool {
    every.count.is_none_or(|c| taken < c) && elapsed >= every.secs * (taken + 1) as f32
}

/// The file of timed picture `n` (from 1), beside `base`.
fn file(base: &std::path::Path, n: u32) -> PathBuf {
    let stem = base.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
    let ext = base
        .extension()
        .map(|e| e.to_string_lossy().into_owned())
        .unwrap_or_else(|| "png".into());
    base.with_file_name(format!("{stem}-t{n:02}.{ext}"))
}

struct Timed {
    every: Every,
    base: PathBuf,
    start: Option<Instant>,
    taken: u32,
}

/// The timed pictures of this launch, read once: none without both
/// variables.
fn timed() -> &'static Mutex<Option<Timed>> {
    static TIMED: OnceLock<Mutex<Option<Timed>>> = OnceLock::new();
    TIMED.get_or_init(|| {
        let every = std::env::var("AURORA_CAPTURE_EVERY_S").ok().and_then(|v| parse_every(&v));
        let base = std::env::var_os("AURORA_CAPTURE").map(PathBuf::from);
        Mutex::new(every.zip(base).map(|(every, base)| Timed {
            every,
            base,
            start: None,
            taken: 0,
        }))
    })
}

/// One frame: when a timed picture is due and no other capture is, it is
/// added to the launch's captures at this frame (the earliest pending one is
/// taken first, app.rs).
pub fn capture_due(capture: &mut Option<(Vec<(u64, PathBuf)>, bool)>, frame: u64) {
    let Some((files, _)) = capture else { return };
    let Ok(mut guard) = timed().lock() else { return };
    let Some(t) = guard.as_mut() else { return };
    let start = *t.start.get_or_insert_with(Instant::now);
    if files.iter().any(|(at, _)| *at <= frame) || !due(t.every, start.elapsed().as_secs_f32(), t.taken) {
        return;
    }
    t.taken += 1;
    files.insert(0, (frame, file(&t.base, t.taken)));
}

/// Whether no timed picture is still to come: `AURORA_CAPTURE_EXIT` ends
/// the run after the last capture only then.
pub fn captures_over() -> bool {
    let Ok(guard) = timed().lock() else { return true };
    guard.as_ref().is_none_or(|t| t.every.count.is_some_and(|c| t.taken >= c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_screen_is_the_largest_an_index_or_a_size() {
        assert_eq!(parse_screen("largest"), Some(Screen::Largest));
        assert_eq!(parse_screen(" Largest "), Some(Screen::Largest));
        assert_eq!(parse_screen("1"), Some(Screen::Index(1)));
        assert_eq!(parse_screen("3840x2160"), Some(Screen::Size(3840, 2160)));
        assert_eq!(parse_screen("3840 X 2160"), Some(Screen::Size(3840, 2160)));
        assert_eq!(parse_screen("0x2160"), None);
        assert_eq!(parse_screen("big"), None);
        assert_eq!(parse_screen(""), None);
    }

    #[test]
    fn the_screen_asked_for_is_picked_among_those_there_are() {
        let sizes = [(1920, 1080), (3840, 2160), (2560, 1440), (3840, 2160)];
        assert_eq!(pick(&sizes, Screen::Largest), Some(1), "the first of the largest");
        assert_eq!(pick(&sizes, Screen::Index(2)), Some(2));
        assert_eq!(pick(&sizes, Screen::Index(4)), None);
        assert_eq!(pick(&sizes, Screen::Size(2560, 1440)), Some(2));
        assert_eq!(pick(&sizes, Screen::Size(800, 600)), None);
        assert_eq!(pick(&[], Screen::Largest), None);
        // a screen the system does not describe has no size: not the largest
        assert_eq!(pick(&[(0, 0)], Screen::Largest), None);
    }

    #[test]
    fn the_timed_pictures_have_a_period_and_perhaps_a_count() {
        assert_eq!(parse_every("60"), Some(Every { secs: 60.0, count: None }));
        assert_eq!(
            parse_every(" 60 , 10 "),
            Some(Every {
                secs: 60.0,
                count: Some(10)
            })
        );
        assert_eq!(parse_every("99999"), Some(Every { secs: 3600.0, count: None }));
        assert_eq!(parse_every("0.5"), None, "no faster than one a second");
        assert_eq!(parse_every("60,0"), None);
        assert_eq!(parse_every("60,many"), None);
        assert_eq!(parse_every("nan"), None);
        assert_eq!(parse_every(""), None);
    }

    #[test]
    fn a_timed_picture_is_due_once_each_period_up_to_the_count() {
        let every = Every {
            secs: 60.0,
            count: Some(2),
        };
        assert!(!due(every, 59.9, 0));
        assert!(due(every, 60.0, 0));
        assert!(!due(every, 119.0, 1), "the second a period after the first");
        assert!(due(every, 120.0, 1));
        assert!(!due(every, 500.0, 2), "no more than the count");
        assert!(due(Every { secs: 60.0, count: None }, 6000.0, 99));
    }

    #[test]
    fn the_timed_pictures_are_numbered_beside_the_capture() {
        let base = std::path::Path::new("out/shot.png");
        assert_eq!(file(base, 1), PathBuf::from("out/shot-t01.png"));
        assert_eq!(file(base, 12), PathBuf::from("out/shot-t12.png"));
        assert_eq!(file(std::path::Path::new("shot"), 3), PathBuf::from("shot-t03.png"));
    }
}
