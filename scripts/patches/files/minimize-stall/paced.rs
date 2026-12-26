//! The present gate's windowing side, shared with frame generation's pacing
//! thread (local patch set, on upstream's gate of #7008). The render thread's
//! own presents and the pacing thread's never run at once: the lock covers
//! the switch between them.

// aurora-local-patch: minimize-stall-gate-paced

use super::{Gate, PresentGate, WAIT, applies};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

thread_local! {
    /// The present just made on this thread was refused by the driver.
    static REFUSED: Cell<bool> = const { Cell::new(false) };
}

/// The driver refused the present being made: no commit answers its tag.
pub(crate) fn present_refused() {
    REFUSED.set(true);
}

struct Inner {
    side: Box<dyn PresentGate>,
    /// The last tag is the pacing thread's.
    tagged: bool,
}

/// The windowing side, as both users hold it.
#[derive(Clone)]
pub(crate) struct Paced {
    inner: Arc<Mutex<Inner>>,
    /// The pacing thread skipped its last frame: the window is not shown.
    skipping: Arc<AtomicBool>,
}

impl Paced {
    pub(super) fn new(side: Box<dyn PresentGate>) -> Paced {
        Paced {
            inner: Arc::new(Mutex::new(Inner { side, tagged: false })),
            skipping: Arc::new(AtomicBool::new(false)),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Lets go of the pacing thread's tag, if it is the last one.
    fn untag(&self) {
        let mut inner = self.lock();
        if inner.tagged {
            inner.tagged = false;
            inner.side.forget();
        }
        self.skipping.store(false, Ordering::Relaxed);
    }

    /// Whether the render thread's present waits for the pacing thread's
    /// tag: only where the gate applies; a present that goes without one
    /// lets it go.
    pub(super) fn carried(&self, applies: bool) -> bool {
        if !applies {
            self.untag();
        }
        self.lock().tagged
    }
}

// (the render thread's own presents, through `Gate`)
impl PresentGate for Paced {
    fn tag(&mut self) {
        let mut inner = self.lock();
        inner.tagged = false;
        self.skipping.store(false, Ordering::Relaxed);
        inner.side.tag();
    }

    fn shown(&mut self, wait: Duration) -> bool {
        self.lock().side.shown(wait)
    }

    fn forget(&mut self) {
        let mut inner = self.lock();
        inner.tagged = false;
        self.skipping.store(false, Ordering::Relaxed);
        inner.side.forget();
    }
}

/// One present of the pacing thread: in Fifo with a windowing side, made only
/// once the window showed the last one, waited for at most [`WAIT`] before
/// anything is acquired. `present` is None when nothing went to the window.
pub(crate) fn gated<T>(gate: Option<&Paced>, mode: wgpu::PresentMode, present: impl FnOnce() -> Option<T>) -> Option<T> {
    let Some(gate) = gate else {
        return present();
    };
    if !applies(true, mode) {
        gate.untag();
        return present();
    }
    let shown = gate.lock().side.shown(WAIT);
    gate.skipping.store(!shown, Ordering::Relaxed);
    if !shown {
        return None;
    }
    {
        let mut inner = gate.lock();
        inner.side.tag();
        inner.tagged = true;
    }
    REFUSED.set(false);
    let presented = present();
    // (nothing went to the window: no commit answers the tag)
    if presented.is_none() || REFUSED.replace(false) {
        gate.untag();
    }
    presented
}

impl<I> Gate<I> {
    /// The side frame generation's pacing thread presents through.
    pub(crate) fn pacer(&self) -> Option<Paced> {
        self.paced.clone()
    }

    /// Whether the pacing thread skips its frames: the window is not shown.
    pub(crate) fn pacer_skips(&self) -> bool {
        self.paced.as_ref().is_some_and(|p| p.skipping.load(Ordering::Relaxed))
    }

    /// A frame handed to the pacing thread, which presents through the gate
    /// itself: the render thread presented nothing, and forgets no tag.
    pub(crate) fn handed_over(&mut self) {
        self.armed = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;
    use wgpu::PresentMode::Fifo;

    /// A windowing side that records its tags.
    #[derive(Clone, Default)]
    struct Fake {
        asked: Arc<AtomicBool>,
        shown: Arc<AtomicBool>,
        tags: Arc<AtomicU32>,
    }

    impl PresentGate for Fake {
        fn tag(&mut self) {
            self.tags.fetch_add(1, Ordering::Relaxed);
            self.asked.store(true, Ordering::Relaxed);
            self.shown.store(false, Ordering::Relaxed);
        }
        fn shown(&mut self, _: Duration) -> bool {
            !self.asked.load(Ordering::Relaxed) || self.shown.load(Ordering::Relaxed)
        }
        fn forget(&mut self) {
            self.asked.store(false, Ordering::Relaxed);
        }
    }

    #[test]
    fn the_pacing_thread_presents_only_once_the_last_was_shown() {
        let fake = Fake::default();
        let mut gate = Gate::<u32>::default();
        gate.install(Box::new(fake.clone()));
        let pacer = gate.pacer();
        assert_eq!(gated(pacer.as_ref(), Fifo, || Some(1)), Some(1));
        assert_eq!(gated(pacer.as_ref(), Fifo, || -> Option<u32> { panic!("not shown") }), None);
        assert!(gate.pacer_skips());
        fake.shown.store(true, Ordering::Relaxed);
        // a present the driver refuses leaves no tag to wait for
        let refused = || {
            present_refused();
            Some(2)
        };
        assert_eq!(gated(pacer.as_ref(), Fifo, refused), Some(2));
        assert!(!gate.pacer_skips());
        assert_eq!(gated(pacer.as_ref(), Fifo, || Some(3)), Some(3));
        assert_eq!(fake.tags.load(Ordering::Relaxed), 3);
    }

    /// Frame generation stopping on a hidden window: the render thread's
    /// first present is held for the pacing thread's last tag, never left
    /// to the driver, and goes once that was answered.
    #[test]
    fn the_first_present_after_the_pacing_thread_waits_for_its_tag() {
        let fake = Fake::default();
        let mut gate = Gate::<u32>::default();
        gate.install(Box::new(fake.clone()));
        assert_eq!(gated(gate.pacer().as_ref(), Fifo, || Some(1)), Some(1));
        gate.handed_over();
        assert_eq!(gate.present(Fifo, 2), None);
        assert_eq!(gate.take_kept(false, || ()), None);
        fake.shown.store(true, Ordering::Relaxed);
        assert_eq!(gate.take_kept(false, || panic!("shown")), Some(2));
        assert_eq!(gate.present(Fifo, 2), Some(2));
        assert!(!gate.holds());
    }
}
