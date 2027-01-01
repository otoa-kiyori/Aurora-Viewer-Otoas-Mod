// aurora-local-patch: present-own-queue-module
//! The window's frames shown by a thread and a queue of their own, where the
//! driver holds a present until the GPU has drawn the frame.
//!
//! On Wayland, NVIDIA's driver before 560 does not return from
//! `vkQueuePresentKHR` while the GPU still draws the frame presented, in Fifo
//! and in Mailbox. Measured with 555.58.02 in 20 settings, the call took the
//! GPU's time for the frame and 0.3 to 1 ms more, each time. The render
//! thread started the next frame only then, so the GPU had nothing to do
//! meanwhile: a frame of 40 ms on the GPU came every 54 ms.
//!
//! Frame generation's pacing thread (frame_gen_present.rs) has what it takes
//! to avoid this: it waits for the GPU without holding wgpu's locks, copies the
//! frame into the window's image and presents it on a second queue. The
//! driver then has nothing left to wait for. Here the same thread is given
//! the frames as they are drawn, with no generated one between them.
//! Presenting through wgpu on another thread would not do: wgpu holds the
//! lock that a submit takes for as long as the driver's present lasts.
//!
//! Two frames at most are on their way, the one the GPU draws and the next:
//! the render thread waits for the older one's image before it draws a third
//! (in `acquire`, where the window's image is waited for too). More would only
//! make what the screen shows older. This costs two images of the window's
//! size, and a copy.
//!
//! Only the window's own plain frames go this way (renderer.rs). All others,
//! and any refusal, leave the window to present as it does elsewhere.
//!
//! `AURORA_PRESENT_QUEUE=0` turns it off.

use crate::frame_gen_present::{Presenter, SLOTS};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;
use wgpu::PresentMode;

/// Whether the device was opened with a second queue for these presents.
static OPENED: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_opened(opened: bool) {
    OPENED.store(opened, Ordering::Relaxed);
}

pub(crate) fn opened() -> bool {
    OPENED.load(Ordering::Relaxed)
}

/// Whether the device is to open with a second queue for them. (There is no
/// window to ask yet: a session with Wayland is enough here, [`fits`] asks the
/// window itself.)
#[cfg_attr(target_os = "macos", allow(dead_code, reason = "no second Vulkan queue there"))]
pub(crate) fn wanted_at_open(adapter: &wgpu::Adapter) -> bool {
    if !cfg!(target_os = "linux") || std::env::var_os("WAYLAND_DISPLAY").is_none() {
        return false;
    }
    if std::env::var("AURORA_PRESENT_QUEUE").is_ok_and(|v| v.trim() == "0") {
        return false;
    }
    let info = adapter.get_info();
    driver_waits(info.vendor, &info.driver, &info.driver_info)
}

/// Whether this driver's present waits for the GPU on Wayland: NVIDIA's own
/// (Mesa's for the same cards calls itself NVK) before 560, the first said to
/// return at once. A version that cannot be read is left alone.
#[cfg_attr(target_os = "macos", allow(dead_code, reason = "asked as the device opens, not there"))]
fn driver_waits(vendor: u32, driver: &str, version: &str) -> bool {
    let major = version.split('.').next().and_then(|major| major.trim().parse::<u32>().ok());
    vendor == 0x10DE && driver == "NVIDIA" && major.is_some_and(|major| major < 560)
}

/// Whether a window presented in `mode` can be shown this way. In Fifo, only
/// with the present gate (`gate`, present_gate.rs): a hidden window would
/// otherwise hold the thread in the driver with no time limit, and the render
/// thread with it once it ends that thread. Mailbox waits for no compositor.
/// The other modes were not measured.
pub(crate) fn fits(mode: PresentMode, wayland: bool, gate: bool) -> bool {
    wayland
        && match mode {
            PresentMode::Fifo => gate,
            PresentMode::Mailbox => true,
            _ => false,
        }
}

/// The number the pacing thread gets for the `count`-th frame. It draws frame
/// n into image n % [`SLOTS`], once it is through with the frame that had that
/// image last. These numbers only ever use the first two images: a frame then
/// waits for the one two before it, and no third image is needed.
fn number(count: u64) -> u64 {
    count / 2 * SLOTS as u64 + count % 2
}

/// The window the frames are for, as its renderer has it.
pub(crate) struct Window<'a> {
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub lost: &'a crate::device_lost::DeviceLost,
    pub surface: &'a Arc<wgpu::Surface<'static>>,
    pub config: &'a wgpu::SurfaceConfiguration,
}

/// The window's frames on their way to the screen through the pacing thread.
#[derive(Default)]
pub(crate) struct RealFrames {
    presenter: Option<Presenter>,
    /// The frames given an image so far ([`number`]).
    count: u64,
    /// The frame being drawn into its image: the renderer's index, and its
    /// number here.
    drawing: Option<(u64, u64)>,
    /// When it last could not go on: the window presents for a while then.
    failed: Option<Instant>,
}

impl RealFrames {
    /// The pacing thread ended and its images let go, the frames handed to it
    /// shown: the window is free for another way of presenting.
    pub(crate) fn stop(&mut self) {
        self.drawing = None;
        if self.presenter.take().is_some() {
            log::info!("presentation: the window presents its frames itself again");
        }
    }

    /// The image frame `index` is drawn into, instead of the window's. `None`
    /// when this frame is not for it (`take`), or when it cannot go on: the
    /// pacing thread has ended then, and the window presents the frame.
    pub(crate) fn target(
        &mut self,
        window: &Window,
        gate: Option<crate::present_gate::Paced>,
        index: u64,
        take: bool,
    ) -> Option<wgpu::Texture> {
        self.drawing = None;
        let now = Instant::now();
        if !take || !opened() || window.lost.get() || !crate::frame_gen::present_settled(self.failed, now) {
            self.stop();
            return None;
        }
        let (size, mode) = ((window.config.width, window.config.height), window.config.present_mode);
        if self
            .presenter
            .as_ref()
            .is_none_or(|p| p.ended() || p.size != size || p.format != window.config.format || p.mode != mode)
        {
            // (the old one's thread ends first: one user of the window)
            let ended = self.presenter.as_ref().is_some_and(|p| p.ended());
            self.stop();
            if ended {
                return self.give_up(now, "its thread ended");
            }
            let (presenter, refused) = crate::gpu_alloc::scoped(window.device, || {
                Presenter::open(
                    window.device,
                    window.queue,
                    window.lost,
                    window.surface.clone(),
                    window.config,
                    gate,
                    true,
                )
            });
            if refused {
                return self.give_up(now, "out of video memory for its images");
            }
            // (on wgpu's queue the driver's wait would hold the render thread's
            // submits instead of its presents)
            if !presenter.running() || !presenter.second_queue {
                return self.give_up(now, "no thread or no second queue");
            }
            log::info!(
                "presentation: the frames are shown from a queue of their own ({}x{}, {})",
                size.0,
                size.1,
                crate::present::name(mode)
            );
            self.presenter = Some(presenter);
        }
        let number = number(self.count);
        let Some(image) = self.presenter.as_mut()?.target(window.device, number) else {
            self.stop();
            return self.give_up(now, "its image was not given back");
        };
        self.count += 1;
        self.drawing = Some((index, number));
        Some(image)
    }

    fn give_up(&mut self, now: Instant, why: &str) -> Option<wgpu::Texture> {
        log::warn!("presentation: no queue of their own for the frames for a while: {why}");
        self.failed = Some(now);
        None
    }

    /// Whether frame `index` was drawn into an image of these.
    pub(crate) fn draws(&self, index: u64) -> bool {
        self.drawing.is_some_and(|(of, _)| of == index)
    }

    /// The frame drawn, submitted, handed to the pacing thread. How much later
    /// than now its frames are presented (ms, on average); `None` for a frame
    /// that is not shown.
    pub(crate) fn present(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> Option<f32> {
        let (_, number) = self.drawing.take()?;
        let presenter = self.presenter.as_mut()?;
        presenter.present(device, queue, number, None).then(|| presenter.added_ms())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_where_the_driver_waits_and_the_window_can_be_shown_this_way() {
        assert!(driver_waits(0x10DE, "NVIDIA", "555.58.02"));
        assert!(!driver_waits(0x10DE, "NVIDIA", "560.28.03"));
        assert!(!driver_waits(0x10DE, "NVK", "Mesa 25.0.7"));
        assert!(!driver_waits(0x1002, "radv", "Mesa 25.0.7"));
        assert!(!driver_waits(0x10DE, "NVIDIA", "?"));

        assert!(fits(PresentMode::Fifo, true, true));
        assert!(!fits(PresentMode::Fifo, true, false), "a hidden window would hold the thread");
        assert!(fits(PresentMode::Mailbox, true, false));
        assert!(!fits(PresentMode::Mailbox, false, false), "not on Wayland");
        assert!(!fits(PresentMode::Immediate, true, true));
    }

    #[test]
    fn two_images_in_turn_each_frame_after_the_one_two_before() {
        let slots = SLOTS as u64;
        for count in 0..12 {
            assert_eq!(number(count) % slots, count % 2);
            assert!(number(count) < number(count + 1));
        }
    }
}
