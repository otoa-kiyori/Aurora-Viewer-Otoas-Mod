// aurora-local-patch: snow-lee-file
//! Snow under cover: how far the snow, laid down slanted by the wind, reaches
//! under a roof. The rain's cover map looks straight down
//! (`rain_shelter_matrix`); this is the same square seen along the way a
//! flake falls, the world sheared, so that it holds the first surface each
//! slanted fall meets (env.wgsl `snow_lee_lying` paints the snow there). It
//! is drawn at most once a second with the cover map's own casters, and only
//! while snow falls or lies and the wind slants it; otherwise nothing is drawn
//! and the shader reads a zero matrix. The casters are the straight square's:
//! one upwind past its edge is missed, at the square's rim.

use std::time::{Duration, Instant};

use glam::{Mat4, Vec2, Vec4};

/// Its depth texture, in the frame's bind group.
pub(crate) const BINDING: u32 = 64;
/// The height the shear leaves in place, this far below the cover map's
/// centre (m): about the ground under a third-person camera, so that the
/// square stays over the ground around it.
pub(crate) const GROUND_BELOW: f32 = 3.0;
/// How often it is drawn again.
const REDRAW: Duration = Duration::from_secs(1);
/// The wind's easing (s): each gust would move the covered snow's edge.
const SETTLE_SECS: f32 = 8.0;
/// How fast a flake falls (m/s) and how far it drifts for each metre at most,
/// as env.wgsl `rain_slant`.
const FALL: f32 = 1.0;
const STEEPEST: f32 = 5.5;
/// Below this slant the fall is straight: nothing to add.
const CALM: f32 = 0.05;

/// How far a flake drifts sideways for each metre it falls.
fn slope(wind: Vec2) -> Vec2 {
    let s = wind / FALL;
    let len = s.length();
    if !len.is_finite() || len < CALM {
        return Vec2::ZERO;
    }
    s * (STEEPEST / len).min(1.0)
}

/// The cover map's view-projection `straight`, looking down the falls: every
/// point of one fall lands on the same texel, the higher one nearer. `level`
/// is the height left where it was.
fn matrix(straight: Mat4, slope: Vec2, level: f32) -> Mat4 {
    straight
        * Mat4::from_cols(
            Vec4::X,
            Vec4::Y,
            Vec4::new(slope.x, slope.y, 1.0, 0.0),
            Vec4::new(-slope.x * level, -slope.y * level, 0.0, 1.0),
        )
}

/// Its texture and the pass's own view.
pub(crate) struct Target {
    pub view: wgpu::TextureView,
    /// Texels a side: the cover map's.
    pub size: u32,
    pub buffer: wgpu::Buffer,
    pub group: wgpu::BindGroup,
}

impl Target {
    pub(crate) fn new(
        device: &wgpu::Device,
        size: u32,
        format: wgpu::TextureFormat,
        layout: &wgpu::BindGroupLayout,
        sampler: &wgpu::Sampler,
        uniform_size: u64,
    ) -> Target {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("snow under cover"),
            size: wgpu::Extent3d {
                width: size,
                height: size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("snow under cover view"),
            size: uniform_size,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = crate::renderer::shadow_bind_group(device, layout, &buffer, sampler);
        Target {
            view: texture.create_view(&Default::default()),
            size,
            buffer,
            group,
        }
    }
}

#[derive(Default)]
pub(crate) struct Lee {
    /// The slant, eased toward the wind's.
    slant: Vec2,
    seen: Option<Instant>,
    drawn_at: Option<Instant>,
    /// The view-projection the texture holds (none: nothing under cover).
    drawn: Option<Mat4>,
    due: bool,
    /// Made the first time it is drawn.
    pub target: Option<Target>,
}

impl Lee {
    /// Plans a frame and says whether the view is drawn in it. `wanted`: snow
    /// falls or lies and the cover map is drawn; `straight`: that map's matrix
    /// this frame; `level`: see `matrix`.
    pub(crate) fn plan(&mut self, now: Instant, wanted: bool, wind: Vec2, straight: Mat4, level: f32) -> bool {
        if !wanted {
            self.reset();
            return false;
        }
        self.due = false;
        let step = self
            .seen
            .map_or(1.0, |t| 1.0 - (-now.duration_since(t).as_secs_f32() / SETTLE_SECS).exp());
        self.slant += (slope(wind) - self.slant) * step;
        self.seen = Some(now);
        if self.slant.length() < CALM {
            self.drawn = None;
            self.drawn_at = None;
        } else if self.drawn_at.is_none_or(|t| now.duration_since(t) >= REDRAW) {
            self.drawn = Some(matrix(straight, self.slant, level));
            self.drawn_at = Some(now);
            self.due = true;
        }
        self.due
    }

    /// Drawn this frame.
    pub(crate) fn due(&self) -> bool {
        self.due
    }

    pub(crate) fn drawn(&self) -> Option<Mat4> {
        self.drawn
    }

    /// The matrix for the shaders: zero while there is nothing to read.
    pub(crate) fn uniform(&self) -> [[f32; 4]; 4] {
        self.drawn.map_or([[0.0; 4]; 4], |m| m.to_cols_array_2d())
    }

    /// Forgets what is drawn (no snow, a border crossed, no video memory);
    /// the texture is kept.
    pub(crate) fn reset(&mut self) {
        self.slant = Vec2::ZERO;
        self.seen = None;
        self.drawn_at = None;
        self.drawn = None;
        self.due = false;
    }
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::*;

    /// A straight-down view like the cover map's: 80 m square, 120 m deep.
    fn straight() -> Mat4 {
        Mat4::from_cols(
            Vec4::new(1.0 / 40.0, 0.0, 0.0, 0.0),
            Vec4::new(0.0, 1.0 / 40.0, 0.0, 0.0),
            Vec4::new(0.0, 0.0, -1.0 / 120.0, 0.0),
            Vec4::new(0.0, 0.0, 0.5, 1.0),
        )
    }

    #[test]
    fn the_points_of_one_fall_share_a_texel_and_the_higher_is_nearer() {
        let s = Vec2::new(3.0, -1.0);
        let m = matrix(straight(), s, 2.0);
        let low = Vec3::new(5.0, 6.0, 2.0);
        // 4 m up the fall: upwind
        let high = low + Vec3::new(-s.x * 4.0, -s.y * 4.0, 4.0);
        let (a, b) = (m.project_point3(low), m.project_point3(high));
        assert!((a.truncate() - b.truncate()).length() < 1e-5);
        assert!(b.z < a.z);
        // the height left in place is where it was, and depth stays the height's
        let flat = straight().project_point3(low);
        assert!((a - flat).length() < 1e-5);
        assert!((b.z - straight().project_point3(high).z).abs() < 1e-5);
    }

    #[test]
    fn calm_air_is_the_unsheared_view_and_draws_nothing() {
        assert_eq!(slope(Vec2::new(0.01, 0.0)), Vec2::ZERO);
        assert_eq!(matrix(straight(), Vec2::ZERO, 7.0), straight());
        let mut lee = Lee::default();
        assert!(!lee.plan(Instant::now(), true, Vec2::ZERO, straight(), 0.0));
        assert_eq!(lee.uniform(), [[0.0; 4]; 4]);
    }

    #[test]
    fn the_slant_is_capped() {
        assert!((slope(Vec2::new(30.0, 0.0)).length() - STEEPEST).abs() < 1e-5);
        assert_eq!(slope(Vec2::new(f32::NAN, 0.0)), Vec2::ZERO);
    }

    #[test]
    fn drawn_once_a_second_and_forgotten_without_snow() {
        let mut lee = Lee::default();
        let start = Instant::now();
        let wind = Vec2::new(3.0, 0.0);
        assert!(lee.plan(start, true, wind, straight(), 0.0));
        assert!(!lee.plan(start + Duration::from_millis(500), true, wind, straight(), 0.0));
        assert!(!lee.due() && lee.drawn().is_some());
        assert!(lee.plan(start + Duration::from_millis(1100), true, wind, straight(), 0.0));
        assert!(!lee.plan(start + Duration::from_millis(1200), false, wind, straight(), 0.0));
        assert!(lee.drawn().is_none());
    }
}
