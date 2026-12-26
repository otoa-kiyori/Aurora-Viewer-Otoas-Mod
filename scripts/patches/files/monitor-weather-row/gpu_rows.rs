//! Performance monitor, Subsystems: the part each of the renderer's GPU
//! elements is counted under (the GPU column of "Rendering").
//!
//! The frame's GPU times come one for each `GpuElement`, in its order. The
//! table walked them beside a list of seven parts written when there were
//! seven elements; since Aurora Weather's element was added before the
//! post-processing's, the weather's time was shown as "Post-processing and
//! effects" and the post-processing's own was dropped: a costly weather
//! pass read as costly post-processing, and its switches changed nothing.
//!
//! Here each element names its part, the weather its own row, and an
//! element that is added has to name one for the viewer to compile.
// aurora-local-patch: monitor-weather-row-rows

use super::model::RowId;
use aurora_render::GpuElement;

/// The sub-part of "Rendering" an element's GPU time is counted under.
pub(super) fn row(element: GpuElement) -> RowId {
    match element {
        GpuElement::ShadowsDepth => RowId::RenderShadows,
        // (SSAO, the reflections and the probes with glow, TAA and tone
        // mapping: one row, as before)
        GpuElement::Effects | GpuElement::Post => RowId::RenderPost,
        GpuElement::TerrainSky => RowId::RenderTerrain,
        GpuElement::Objects => RowId::RenderObjects,
        GpuElement::Water => RowId::RenderWater,
        GpuElement::Transparent => RowId::RenderBlend,
        GpuElement::Weather => RowId::RenderWeather,
    }
}

#[cfg(test)]
mod tests {
    use super::super::model::{Column, Inputs, attribute};
    use super::super::subsystems::row_name;
    use super::*;
    use crate::frame_profile::Averages;

    #[test]
    fn every_element_has_its_part_of_rendering() {
        for element in GpuElement::ALL {
            assert_eq!(row(element).parent(), Some(RowId::Render), "{element:?}");
        }
        assert_eq!(row(GpuElement::Weather), RowId::RenderWeather);
        assert_eq!(row(GpuElement::Post), RowId::RenderPost);
        assert_eq!(row(GpuElement::Effects), RowId::RenderPost);
        // the weather alone has its row: no other element is counted there
        let weather = GpuElement::ALL.iter().filter(|e| row(**e) == RowId::RenderWeather);
        assert_eq!(weather.count(), 1);
        // and every sub-part of rendering but the frame's submit (which
        // costs the processor only) has an element
        for part in RowId::Render.kids().filter(|r| *r != RowId::RenderSubmit) {
            assert!(GpuElement::ALL.iter().any(|e| row(*e) == part), "{part:?}");
        }
        assert_ne!(row_name(RowId::RenderWeather), row_name(RowId::RenderPost));
        assert!(!row_name(RowId::RenderWeather).is_empty());
    }

    #[test]
    fn each_gpu_time_is_counted_under_its_own_part() {
        // one time for each element, in the profile's order: 1 ms for the
        // first, 2 for the second…
        let mut gpu = [0.0f32; GpuElement::ALL.len()];
        for (i, ms) in gpu.iter_mut().enumerate() {
            *ms = (i + 1) as f32;
        }
        let ms_of = |e: GpuElement| {
            let at = GpuElement::ALL.iter().position(|x| *x == e).expect("listed");
            f64::from(gpu[at])
        };
        let frame = Averages::with(&[], &[], &[], Some(gpu));
        let a = attribute(&Inputs {
            frame: Some(&frame),
            ..Inputs::default()
        });
        let shown = |r: RowId| a.get(r).get(Column::Gpu);
        assert_eq!(shown(RowId::RenderWeather), Some(ms_of(GpuElement::Weather)));
        assert_eq!(
            shown(RowId::RenderPost),
            Some(ms_of(GpuElement::Effects) + ms_of(GpuElement::Post)),
            "the effects and the post-processing, not the weather"
        );
        assert_eq!(shown(RowId::RenderShadows), Some(ms_of(GpuElement::ShadowsDepth)));
        assert_eq!(shown(RowId::RenderTerrain), Some(ms_of(GpuElement::TerrainSky)));
        assert_eq!(shown(RowId::RenderObjects), Some(ms_of(GpuElement::Objects)));
        assert_eq!(shown(RowId::RenderWater), Some(ms_of(GpuElement::Water)));
        assert_eq!(shown(RowId::RenderBlend), Some(ms_of(GpuElement::Transparent)));
        // nothing is dropped: "Rendering" holds the frame's whole GPU time
        let whole: f64 = gpu.iter().map(|ms| f64::from(*ms)).sum();
        assert_eq!(shown(RowId::Render), Some(whole));
    }
}
