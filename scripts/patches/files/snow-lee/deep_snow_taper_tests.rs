// aurora-local-patch: snow-lee-taper-test-file
//! Deep snow's sloping edge and its cut under cover (env.wgsl, between the `snow-taper-pure` marks):
//! the shader's own functions run on the GPU.

use crate::pipeline_cache::CachedPipelines;

/// The functions as the shader has them, with a pass that runs the cases.
fn source() -> String {
    let pure = include_str!("shaders/env.wgsl")
        .split("// snow-taper-pure-begin")
        .nth(1)
        .and_then(|s| s.split("// snow-taper-pure-end").next())
        .expect("the taper's functions in env.wgsl");
    format!(
        "{pure}
@group(0) @binding(0) var<storage, read_write> out: array<f32>;

fn case_ends(upper: f32, lower: f32, w: f32, top: f32) -> f32 {{
    return select(0.0, 1.0, snow_taper_ends(vec4<f32>(upper, lower, 0.0, w), 10.0, top));
}}

fn case_covered(top: f32) -> f32 {{
    return select(0.0, 1.0, snow_mesh_covered(top, 10.2));
}}

@compute @workgroup_size(1)
fn cs() {{
    // well inside, then an end at the next cell, half the run, the whole run
    out[0] = snow_taper_share(vec3<bool>(false, false, false));
    out[1] = snow_taper_share(vec3<bool>(true, true, true));
    out[2] = snow_taper_share(vec3<bool>(false, true, true));
    out[3] = snow_taper_share(vec3<bool>(false, false, true));
    // open ground; a low step with the ground known; nothing known; only a
    // canopy above; only a drop below; a wall or an eave 2 m over the ground
    out[4] = case_ends(10.0, -1e9, 0.5, 10.0);
    out[5] = case_ends(10.3, 10.0, 1.0, 10.3);
    out[6] = case_ends(-1e9, -1e9, 0.0, -1e9);
    out[7] = case_ends(12.0, -1e9, 1.0, -1e9);
    out[8] = case_ends(-1e9, 9.0, 1.0, 9.0);
    out[9] = case_ends(12.0, 10.0, 1.0, 12.0);
    // beside snow as high, and beside none 10 cm off
    out[10] = snow_taper_thinner(0.2, 0.2, 0.1);
    out[11] = snow_taper_thinner(0.2, 0.0, 0.1);
    // the pixel's cut: under nothing, 4 cm under, 10 cm under
    out[12] = case_covered(10.0);
    out[13] = case_covered(10.24);
    out[14] = case_covered(10.3);
}}
"
    )
}

#[test]
fn the_snow_edge_slopes_to_the_ground_on_gpu() {
    let _gpu = crate::test_gpu::lock();
    let instance = wgpu::Instance::default();
    let Ok(adapter) = pollster::block_on(instance.request_adapter(&Default::default())) else {
        return;
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&Default::default())).expect("taper GPU device");
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("snow taper"),
        source: wgpu::ShaderSource::Wgsl(source().into()),
    });
    let pipeline = device.create_compute_pipeline_cached(&wgpu::ComputePipelineDescriptor {
        label: Some("snow taper"),
        layout: None,
        module: &module,
        entry_point: Some("cs"),
        compilation_options: Default::default(),
        cache: None,
    });
    let buffer = |usage| {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("snow taper"),
            size: 256,
            usage,
            mapped_at_creation: false,
        })
    };
    let out = buffer(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
    let readback = buffer(wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
    let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: out.as_entire_binding(),
        }],
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &group, &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &readback, 0, 256);
    queue.submit([encoder.finish()]);
    readback.map_async(wgpu::MapMode::Read, .., |r| r.expect("taper readback"));
    device.poll(wgpu::PollType::wait_indefinitely()).expect("GPU completion");
    let bytes = readback.get_mapped_range(..).expect("taper bytes");
    let got: Vec<f32> = bytes[..60].as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
    // full well inside, nothing at the end, rising in between
    assert_eq!(got[0], 1.0);
    assert_eq!(got[1], 0.0);
    assert!(got[1] < got[2] && got[2] < got[3] && got[3] < got[0], "{got:?}");
    assert_eq!(&got[4..10], &[0.0, 0.0, 1.0, 1.0, 0.0, 1.0]);
    assert_eq!(got[10], 1.0);
    assert!((got[11] - 0.5).abs() < 1e-5, "{got:?}");
    assert_eq!(&got[12..15], &[0.0, 0.0, 1.0]);
}
