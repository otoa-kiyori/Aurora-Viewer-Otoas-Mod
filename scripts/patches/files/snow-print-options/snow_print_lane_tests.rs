//! The print size's place in the frame uniform (`FrameU::snow_print`,
//! common.wgsl `Frame::snow_print`): the same in both, right after the
//! footprints' other two, and the frame still the shaders' size.
// aurora-local-patch: snow-print-options-lane-test

use super::FrameU;

#[test]
fn the_print_size_is_where_the_shaders_read_it() {
    let src = format!(
        "{}\n{}\n{}",
        crate::common_shader(),
        include_str!("shaders/object.wgsl"),
        include_str!("shaders/env.wgsl")
    );
    let module = naga::front::wgsl::parse_str(&src).expect("the scene shader parses");
    let frame = module
        .types
        .iter()
        .find(|(_, t)| t.name.as_deref() == Some("Frame"))
        .expect("Frame");
    let naga::TypeInner::Struct { members, span } = &frame.1.inner else {
        panic!("Frame is a struct");
    };
    assert_eq!(*span as usize, std::mem::size_of::<FrameU>());
    let offset = |name: &str| members.iter().find(|m| m.name.as_deref() == Some(name)).map(|m| m.offset as usize);
    assert_eq!(offset("snow_print"), Some(std::mem::offset_of!(FrameU, snow_print)));
    // its neighbours, before and after it, where they were
    assert_eq!(offset("snow_trail_step"), Some(std::mem::offset_of!(FrameU, snow_trail_step)));
    assert_eq!(offset("snow_stamps"), Some(std::mem::offset_of!(FrameU, snow_stamps)));
    assert_eq!(
        std::mem::offset_of!(FrameU, snow_print),
        std::mem::offset_of!(FrameU, snow_trail_step) + 16
    );
    assert_eq!(
        std::mem::offset_of!(FrameU, snow_stamps),
        std::mem::offset_of!(FrameU, snow_print) + 16
    );
}
