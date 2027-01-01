// aurora-local-patch: ao-sit-cover-order-tests
//! The sit's cover (ANIM_AGENT_SIT_GENERIC) is loaded with the set, before
//! the AO's sit: loaded after it, it would be the newer motion of the two and
//! win the joints of its priority.

use super::runtime::Runtime;
use super::tests::{fixture, step};
use super::*;

#[test]
fn a_set_with_sitting_animations_prefetches_the_sit_cover_first() {
    let loads = |set: &Set| {
        let mut r = Runtime::default();
        let mut loaded = Vec::new();
        for _ in 0..256 {
            r.prefetch(Some(set), 1, |id| loaded.push(*id));
        }
        loaded
    };
    let (_, set) = fixture();
    let loaded = loads(&set);
    assert_eq!(loaded.first(), Some(&SIT_GENERIC), "loaded before any sit");
    assert_eq!(loaded.iter().filter(|id| **id == SIT_GENERIC).count(), 1, "once");
    assert!(loaded.contains(&step(&set, State::Sitting, 0)), "with the AO's sits");
    let mut standing_only = set.clone();
    standing_only.states.remove(&State::Sitting);
    assert!(!loads(&standing_only).contains(&SIT_GENERIC), "no sit, no cover");
}
