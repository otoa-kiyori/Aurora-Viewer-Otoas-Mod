//! AURORA_DEMO_BOTS=1: a few demo residents count as scripted agents
//! (`world::scripted_agents`), as if the grid had flagged them, to see the
//! mark after their names without a grid (local patch set).
//!
//! The first friend of the buddy list (the profile and chat scenarios),
//! also a member of the Aurora team with AURORA_DEMO_STAFF, so that both
//! marks show together; a resident of People › Near you; and with
//! AURORA_DEMO_TAGS Tess (full plate), Brume and Sol (Sol is also of the
//! team with AURORA_DEMO_STAFF).

// aurora-local-patch: scripted-agent-flag-demo-module

use uuid::Uuid;

pub fn active() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("AURORA_DEMO").is_some() && std::env::var("AURORA_DEMO_BOTS").is_ok_and(|v| !matches!(v.trim(), "" | "0"))
    })
}

/// Whether `id` is one of the scenario's scripted agents.
pub fn is_bot(id: &Uuid) -> bool {
    active() && bots().contains(id)
}

fn tags(n: u128) -> Uuid {
    Uuid::from_u128(0xA0E0_7A65_0000_0000_0000_0000_0000_0000 | n)
}

fn bots() -> [Uuid; 5] {
    [
        super::DEMO_FRIEND,
        // a resident of People › Near you (demo_people.rs)
        Uuid::from_u128(0xA0E0_9E09_0000_0000_0000_0000_0000_0002),
        tags(2),
        tags(5),
        tags(6),
    ]
}
