// Original copyright notices of the code this file ports or follows, from the
// Second Life viewer and Firestorm sources (indra/):
//   newview/llvoicewebrtc.cpp
//     Copyright (C) 2023, Linden Research, Inc.
//     originally LGPL 2.1 only
// Firestorm's changes to these sources: Copyright (C) The Phoenix Firestorm
// Project, Inc. Translated to Rust and modified by the Aurora Viewer
// contributors from October 2026 on (dates in the Git history). LGPL 2.1 code
// is distributed here under GPL-3.0-or-later.
// See NOTICE.md.

//! Cross-region voice, what upstream's neighbour connections leave out
//! (local patch set, 112-voice-neighbour-listing). Upstream keeps a
//! listen-only connection to each neighbouring region within reach
//! (crates/aurora-viewer/src/voice.rs) and merges their participants; these
//! are the pure rules of three additions on top of it:
//!
//! - the listing: a neighbour connection (spatial, not the agent's region)
//!   also lists a resident it hears without a primary join: from an
//!   audible update, speaking or a level above 0 ([`heard`]; a silent one,
//!   not speaking and level 0, lists no one); a join without the primary flag still
//!   lists no one, as upstream (those are residents whose own listen-only
//!   connection touches that server, maybe a region further away). A
//!   deliberate difference from LLVoiceWebRTCConnection::OnDataReceivedImpl
//!   (indra/newview/llvoicewebrtc.cpp, originally LGPL 2.1), which lists a
//!   resident only on a primary join in spatial voice to avoid duplicates:
//!   a connection opened after the resident joined that server is not told
//!   the join again, and the resident would be heard without a voice dot.
//!   Upstream's merge lists each resident once; the moderator-mute rule
//!   stays upstream's (only with the primary join);
//! - the microphone: LLVoiceWebRTCSpatialConnection::setMuteMic
//!   (`setMute(mMuted || !mPrimary)`): a connection that is not the primary
//!   one never sends the microphone, whatever the application attached or
//!   asked ([`outgoing`]); it sends the muted track's silence and does not
//!   read the capture, which must have a single reader;
//! - the log: each `voice stats` line names its connection's role
//!   ([`role`], [`tag_stats`]).
// aurora-local-patch: voice-neighbour-listing-module

use uuid::Uuid;

use crate::protocol::ParticipantUpdate;

/// Whether a connection lists a resident it is not listing yet from this
/// entry beyond upstream's rule: only on a neighbour connection (`spatial`
/// and not `primary_region`), from an update where someone is heard
/// (speaking, or a level above 0); never from a silent update (not
/// speaking, level 0), a join alone, the agent itself or a leave.
pub(crate) fn heard(up: &ParticipantUpdate, spatial: bool, primary_region: bool, self_id: Uuid) -> bool {
    let audible = up.speaking == Some(true) || up.level.is_some_and(|level| level > 0.0);
    spatial && !primary_region && up.agent_id != self_id && !up.left && audible
}

/// What the sender may send: the microphone and the transmit switch as
/// they are on the primary connection (a call is always primary), neither
/// on another one.
pub(crate) fn outgoing<M>(primary: bool, mic: Option<M>, transmit: bool) -> (Option<M>, bool) {
    if primary { (mic, transmit) } else { (None, false) }
}

/// The role of a connection in its `voice stats` log line.
pub(crate) fn role(spatial: bool, primary: bool) -> &'static str {
    match (spatial, primary) {
        (false, _) => "call",
        (true, true) => "primary",
        (true, false) => "neighbour",
    }
}

/// The `voice stats` line of one connection, tagged with its role.
pub(crate) fn tag_stats(line: &str, role: &str) -> String {
    match line.strip_prefix("voice stats:") {
        Some(rest) => format!("voice stats ({role}):{rest}"),
        None => format!("({role}) {line}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Participant;
    use crate::protocol::parse_data_message;
    use crate::state::{LocalPrefs, ParticipantTable};

    const ME: u128 = 1;
    const A: u128 = 2;

    /// A spatial connection's table fed one message; `neighbour`: not the
    /// agent's region.
    fn feed(t: &mut ParticipantTable, neighbour: bool, msg: &str) {
        let updates = parse_data_message(msg).expect("a test message parses");
        t.apply(&updates, &LocalPrefs::default(), true, !neighbour, Uuid::from_u128(ME));
    }

    fn p(id: u128, level: f32, speaking: bool, muted: bool) -> Participant {
        Participant {
            agent_id: Uuid::from_u128(id),
            level,
            speaking,
            moderator_muted: muted,
        }
    }

    #[test]
    fn a_neighbour_lists_the_residents_it_hears() {
        let a = Uuid::from_u128(A);
        let mut t = ParticipantTable::default();
        feed(&mut t, true, &format!(r#"{{"{a}":{{"p":64,"v":true}}}}"#));
        assert_eq!(t.list(), vec![p(A, 0.5, true, false)]);
        // a join without the primary flag lists no one, as upstream
        let mut t = ParticipantTable::default();
        feed(&mut t, true, &format!(r#"{{"{a}":{{"j":{{}}}}}}"#));
        assert!(t.list().is_empty());
        // until the resident is heard
        feed(&mut t, true, &format!(r#"{{"{a}":{{"v":true}}}}"#));
        assert_eq!(t.list().len(), 1);
        // a leave removes, and a leave alone never lists
        feed(&mut t, true, &format!(r#"{{"{a}":{{"l":true}}}}"#));
        assert!(t.list().is_empty());
        feed(&mut t, true, &format!(r#"{{"{a}":{{"l":true,"p":10}}}}"#));
        assert!(t.list().is_empty());
    }

    #[test]
    fn a_neighbour_lists_no_one_on_a_silent_update() {
        let a = Uuid::from_u128(A);
        let mut t = ParticipantTable::default();
        // not speaking, level 0, together or alone: no one heard
        for silent in [r#"{"v":false,"p":0}"#, r#"{"v":false}"#, r#"{"p":0}"#] {
            feed(&mut t, true, &format!(r#"{{"{a}":{silent}}}"#));
            assert!(t.list().is_empty(), "{silent}");
        }
        // heard then: listed
        feed(&mut t, true, &format!(r#"{{"{a}":{{"v":false,"p":5}}}}"#));
        assert_eq!(t.list(), vec![p(A, 5.0 / 128.0, false, false)]);
    }

    #[test]
    fn the_primary_connection_and_calls_keep_the_primary_join_rule() {
        let a = Uuid::from_u128(A);
        let mut t = ParticipantTable::default();
        feed(&mut t, false, &format!(r#"{{"{a}":{{"p":64,"v":true}}}}"#));
        feed(&mut t, false, &format!(r#"{{"{a}":{{"j":{{}}}}}}"#));
        assert!(t.list().is_empty());
        feed(&mut t, false, &format!(r#"{{"{a}":{{"j":{{"p":true}},"m":true}}}}"#));
        assert_eq!(t.list(), vec![p(A, 0.0, false, true)]);
        // a call: upstream's rule (any join), never a level alone
        let b = Uuid::from_u128(3);
        assert!(!heard(
            &parse_data_message(&format!(r#"{{"{b}":{{"v":true}}}}"#)).unwrap()[0],
            false,
            false,
            Uuid::from_u128(ME)
        ));
    }

    #[test]
    fn the_agent_is_never_listed_by_the_relaxed_rule() {
        let me = Uuid::from_u128(ME);
        let mut t = ParticipantTable::default();
        feed(&mut t, true, &format!(r#"{{"{me}":{{"j":{{}},"p":64,"v":true}}}}"#));
        assert!(t.list().is_empty());
    }

    #[test]
    fn a_neighbour_takes_a_moderator_mute_only_with_the_primary_join() {
        let a = Uuid::from_u128(A);
        let mut t = ParticipantTable::default();
        // listed by its level, then a mute alone: not applied
        feed(&mut t, true, &format!(r#"{{"{a}":{{"p":10}}}}"#));
        feed(&mut t, true, &format!(r#"{{"{a}":{{"m":true}}}}"#));
        assert_eq!(t.list(), vec![p(A, 10.0 / 128.0, false, false)]);
        // a mute alone for an unlisted resident neither lists nor mutes
        let b = Uuid::from_u128(3);
        feed(&mut t, true, &format!(r#"{{"{b}":{{"m":true}}}}"#));
        assert_eq!(t.list().len(), 1);
        // with the resident's primary join in the same message: applied
        feed(&mut t, true, &format!(r#"{{"{a}":{{"j":{{"p":true}},"m":true}}}}"#));
        assert!(t.list()[0].moderator_muted);
    }

    #[test]
    fn residents_heard_stay_when_the_connection_becomes_primary() {
        let a = Uuid::from_u128(A);
        let mut t = ParticipantTable::default();
        feed(&mut t, true, &format!(r#"{{"{a}":{{"v":true}}}}"#));
        feed(&mut t, false, &format!(r#"{{"{a}":{{"v":false,"p":3}}}}"#));
        assert_eq!(t.list(), vec![p(A, 3.0 / 128.0, false, false)]);
        // and leave on their leave
        feed(&mut t, false, &format!(r#"{{"{a}":{{"l":true}}}}"#));
        assert!(t.list().is_empty());
    }

    #[test]
    fn a_neighbour_connection_never_sends_the_microphone() {
        // primary: the microphone and the switch as they are
        assert_eq!(outgoing(true, Some(7), true), (Some(7), true));
        assert_eq!(outgoing(true, Some(7), false), (Some(7), false));
        // not primary: neither, even while transmitting
        for transmit in [false, true] {
            assert_eq!(outgoing(false, Some(7), transmit), (None, false), "silence only");
        }
        assert_eq!(outgoing::<u8>(false, None, true), (None, false));
    }

    #[test]
    fn the_stats_line_names_the_connection() {
        assert_eq!(role(true, true), "primary");
        assert_eq!(role(true, false), "neighbour");
        assert_eq!(role(false, true), "call");
        assert_eq!(role(false, false), "call");
        assert_eq!(
            tag_stats("voice stats: rx 1 packets", "neighbour"),
            "voice stats (neighbour): rx 1 packets"
        );
        assert_eq!(tag_stats("other", "primary"), "(primary) other");
    }
}
