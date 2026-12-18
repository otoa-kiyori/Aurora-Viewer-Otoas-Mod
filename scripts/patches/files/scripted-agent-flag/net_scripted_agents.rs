// Original copyright notices of the code this file ports or follows, from the
// Second Life viewer and Firestorm sources (indra/):
//   newview/llviewermessage.cpp
//     Copyright (C) 2010, Linden Research, Inc.
//     originally LGPL 2.1 only
//   newview/llimprocessing.cpp
//     Copyright (C) 2018, Linden Research, Inc.
//     originally LGPL 2.1 only
// Firestorm's changes to these sources: Copyright (C) The Phoenix Firestorm
// Project, Inc. Translated to Rust and modified by the Aurora Viewer
// contributors from October 2026 on (dates in the Git history). LGPL 2.1 code
// is distributed here under GPL-3.0-or-later.
// See NOTICE.md.

//! What the grid says about the sender of an instant message, from its
//! metadata (local patch set): whether the sender is a scripted agent (a
//! bot), and a notice the simulator puts in the conversation.
//!
//! The metadata is the `MetaData` block of ImprovedInstantMessage, binary
//! LLSD (process_improved_im, indra/newview/llviewermessage.cpp, reads it
//! with LLSDSerialize::fromBinary), or the `metadata` map of a message kept
//! while we were offline (LLIMProcessing::requestOfflineMessagesCoro,
//! indra/newview/llimprocessing.cpp). LLIMProcessing::processNewMessage reads
//! `sender.bot` and `notice.id` / `notice.data` from it; Firestorm reads the
//! flag and shows nothing for it (the code is left as a comment), Aurora marks
//! the name (`ui/name_marks.rs` of the viewer).
//!
//! Only what the grid sends is read; nothing is sent, nothing is written to
//! disk: the flags live in memory for the process, keyed by the agent that
//! received the message and its sender.

// aurora-local-patch: scripted-agent-flag-net-module

use aurora_llsd::Llsd;
use parking_lot::RwLock;
use std::collections::HashMap;
use std::sync::LazyLock;
use uuid::Uuid;

/// Metadata larger than this is not read (the block can hold 64 KB; the
/// grid's is a few dozen bytes).
pub const MAX_META_BYTES: usize = 16 * 1024;
/// Senders remembered per process; past it one is forgotten for each new one.
pub const MAX_AGENTS: usize = 4096;
/// Notices waiting for their message to reach the world.
const MAX_NOTICES: usize = 64;

/// What the metadata of one message says.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ImMeta {
    /// `sender.bot`: `None` when the metadata has no `sender`.
    pub bot: Option<bool>,
    /// `notice.id` (never empty) and `notice.data`.
    pub notice: Option<(String, Llsd)>,
}

/// The metadata of an ImprovedInstantMessage (binary LLSD, with or without
/// its header). Malformed or oversize data reads as nothing, and is logged.
pub fn decode(meta: &[u8]) -> ImMeta {
    if meta.is_empty() {
        return ImMeta::default();
    }
    if meta.len() > MAX_META_BYTES {
        log::warn!("instant message metadata of {} bytes ignored (over {MAX_META_BYTES})", meta.len());
        return ImMeta::default();
    }
    match aurora_llsd::from_binary(meta) {
        Ok((value, _)) => from_llsd(&value),
        Err(e) => {
            log::warn!("instant message metadata not understood ({} bytes): {e}", meta.len());
            ImMeta::default()
        }
    }
}

/// The metadata already as LLSD (an offline message's `metadata`).
pub fn from_llsd(meta: &Llsd) -> ImMeta {
    if !meta.is_map() {
        return ImMeta::default();
    }
    // processNewMessage: a `sender` without `bot` reads false
    let bot = meta.has("sender").then(|| meta.get("sender").get("bot").as_bool());
    let notice = meta.get("notice");
    let id = notice.get("id").as_str();
    let notice = (!id.is_empty()).then(|| (id.to_owned(), notice.get("data").clone()));
    ImMeta { bot, notice }
}

type NoticeKey = (Uuid, Uuid, String);

static BOTS: LazyLock<RwLock<HashMap<(Uuid, Uuid), bool>>> = LazyLock::new(Default::default);
static NOTICES: LazyLock<RwLock<HashMap<NoticeKey, (String, Llsd)>>> = LazyLock::new(Default::default);

/// Inserts into a map that never holds more than `cap` entries: a new key
/// past it takes the place of one of the others.
fn insert_capped<K: std::hash::Hash + Eq + Clone, V>(map: &mut HashMap<K, V>, key: K, value: V, cap: usize) {
    if map.len() >= cap
        && !map.contains_key(&key)
        && let Some(old) = map.keys().next().cloned()
    {
        map.remove(&old);
    }
    map.insert(key, value);
}

/// Remembers what `meta` says of `from`, for `agent` (the receiver), about
/// the message `message`.
pub fn note(agent: Uuid, from: Uuid, message: &str, meta: ImMeta) {
    if from.is_nil() {
        return;
    }
    if let Some(bot) = meta.bot {
        insert_capped(&mut BOTS.write(), (agent, from), bot, MAX_AGENTS);
    }
    if let Some(notice) = meta.notice {
        insert_capped(&mut NOTICES.write(), (agent, from, message.to_owned()), notice, MAX_NOTICES);
    }
}

/// The hook of an ImprovedInstantMessage, before it goes to the world.
pub fn note_udp(m: &aurora_msg::msgs::ImprovedInstantMessage) {
    let Some(block) = m.meta_data.first() else { return };
    let b = &m.message_block;
    note(
        b.to_agent_id,
        m.agent_data.agent_id,
        &aurora_msg::field_str(&b.message),
        decode(&block.data),
    );
}

/// The hook of a message read from `ReadOfflineMsgs` (one entry).
pub fn note_llsd(entry: &Llsd) {
    if !entry.has("metadata") {
        return;
    }
    let meta = from_llsd(entry.get("metadata"));
    note(
        entry.get("to_agent_id").as_uuid(),
        entry.get("from_agent_id").as_uuid(),
        entry.get("message").as_str(),
        meta,
    );
}

/// Whether the grid said, to `agent`, that `id` is a scripted agent.
pub fn is_bot(agent: Uuid, id: Uuid) -> bool {
    BOTS.read().get(&(agent, id)).copied().unwrap_or(false)
}

/// The notice the grid attached to the message `message` from `from` to
/// `agent`, once.
pub fn take_notice(agent: Uuid, from: Uuid, message: &str) -> Option<(String, Llsd)> {
    NOTICES.write().remove(&(agent, from, message.to_owned()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(entries: &[(&str, Llsd)]) -> Llsd {
        let mut m = aurora_llsd::Map::new();
        for (k, v) in entries {
            m.insert((*k).to_owned(), v.clone());
        }
        Llsd::Map(m)
    }

    fn sender(bot: Llsd) -> Llsd {
        map(&[("sender", map(&[("bot", bot)]))])
    }

    #[test]
    fn the_bot_flag_reads_true_false_or_missing() {
        assert_eq!(decode(&aurora_llsd::to_binary(&sender(Llsd::Boolean(true)))).bot, Some(true));
        assert_eq!(decode(&aurora_llsd::to_binary(&sender(Llsd::Boolean(false)))).bot, Some(false));
        // a sender without the flag is not a bot (asBoolean of nothing)
        assert_eq!(decode(&aurora_llsd::to_binary(&map(&[("sender", map(&[]))]))).bot, Some(false));
        assert_eq!(decode(&aurora_llsd::to_binary(&map(&[]))), ImMeta::default());
        assert_eq!(decode(&[]), ImMeta::default());
    }

    #[test]
    fn the_binary_header_is_optional() {
        let body = aurora_llsd::to_binary(&sender(Llsd::Boolean(true)));
        let mut with = b"<? LLSD/Binary ?>\n".to_vec();
        with.extend_from_slice(&body);
        assert_eq!(decode(&with).bot, Some(true));
        assert_eq!(decode(&body).bot, Some(true));
    }

    #[test]
    fn malformed_or_oversize_metadata_reads_as_nothing() {
        assert_eq!(decode(b"{k\0\0\0\x06sen"), ImMeta::default());
        assert_eq!(decode(b"garbage"), ImMeta::default());
        let mut big = aurora_llsd::to_binary(&sender(Llsd::Boolean(true)));
        big.resize(MAX_META_BYTES + 1, b' ');
        assert_eq!(decode(&big), ImMeta::default());
        // not a map
        assert_eq!(decode(&aurora_llsd::to_binary(&Llsd::Boolean(true))), ImMeta::default());
    }

    #[test]
    fn a_notice_carries_its_id_and_data() {
        let data = map(&[("NAME", Llsd::String("Helper Bot".into()))]);
        let meta = map(&[("notice", map(&[("id", Llsd::String("bot_warning".into())), ("data", data.clone())]))]);
        let got = decode(&aurora_llsd::to_binary(&meta));
        assert_eq!(got.notice, Some(("bot_warning".to_owned(), data)));
        assert_eq!(got.bot, None);
        // an empty id is no notice
        let empty = map(&[("notice", map(&[("id", Llsd::String(String::new()))]))]);
        assert_eq!(decode(&aurora_llsd::to_binary(&empty)).notice, None);
    }

    #[test]
    fn the_store_is_per_receiver_and_overwritten() {
        let (a, b, bot) = (Uuid::from_u128(0x5A01), Uuid::from_u128(0x5A02), Uuid::from_u128(0x5A03));
        note(
            a,
            bot,
            "hi",
            ImMeta {
                bot: Some(true),
                notice: None,
            },
        );
        assert!(is_bot(a, bot));
        assert!(!is_bot(b, bot));
        note(
            a,
            bot,
            "hi",
            ImMeta {
                bot: Some(false),
                notice: None,
            },
        );
        assert!(!is_bot(a, bot));
        // no flag in the metadata leaves what was known
        note(
            b,
            bot,
            "hi",
            ImMeta {
                bot: Some(true),
                notice: None,
            },
        );
        note(b, bot, "hi", ImMeta::default());
        assert!(is_bot(b, bot));
        // a nil sender is never stored
        note(
            a,
            Uuid::nil(),
            "hi",
            ImMeta {
                bot: Some(true),
                notice: None,
            },
        );
        assert!(!is_bot(a, Uuid::nil()));
    }

    #[test]
    fn a_notice_is_taken_once_for_its_message() {
        let (a, bot) = (Uuid::from_u128(0x5B01), Uuid::from_u128(0x5B02));
        let notice = ("bot_warning".to_owned(), Llsd::Undef);
        note(
            a,
            bot,
            "first",
            ImMeta {
                bot: None,
                notice: Some(notice.clone()),
            },
        );
        assert_eq!(take_notice(a, bot, "other"), None);
        assert_eq!(take_notice(a, bot, "first"), Some(notice));
        assert_eq!(take_notice(a, bot, "first"), None);
    }

    #[test]
    fn the_capped_map_never_grows_past_its_cap() {
        let mut m = HashMap::new();
        for i in 0..10u32 {
            insert_capped(&mut m, i, i, 4);
            assert!(m.len() <= 4);
        }
        assert_eq!(m.get(&9), Some(&9));
        // an existing key is overwritten without dropping another
        insert_capped(&mut m, 9, 90, 4);
        assert_eq!((m.len(), m.get(&9)), (4, Some(&90)));
    }

    #[test]
    fn an_offline_entry_is_noted_from_its_metadata() {
        let (a, bot) = (Uuid::from_u128(0x5C01), Uuid::from_u128(0x5C02));
        let entry = map(&[
            ("to_agent_id", Llsd::Uuid(a)),
            ("from_agent_id", Llsd::Uuid(bot)),
            ("message", Llsd::String("hello".into())),
            ("metadata", sender(Llsd::Boolean(true))),
        ]);
        note_llsd(&entry);
        assert!(is_bot(a, bot));
    }
}
