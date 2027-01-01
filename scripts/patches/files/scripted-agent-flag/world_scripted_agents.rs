// Original copyright notices of the code this file ports or follows, from the
// Second Life viewer and Firestorm sources (indra/):
//   newview/llimprocessing.cpp
//     Copyright (C) 2018, Linden Research, Inc.
//     originally LGPL 2.1 only
//   llui/lltrans.cpp
//     Copyright (C) 2010, Linden Research, Inc.
//     originally LGPL 2.1 only
//   newview/skins/default/xui/en/strings.xml
//     Copyright (C) Linden Research, Inc. and The Phoenix Firestorm Project, Inc.
//     originally the sources' LICENSE (LGPL 2.1)
// Firestorm's changes to these sources: Copyright (C) The Phoenix Firestorm
// Project, Inc. Translated to Rust and modified by the Aurora Viewer
// contributors from October 2026 on (dates in the Git history). LGPL 2.1 code
// is distributed here under GPL-3.0-or-later.
// See NOTICE.md.

//! Scripted agents (bots) as the grid names them (local patch set): the
//! flag the network keeps from the instant messages' metadata
//! (`aurora_net::scripted_agents`), and the notices the simulator puts in a
//! conversation with one.
//!
//! The notice: LLIMProcessing::processNewMessage
//! (indra/newview/llimprocessing.cpp) replaces the text of a resident's
//! message (IM_NOTHING_SPECIAL, not muted) with the string of the notice's
//! id when the viewer knows it (LLTrans::findString, the notice's `data` as
//! its arguments), and leaves it unchanged otherwise. The one id known is
//! `bot_warning` (strings.xml). Firestorm then writes it as from "Second
//! Life"; here the line keeps the sender as its author: the message goes on
//! through `World::on_im` like any other (blocking, friends only, RLVa,
//! sounds, the log), and only a second hook in the middle of its private
//! branch could change the author and the kind of the line.

// aurora-local-patch: scripted-agent-flag-world-module

use super::World;
use aurora_llsd::Llsd;
use aurora_net::InstantMessage;
use uuid::Uuid;

/// IM_NOTHING_SPECIAL: a resident's message.
const DIALOG_PRIVATE: u8 = 0;

/// Whether the grid said `id` is a scripted agent (or the demo does,
/// `AURORA_DEMO_BOTS`).
pub fn is_bot(world: &World, id: &Uuid) -> bool {
    !id.is_nil() && (crate::demo::bots::is_bot(id) || aurora_net::scripted_agents::is_bot(world.agent_id, *id))
}

/// The text of the notice `id` for a message of `dialog` from `sender`,
/// when the viewer knows it: `[NAME]` is the notice's `data` (`NAME`, or
/// `[NAME]`, as LLStringUtil::format looks it up), else the sender's name.
pub fn notice_text(dialog: u8, id: &str, data: &Llsd, sender: &str) -> Option<String> {
    if dialog != DIALOG_PRIVATE {
        return None;
    }
    let arg = |key: &str| data.has(key).then(|| data.get(key).as_str().to_owned());
    let name = arg("NAME").or_else(|| arg("[NAME]")).unwrap_or_else(|| sender.to_owned());
    match id {
        "bot_warning" => Some(aurora_i18n::tr!("scripted-agent-bot-warning", name = name)),
        _ => None,
    }
}

/// At the start of `World::on_im`: a known notice the grid attached to this
/// message takes the place of its text.
pub fn apply_notice(world: &World, im: &mut InstantMessage) {
    if im.from_agent_id.is_nil() {
        return;
    }
    let Some((id, data)) = aurora_net::scripted_agents::take_notice(world.agent_id, im.from_agent_id, &im.message) else {
        return;
    };
    match notice_text(im.dialog, &id, &data, &im.from_name) {
        Some(text) => {
            log::info!("notice '{id}' of the grid in a conversation");
            im.message = text;
        }
        None => log::info!("unknown notice '{id}' of the grid: the message is left as it is"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(key: &str, name: &str) -> Llsd {
        let mut m = aurora_llsd::Map::new();
        m.insert(key.to_owned(), Llsd::String(name.to_owned()));
        Llsd::Map(m)
    }

    #[test]
    fn only_a_private_message_takes_a_notice() {
        assert!(notice_text(0, "bot_warning", &Llsd::Undef, "Helper Bot").is_some());
        for dialog in [1, 17, 19, 41] {
            assert_eq!(
                notice_text(dialog, "bot_warning", &Llsd::Undef, "Helper Bot"),
                None,
                "dialog {dialog}"
            );
        }
    }

    #[test]
    fn only_a_known_id_takes_the_place_of_the_text() {
        assert_eq!(notice_text(0, "something_else", &Llsd::Undef, "Helper Bot"), None);
        assert_eq!(notice_text(0, "", &Llsd::Undef, "Helper Bot"), None);
    }

    #[test]
    fn the_name_comes_from_the_data_then_the_sender() {
        let text = notice_text(0, "bot_warning", &data("NAME", "Data Name"), "Helper Bot").expect("known");
        assert!(text.contains("Data Name") && !text.contains("Helper Bot"), "{text}");
        let text = notice_text(0, "bot_warning", &data("[NAME]", "Bracket Name"), "Helper Bot").expect("known");
        assert!(text.contains("Bracket Name"), "{text}");
        let text = notice_text(0, "bot_warning", &Llsd::Undef, "Helper Bot").expect("known");
        assert!(text.contains("Helper Bot") && !text.contains("[NAME]"), "{text}");
    }

    #[test]
    fn the_notice_replaces_the_message_once() {
        let world = World::new(std::sync::Arc::new(crate::scene::avatar::AvatarLibrary::load()));
        let bot = Uuid::from_u128(0x5D02);
        let meta = aurora_net::scripted_agents::ImMeta {
            bot: Some(true),
            notice: Some(("bot_warning".to_owned(), Llsd::Undef)),
        };
        aurora_net::scripted_agents::note(world.agent_id, bot, "raw", meta);
        let im_of = |message: &str| InstantMessage {
            from_agent_id: bot,
            from_name: "Helper Bot".into(),
            to_agent_id: world.agent_id,
            dialog: 0,
            session_id: Uuid::nil(),
            message: message.into(),
            offline: false,
            from_group: false,
            binary_bucket: Vec::new(),
            timestamp: 0,
        };
        let mut im = im_of("raw");
        apply_notice(&world, &mut im);
        assert!(im.message.contains("Helper Bot") && im.message != "raw", "{}", im.message);
        assert!(is_bot(&world, &bot));
        // taken: the same text again is left alone
        let mut again = im_of("raw");
        apply_notice(&world, &mut again);
        assert_eq!(again.message, "raw");
    }
}
