// aurora-local-patch: spam-source-file
//! Who and where a flood came from. Each message the anti-spam judges leaves
//! a hint of its source (ids, object name, region, position: never its text
//! or an asset id); a new block keeps it with what the object list knows, and
//! the block's notice gains a line per source. What is missing of an object
//! is asked once with RequestObjectPropertiesFamily, as a hover asks, which
//! selects nothing. The creator is not in that reply: a listed object is also
//! read once as Area Search and the pie menu read one
//! (`BuildTool::prim_properties_query`, ObjectSelect then ObjectDeselect),
//! never one that is selected. Aurora's own design.

use super::World;
use crate::world::objects::ObjKey;
use crate::world::{ChatKind, dialog_names, object_im_filter};
use aurora_net::build::ObjectProps;
use aurora_net::{ChatMessage, ChatSourceType, InstantMessage, NetCommand, NetEvent, RegionHandle};
use glam::Vec3;
use std::collections::{HashSet, VecDeque};
use std::time::{Duration, Instant};
use uuid::Uuid;

/// Sources remembered for the session, the oldest out.
const SOURCES: usize = 256;
/// Lookups sent per second at most, of either kind.
const PER_SECOND: usize = 2;
/// Lookups waiting at most; a source past them is not asked about.
const QUEUED: usize = 32;
/// Sources told under one notice.
const LINES: usize = 5;
/// Notices still being completed.
const NOTICES: usize = 16;
/// An object's name is cut to this many characters.
const NAME: usize = 64;
/// The IM dialog of an object's message (as `system_messages.rs` names it).
const FROM_TASK: u8 = 19;

/// What one message said of its source.
#[derive(Clone, Default)]
struct Hint {
    /// The object, when the message names it.
    object: Option<Uuid>,
    /// Its owner, or the resident who spoke.
    owner: Uuid,
    group: bool,
    /// An object's message, even one naming no object.
    thing: bool,
    name: String,
    handle: Option<RegionHandle>,
    /// The region's name, when the message gives it (an object's IM).
    region: String,
    position: Option<Vec3>,
}

struct Record {
    /// The object, else the resident.
    id: Uuid,
    hint: Hint,
    /// The avatar it is worn by, and the attachment point.
    worn: Option<(Uuid, u8)>,
    /// From the agent, in its own region, when the block came.
    distance: Option<f32>,
    here: bool,
    creator: Uuid,
}

/// A block notice in the nearby chat.
struct Told {
    /// Its line (`LineClock`), the anti-spam's own text, and the text there.
    seq: u64,
    head: String,
    written: String,
    sources: Vec<Uuid>,
}

#[derive(Default)]
pub(super) struct Sources {
    /// Of the message being judged.
    hints: Vec<Hint>,
    records: VecDeque<Record>,
    told: VecDeque<Told>,
    /// Lookups waiting: the source, and whether it is the full read.
    queue: VecDeque<(Uuid, bool)>,
    sent: VecDeque<Instant>,
    changed: bool,
}

fn object_hint(object: Uuid, owner: Uuid, name: &str) -> Hint {
    Hint {
        object: (!object.is_nil()).then_some(object),
        owner,
        thing: true,
        name: name.to_owned(),
        ..Hint::default()
    }
}

/// An object's name as a chat line may hold it: one line, short, and no
/// address of its own that the line would make a link of.
fn harmless(name: &str) -> String {
    let name: String = name.chars().map(|c| if c.is_control() { ' ' } else { c }).take(NAME).collect();
    name.replace("://", ": //").replace("www.", "www ").trim().to_owned()
}

impl World {
    pub(super) fn spam_hint_event(&mut self, event: &NetEvent) {
        let hints = match event {
            NetEvent::ScriptDialog {
                object_id,
                object_name,
                owner_id,
                ..
            } => vec![object_hint(*object_id, *owner_id, object_name)],
            NetEvent::LoadUrl {
                object_id,
                object_name,
                owner_id,
                owner_is_group,
                ..
            } => vec![Hint {
                group: *owner_is_group,
                ..object_hint(*object_id, *owner_id, object_name)
            }],
            NetEvent::ScriptQuestion {
                task_id,
                object_name,
                region,
                ..
            } => vec![Hint {
                handle: Some(*region),
                ..object_hint(*task_id, Uuid::nil(), object_name)
            }],
            NetEvent::SoundTrigger {
                object,
                owner,
                handle,
                position,
                ..
            } => vec![Hint {
                handle: Some(*handle),
                position: Some(*position),
                ..object_hint(*object, *owner, "")
            }],
            NetEvent::AttachedSound { object, owner, .. } => vec![object_hint(*object, *owner, "")],
            NetEvent::PreloadSounds(sounds) => sounds.iter().map(|s| object_hint(s.object, s.owner, "")).collect(),
            _ => Vec::new(),
        };
        self.anti_spam.sources.hints = hints;
    }

    pub(super) fn spam_hint_chat(&mut self, chat: &ChatMessage) {
        let hint = if chat.source_type == ChatSourceType::Object {
            object_hint(chat.source_id, chat.owner_id, &chat.from_name)
        } else {
            Hint {
                owner: chat.source_id,
                ..Hint::default()
            }
        };
        self.anti_spam.sources.hints = vec![Hint {
            handle: chat.region,
            position: Some(chat.position),
            ..hint
        }];
    }

    /// IM_FROM_TASK carries the object (the session id), its owner (the
    /// sender) and its place (the binary bucket).
    pub(super) fn spam_hint_im(&mut self, im: &InstantMessage) {
        let owner = Hint {
            owner: im.from_agent_id,
            group: im.from_group,
            ..Hint::default()
        };
        let hint = if im.dialog == FROM_TASK {
            let origin = object_im_filter::origin(&im.binary_bucket);
            Hint {
                object: (!im.session_id.is_nil()).then_some(im.session_id),
                thing: true,
                name: im.from_name.clone(),
                region: origin.as_ref().map(|o| o.region.clone()).unwrap_or_default(),
                position: origin.and_then(|o| o.pos),
                ..owner
            }
        } else {
            Hint {
                // an object's gift names its owner only
                thing: im.dialog == crate::world::notifications::im::TASK_INVENTORY_OFFERED,
                ..owner
            }
        };
        self.anti_spam.sources.hints = vec![hint];
    }

    /// `source` was just blocked, and told in the current notice.
    pub(super) fn spam_source_blocked(&mut self, source: Uuid) {
        let hint = (self.anti_spam.sources.hints.iter())
            .find(|h| h.object == Some(source) || h.owner == source)
            .cloned();
        let id = hint.map(|hint| self.spam_source_record(hint));
        let Some(burst) = self.anti_spam.burst.as_ref() else {
            return;
        };
        let (seq, text) = (burst.seq, burst.text.clone());
        let sources = &mut self.anti_spam.sources;
        let at = sources.told.iter().position(|t| t.seq == seq).unwrap_or_else(|| {
            sources.told.push_back(Told {
                seq,
                head: String::new(),
                written: String::new(),
                sources: Vec::new(),
            });
            while sources.told.len() > NOTICES {
                sources.told.pop_front();
            }
            sources.told.len() - 1
        });
        let told = &mut sources.told[at];
        // our own lines come back in the burst's text once written: a head
        // only from a text the anti-spam has made since
        if told.written != text {
            told.head.clone_from(&text);
            told.written = text;
        }
        if let Some(id) = id.filter(|id| !told.sources.contains(id)) {
            told.sources.push(id);
        }
        sources.changed = true;
    }

    /// Keep what is known of a source now, and queue what is not.
    fn spam_source_record(&mut self, mut hint: Hint) -> Uuid {
        let id = hint.object.unwrap_or(hint.owner);
        if self.anti_spam.sources.records.iter().any(|r| r.id == id) {
            return id;
        }
        let listed = self
            .objects
            .index_of_uuid(&id)
            .and_then(|i| self.objects.get(i))
            .map(|o| o.is_avatar());
        // an avatar's own sound (a gesture) is a resident, not an object
        if hint.object.is_some() && (listed == Some(true) || hint.object == Some(hint.owner)) {
            (hint.object, hint.owner, hint.group, hint.thing) = (None, id, false, false);
        }
        let asks = hint.object.is_some();
        let mut record = Record {
            id,
            hint,
            worn: None,
            distance: None,
            here: false,
            creator: Uuid::nil(),
        };
        self.spam_source_locate(&mut record);
        // only where a region can be asked: one of the object list's, or the
        // message's own
        let reachable = listed.is_some() || record.hint.handle.is_some_and(|h| self.regions.contains_key(&h));
        let sources = &mut self.anti_spam.sources;
        if asks && reachable {
            // (the full read only of what the object list holds)
            for full in [false, true] {
                if (!full || listed.is_some()) && sources.queue.len() < QUEUED {
                    sources.queue.push_back((id, full));
                }
            }
        }
        sources.records.push_back(record);
        while sources.records.len() > SOURCES {
            sources.records.pop_front();
        }
        id
    }

    /// Fill a record's place from the object list, else from its message.
    fn spam_source_locate(&self, record: &mut Record) {
        if let Some(idx) = self.objects.index_of_uuid(&record.id)
            && let Some(object) = self.objects.get(idx)
        {
            // an attachment is where its wearer stands
            let root = self.objects.get(self.objects.linkset_root(idx));
            let wearer = root
                .and_then(|r| Some((r, self.objects.get(self.objects.parent_of(r)?)?)))
                .filter(|(_, p)| p.is_avatar());
            record.worn = wearer.map(|(r, p)| (p.full_id, r.attachment_point()));
            let mut at = wearer.map(|(_, p)| p).unwrap_or(object);
            let mut position = at.position;
            for _ in 0..64 {
                let Some(parent) = self.objects.parent_of(at).and_then(|i| self.objects.get(i)) else {
                    break;
                };
                position = parent.position + parent.rotation * position;
                at = parent;
            }
            record.hint.handle = Some(object.key.region);
            record.hint.position = Some(position);
            if !object.owner_id.is_nil() && record.hint.owner.is_nil() {
                record.hint.owner = object.owner_id;
            }
        }
        if let Some(region) = record.hint.handle.and_then(|h| self.regions.get(&h)) {
            record.hint.region.clone_from(&region.name);
        }
        record.here = record.hint.handle.is_some() && record.hint.handle == self.main_region;
        record.distance = (record.hint.position.filter(|_| record.here)).map(|p| p.distance(self.agent.position));
    }

    /// An ObjectProperties or ObjectPropertiesFamily reply.
    pub fn spam_source_properties(&mut self, props: &[ObjectProps]) {
        let sources = &mut self.anti_spam.sources;
        for p in props {
            let Some(record) = sources.records.iter_mut().find(|r| r.id == p.object_id) else {
                continue;
            };
            if !p.name.is_empty() {
                record.hint.name.clone_from(&p.name);
            }
            if !p.owner_id.is_nil() {
                (record.hint.owner, record.hint.group) = (p.owner_id, false);
            } else if !p.group_id.is_nil() {
                (record.hint.owner, record.hint.group) = (p.group_id, true);
            }
            if p.full && !p.creator_id.is_nil() {
                record.creator = p.creator_id;
            }
            record.hint.thing = true;
            sources.changed = true;
        }
    }

    /// Whether a full read is waiting (the app then says what is selected).
    pub fn spam_source_reading(&self) -> bool {
        self.anti_spam.sources.queue.iter().any(|q| q.1)
    }

    /// Once a frame: send the lookups due, and complete the notices. `held`
    /// are the objects selected now, `read` the full read of one object.
    pub fn spam_source_pump(
        &mut self,
        now: Instant,
        held: &HashSet<Uuid>,
        read: &dyn Fn(&World, ObjKey) -> Vec<NetCommand>,
    ) -> Vec<NetCommand> {
        let mut out = Vec::new();
        let sent = &mut self.anti_spam.sources.sent;
        while sent
            .front()
            .is_some_and(|at| now.saturating_duration_since(*at) >= Duration::from_secs(1))
        {
            sent.pop_front();
        }
        while self.anti_spam.sources.sent.len() < PER_SECOND {
            let Some((id, full)) = self.anti_spam.sources.queue.pop_front() else {
                break;
            };
            let listed = self.objects.index_of_uuid(&id).and_then(|i| self.objects.get(i)).map(|o| o.key);
            let record = self.anti_spam.sources.records.iter().find(|r| r.id == id);
            let commands = if full {
                let unread = record.is_some_and(|r| r.creator.is_nil());
                let commands = listed
                    .filter(|_| unread && !held.contains(&id))
                    .map(|key| read(self, key))
                    .unwrap_or_default();
                // a lone ObjectSelect is a selected object's: its properties
                // come by themselves, and nothing is sent for it
                if commands.len() == 2 { commands } else { Vec::new() }
            } else {
                (listed.map(|key| key.region))
                    .or_else(|| record.and_then(|r| r.hint.handle))
                    .filter(|h| self.regions.contains_key(h))
                    .map(|handle| NetCommand::RequestObjectProperties { handle, object: id })
                    .into_iter()
                    .collect()
            };
            if !commands.is_empty() {
                out.extend(commands);
                self.anti_spam.sources.sent.push_back(now);
            }
        }
        if std::mem::take(&mut self.anti_spam.sources.changed) {
            self.spam_source_write();
        }
        out
    }

    /// Each notice still as written gets its sources' lines under it.
    fn spam_source_write(&mut self) {
        let told = std::mem::take(&mut self.anti_spam.sources.told);
        let mut kept = VecDeque::new();
        for mut t in told {
            let mut text = t.head.clone();
            let records = &self.anti_spam.sources.records;
            let known: Vec<&Record> = t.sources.iter().filter_map(|id| records.iter().find(|r| r.id == *id)).collect();
            for record in known.iter().take(LINES) {
                text.push_str("\n• ");
                text.push_str(&self.spam_source_line(record));
            }
            if known.len() > LINES {
                text.push_str("\n• …");
            }
            let first = self.chat_clock.first;
            let line = (t.seq.checked_sub(first))
                .and_then(|i| usize::try_from(i).ok())
                .and_then(|i| self.chat.get_mut(i))
                .filter(|l| l.kind == ChatKind::System && (l.text == t.written || l.text == t.head));
            let Some(line) = line else {
                continue;
            };
            if line.text != text {
                line.text.clone_from(&text);
                self.chat_clock.edited();
                // the anti-spam edits its notice only while it reads as it left it
                if let Some(burst) = self.anti_spam.burst.as_mut().filter(|b| b.seq == t.seq) {
                    burst.text.clone_from(&text);
                }
            }
            t.written = text;
            kept.push_back(t);
        }
        self.anti_spam.sources.told = kept;
    }

    /// "What 'name' · where · owner · creator", each part only when known.
    fn spam_source_line(&self, record: &Record) -> String {
        let hint = &record.hint;
        let resident = |id: Uuid| self.rlva_can_name(id).then(|| format!("secondlife:///app/agent/{id}/about"));
        let avatar = !hint.thing
            && (self.objects.index_of_uuid(&record.id))
                .and_then(|i| self.objects.get(i))
                .is_none_or(|o| o.is_avatar());
        let mut what = if let Some((wearer, point)) = record.worn {
            let wearer = resident(wearer).unwrap_or_else(|| aurora_i18n::tr!("rlva-hidden-generic").to_owned());
            let point = (self.avatar_lib.attach_names.get(&point))
                .map_or_else(|| point.to_string(), |n| crate::ui::appearance::items::point_name(n).to_owned());
            aurora_i18n::tr!("anti-spam-source-attachment", wearer = wearer, point = point)
        } else if avatar && !hint.owner.is_nil() {
            let who = resident(hint.owner).unwrap_or_else(|| aurora_i18n::tr!("rlva-hidden-generic").to_owned());
            aurora_i18n::tr!("anti-spam-source-resident", resident = who)
        } else if hint.thing {
            aurora_i18n::tr!("anti-spam-source-object").to_owned()
        } else {
            aurora_i18n::tr!("anti-spam-source-unknown").to_owned()
        };
        let name = harmless(&hint.name);
        if !name.is_empty() {
            // RLVa @shownames: an object may be named after someone nearby
            let name = if self.rlva.has("shownames") {
                self.rlva_object_name(&dialog_names::shown(&name)).into_owned()
            } else {
                dialog_names::shown(&name).into_owned()
            };
            what = format!("{what} “{name}”");
        }
        let mut parts = vec![what];
        parts.push(if self.rlva.has("showloc") {
            aurora_i18n::tr!("rlva-hidden-region").to_owned()
        } else if hint.region.is_empty() {
            aurora_i18n::tr!("anti-spam-source-nowhere").to_owned()
        } else {
            match hint.position {
                Some(pos) => {
                    let place = crate::slurl::make(&hint.region, pos);
                    match record.distance {
                        Some(d) => aurora_i18n::tr!("anti-spam-source-here", distance = d.round() as i64, place = place),
                        None => place,
                    }
                }
                None => hint.region.clone(),
            }
        });
        if (record.worn.is_some() || !avatar) && !hint.owner.is_nil() {
            let owner = if hint.group {
                Some(format!("secondlife:///app/group/{}/about", hint.owner))
            } else {
                resident(hint.owner)
            };
            if let Some(owner) = owner {
                parts.push(aurora_i18n::tr!("anti-spam-source-owner", owner = owner));
            }
        }
        if !record.creator.is_nil()
            && let Some(creator) = resident(record.creator)
        {
            parts.push(aurora_i18n::tr!("anti-spam-source-creator", creator = creator));
        }
        parts.join(" · ")
    }
}
