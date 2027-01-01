// Original copyright notices of the code this file ports or follows, from the
// Second Life viewer and Firestorm sources (indra/):
//   newview/llinventorybridge.cpp, newview/llinventoryfilter.cpp,
//   newview/llinventorypanel.cpp, newview/llviewerfoldertype.cpp
//     Copyright (C) 2010, Linden Research, Inc.
//     originally LGPL 2.1 only
// Firestorm's changes to these sources: Copyright (C) The Phoenix Firestorm
// Project, Inc. Translated to Rust and modified by the Aurora Viewer
// contributors from October 2026 on (dates in the Git history). LGPL 2.1 code
// is distributed here under GPL-3.0-or-later.
// See NOTICE.md.

//! Two display switches of the inventory window (local patch set), saved
//! with its other preferences (`InventoryPreferences`), both off by
//! default. Display only: what the folder lists show and how a folder's
//! name is drawn, never what the inventory holds, nor any right, asset id
//! or message.
//!
//! "Hide empty system folders" follows the Legacy Viewer's
//! DebugHideEmptySystemFolders: LLInventoryPanel::updateHideEmptySystemFolders
//! (indra/newview/llinventorypanel.cpp) sets FILTERTYPE_EMPTYFOLDERS, then
//! LLInventoryFilter::checkAgainstFilterType (indra/newview/llinventoryfilter.cpp,
//! originally LGPL 2.1) refuses a folder whose preferred type
//! LLViewerFolderType::lookupIsHiddenIfEmpty marks (the "hide if empty"
//! column of LLViewerFolderDictionary, indra/newview/llviewerfoldertype.cpp)
//! while it has no direct descendant, folder or item. Two differences, both
//! hiding less: a folder whose contents are not loaded yet stays (the Legacy
//! Viewer counts it as empty), so that nothing disappears and comes back
//! during the login fetch; and the inventory and Library roots always stay.
//!
//! "Color folders that hold worn items" is a local addition: the Legacy
//! Viewer bolds the worn items alone (LLItemBridge::getLabelStyle,
//! indra/newview/llinventorybridge.cpp). A folder's name takes the worn
//! folders' colour (`worn_folder_name_color`, computed from the palette by
//! `interface_colors::worn_folder_color`), the weight of the other names,
//! when a worn item, at any depth, is inside it; links (the Current Outfit's,
//! the saved outfits') are not the items worn and mark nothing. The inventory
//! and Library roots are never marked: holding something worn is always true
//! of the inventory root, so it would say nothing.

// aurora-local-patch: inventory-display-module

use super::view::IdSet;
use super::{FetchState, Inventory, rules};
use crate::theme::Palette;
use crate::world::inventory::Folder;
use egui::Color32;
use std::collections::HashSet;
use uuid::Uuid;

/// The folder types the Legacy Viewer hides while empty: those its
/// LLViewerFolderDictionary marks "hide if empty", Marketplace Listings (53)
/// included as its InventoryOutboxMakeVisible default leaves it. Never the
/// root (8), the Trash (14), the Current Outfit (46), an outfit (47), the
/// Marketplace stock and version folders (54, 55), the ensembles (26 to 45)
/// nor an ordinary folder (-1).
pub(super) fn hidden_when_empty(kind: i32) -> bool {
    matches!(kind, 0..=3 | 5..=7 | 10 | 13 | 15 | 16 | 20 | 21 | 23 | 48..=53 | 56..=60 | 100)
}

/// Whether the folder `id` is left out of the folder lists: of a type
/// hidden while empty, not a root, its contents loaded, and holding nothing,
/// neither in its own lists nor among the `listed` records the view found
/// under it.
fn hides(inv: &Inventory, id: Uuid, folder: &Folder, listed: usize) -> bool {
    hidden_when_empty(folder.info.type_default)
        && id != inv.root
        && id != inv.lib_root
        && folder.state == FetchState::Fetched
        && folder.children.is_empty()
        && folder.items.is_empty()
        && listed == 0
}

/// The empty system folders to leave out of the folder lists; `listed`
/// gives the records the view lists under a folder. The rule is
/// `hides`; every folder is looked at once.
pub(super) fn empty_system_folders(inv: &Inventory, listed: impl Fn(Uuid) -> usize) -> IdSet {
    inv.folders
        .iter()
        .filter(|(id, folder)| hides(inv, **id, folder, listed(**id)))
        .map(|(id, _)| *id)
        .collect()
}

/// The folders above a worn item, at any depth. `worn` holds the originals
/// of what is worn (`Facts::worn`); a link is not an item worn, so it marks
/// nothing. The inventory and Library roots are never in it (the
/// inventory root holds everything worn, so marking it says nothing). Each
/// chain of parents is walked once, which also ends a malformed cycle.
pub(super) fn worn_folders(inv: &Inventory, worn: &HashSet<Uuid>) -> IdSet {
    let mut folders = IdSet::default();
    for id in worn {
        let Some(item) = inv.items.get(id) else { continue };
        if matches!(item.asset_type, 24 | 25) {
            continue;
        }
        let mut parent = Some(item.parent);
        while let Some(folder) = parent.filter(|f| *f != inv.root && *f != inv.lib_root && inv.folders.contains_key(f))
            && folders.insert(folder)
        {
            parent = rules::parent(inv, folder);
        }
    }
    folders
}

/// Whether a name of Aurora's folder column, or of a tile of its explorer
/// (the gallery, combination, Compact and Tiles views), is a folder holding a
/// worn item (`worn_folders`, kept by `ViewCache::follow_worn`): an item's own
/// tile is not this rule's.
pub(super) fn folder_holds_worn(view: &super::view::ViewCache, id: Uuid, is_folder: bool) -> bool {
    is_folder && view.holds_worn(id)
}

/// The colour of a folder's name, for both interface styles: the worn
/// folders' colour when the folder holds a worn item, `None` (the name as
/// upstream draws it) otherwise, and on a face of the full accent
/// (`on_accent`: the Legacy style's selected row), where the selection's
/// text reads best. The colour is computed once per palette.
pub(super) fn worn_folder_name_color(p: &Palette, holds_worn: bool, on_accent: bool) -> Option<Color32> {
    (holds_worn && !on_accent).then(|| worn_color(p))
}

thread_local! {
    /// The last palette's colours the worn folders' colour is made from, and
    /// that colour: the rows of a frame ask with the same palette.
    static WORN_COLOR: std::cell::Cell<Option<([Color32; 6], Color32)>> = const { std::cell::Cell::new(None) };
}

/// What `interface_colors::worn_folder_color` reads of a palette (upstream's
/// `Palette` has no `PartialEq`, so the memo compares these).
fn worn_inputs(p: &Palette) -> [Color32; 6] {
    [p.ink, p.violet, p.danger, p.panel, p.field, p.raised]
}

fn worn_color(p: &Palette) -> Color32 {
    let key = worn_inputs(p);
    WORN_COLOR.with(|memo| match memo.get() {
        Some((known, color)) if known == key => color,
        _ => {
            let color = crate::interface_colors::worn_folder_color(p);
            memo.set(Some((key, color)));
            color
        }
    })
}

/// Whether a folder of Aurora's folder column has a caret, its contents
/// being loaded: it has a subfolder the column lists, the hidden empty
/// system folders (`ViewCache::hidden_folders`) not counted. With nothing
/// hidden, the switch off, it is upstream's `!children.is_empty()`.
pub(super) fn has_shown_subfolders(children: &[Uuid], hidden: &IdSet) -> bool {
    children.iter().any(|child| !hidden.contains(child))
}

/// A list of subfolders of Aurora's path bar (aurora/breadcrumb.rs: the
/// drop-down of a folder's chevron, the completions of a typed path): the
/// hidden empty system folders (`ViewCache::hidden_folders`, the rule of
/// `empty_system_folders`) left out, as every other folder list of the
/// window leaves them, in the order given. `on_path` stays whatever it is:
/// the folder of the path after this one, where the explorer is or passes,
/// is shown in the bar, so its parent's drop-down keeps it. The Legacy
/// Viewer has no path bar; its filter (LLInventoryFilter::
/// checkAgainstFilterType, FILTERTYPE_EMPTYFOLDERS) hides such a folder in
/// every list of an inventory panel and never the panel's own root. With
/// the switch off nothing is hidden: the list as upstream gives it.
pub(super) fn path_bar_subfolders(list: Vec<(Uuid, String)>, hidden: &IdSet, on_path: Option<Uuid>) -> Vec<(Uuid, String)> {
    list.into_iter()
        .filter(|(id, _)| Some(*id) == on_path || !hidden.contains(id))
        .collect()
}

/// The explorer's view prepared with "Hide empty system folders" handed
/// over first, for a list drawn without the folder column before it (the
/// tiles of the narrow split view): the switch reaches the view whatever
/// was drawn before.
pub(super) fn prepare_view(view: &mut super::view::ViewCache, inv: &Inventory, sort: super::view::Sort, hide_empty: bool) {
    view.hide_empty_system_folders(hide_empty);
    view.prepare(inv, sort);
}

#[cfg(test)]
mod tests {
    use super::super::view::{Sort, ViewCache};
    use super::*;
    use aurora_net::inventory::{InvFolder, InvItem};

    fn id(n: u128) -> Uuid {
        Uuid::from_u128(n)
    }

    fn folder(inv: &mut Inventory, n: u128, parent: u128, kind: i32, state: FetchState) {
        inv.folders.insert(
            id(n),
            Folder {
                info: InvFolder {
                    id: id(n),
                    parent: id(parent),
                    type_default: kind,
                    name: format!("folder {n}"),
                    ..Default::default()
                },
                children: Vec::new(),
                items: Vec::new(),
                state,
                library: false,
            },
        );
        if let Some(up) = inv.folders.get_mut(&id(parent)) {
            up.children.push(id(n));
        }
        inv.generation += 1;
    }

    fn item(inv: &mut Inventory, n: u128, parent: u128, asset_type: i32) {
        inv.items.insert(
            id(n),
            InvItem {
                id: id(n),
                parent: id(parent),
                name: format!("item {n}"),
                asset_type,
                inv_type: 6,
                ..Default::default()
            },
        );
        if let Some(up) = inv.folders.get_mut(&id(parent)) {
            up.items.push(id(n));
        }
        inv.generation += 1;
    }

    /// What each folder holds, from its own lists.
    fn listed(inv: &Inventory) -> impl Fn(Uuid) -> usize + '_ {
        move |n| inv.folders.get(&n).map_or(0, |f| f.children.len() + f.items.len())
    }

    fn set(ids: &[u128]) -> IdSet {
        ids.iter().map(|n| id(*n)).collect()
    }

    /// The root (1) and its system folders; the Library root (90), empty,
    /// has a type hidden while empty.
    fn inventory() -> Inventory {
        let mut inv = Inventory {
            root: id(1),
            lib_root: id(90),
            ..Default::default()
        };
        folder(&mut inv, 1, 0, 8, FetchState::Fetched);
        folder(&mut inv, 2, 1, 0, FetchState::Fetched); // Textures, empty
        folder(&mut inv, 3, 1, 3, FetchState::Fetched); // Landmarks, one landmark
        item(&mut inv, 30, 3, 3);
        folder(&mut inv, 4, 1, 16, FetchState::Unknown); // Lost And Found, not loaded
        folder(&mut inv, 5, 1, 14, FetchState::Fetched); // Trash, empty
        folder(&mut inv, 6, 1, 46, FetchState::Fetched); // Current Outfit, empty
        folder(&mut inv, 7, 1, -1, FetchState::Fetched); // an ordinary folder, empty
        folder(&mut inv, 8, 1, 48, FetchState::Fetched); // My Outfits, one empty outfit
        folder(&mut inv, 9, 8, 47, FetchState::Fetched);
        folder(&mut inv, 10, 1, 20, FetchState::Fetching); // Animations, loading
        folder(&mut inv, 90, 0, 0, FetchState::Fetched);
        inv
    }

    #[test]
    fn the_legacy_types_hidden_while_empty() {
        for kind in [0, 1, 3, 6, 10, 16, 20, 23, 48, 49, 50, 53, 56, 57, 100] {
            assert!(hidden_when_empty(kind), "{kind}");
        }
        for kind in [-1, 8, 14, 26, 45, 46, 47, 54, 55] {
            assert!(!hidden_when_empty(kind), "{kind}");
        }
    }

    #[test]
    fn only_a_loaded_empty_system_folder_is_hidden() {
        let mut inv = inventory();
        let hidden = empty_system_folders(&inv, listed(&inv));
        // not 3 (holds a landmark), 4 and 10 (contents unknown), 5, 6, 7 and
        // 9 (types never hidden), 8 (holds an outfit), 1 and 90 (the roots)
        assert_eq!(hidden, set(&[2]));
        // something the view lists under it, not yet in its own lists
        assert!(empty_system_folders(&inv, |n| usize::from(n == id(2))).is_empty());
        // loaded at last, still empty: hidden too
        inv.folders.get_mut(&id(4)).expect("lost and found").state = FetchState::Fetched;
        assert_eq!(empty_system_folders(&inv, listed(&inv)), set(&[2, 4]));
        // it shows again as soon as it holds something
        item(&mut inv, 20, 2, 0);
        assert_eq!(empty_system_folders(&inv, listed(&inv)), set(&[4]));
    }

    #[test]
    fn the_folder_lists_leave_hidden_folders_out_only_with_the_switch() {
        let mut inv = inventory();
        let shown = |view: &ViewCache, inv: &Inventory| -> Vec<Uuid> { view.children_iter(inv.root, true, inv.lib_root).collect() };
        let mut view = ViewCache::default();
        view.prepare(&inv, Sort::default());
        assert!(shown(&view, &inv).contains(&id(2)), "off: every folder, as upstream");
        view.hide_empty_system_folders(true);
        view.prepare(&inv, Sort::default());
        let rows = shown(&view, &inv);
        assert!(!rows.contains(&id(2)));
        assert!(rows.contains(&id(4)) && rows.contains(&id(10)), "contents not known yet: shown");
        assert!(rows.contains(&id(90)), "the Library root stays");
        item(&mut inv, 20, 2, 0);
        view.prepare(&inv, Sort::default());
        assert!(shown(&view, &inv).contains(&id(2)), "it holds something again");
        inv.items.remove(&id(20));
        if let Some(textures) = inv.folders.get_mut(&id(2)) {
            textures.items.clear();
        }
        inv.generation += 1;
        view.prepare(&inv, Sort::default());
        assert!(!shown(&view, &inv).contains(&id(2)));
        view.hide_empty_system_folders(false);
        view.prepare(&inv, Sort::default());
        assert!(shown(&view, &inv).contains(&id(2)), "off again: back at once");
    }

    #[test]
    fn the_folders_above_a_worn_item_at_any_depth() {
        let mut inv = inventory();
        folder(&mut inv, 11, 7, -1, FetchState::Fetched);
        folder(&mut inv, 12, 11, -1, FetchState::Fetched);
        item(&mut inv, 40, 12, 13);
        item(&mut inv, 41, 12, 5);
        let worn = HashSet::from([id(40)]);
        assert_eq!(worn_folders(&inv, &worn), set(&[7, 11, 12]), "never the root");
        let both = HashSet::from([id(40), id(41)]);
        assert_eq!(worn_folders(&inv, &both), set(&[7, 11, 12]), "a shared chain, once");
    }

    #[test]
    fn a_link_to_a_worn_item_marks_nothing() {
        let mut inv = inventory();
        folder(&mut inv, 11, 7, -1, FetchState::Fetched);
        item(&mut inv, 40, 11, 13);
        // its links in the Current Outfit (6) and in a saved outfit (9)
        item(&mut inv, 41, 6, 24);
        item(&mut inv, 42, 9, 24);
        let worn = HashSet::from([id(40)]);
        assert_eq!(worn_folders(&inv, &worn), set(&[7, 11]));
        let links = HashSet::from([id(41), id(42)]);
        assert!(worn_folders(&inv, &links).is_empty(), "a link given as worn counts for nothing");
    }

    #[test]
    fn nothing_worn_marks_nothing() {
        let inv = inventory();
        assert!(worn_folders(&inv, &HashSet::new()).is_empty());
        let unknown = HashSet::from([id(777)]);
        assert!(worn_folders(&inv, &unknown).is_empty(), "an item not in the inventory");
    }

    #[test]
    fn the_roots_are_never_marked() {
        let mut inv = inventory();
        item(&mut inv, 50, 1, 6);
        assert!(
            worn_folders(&inv, &HashSet::from([id(50)])).is_empty(),
            "an item in the root marks nothing"
        );
        // an item of the Library, given as worn: its folder, never the
        // Library root
        folder(&mut inv, 91, 90, -1, FetchState::Fetched);
        item(&mut inv, 51, 91, 13);
        assert_eq!(worn_folders(&inv, &HashSet::from([id(51)])), set(&[91]));
    }

    #[test]
    fn a_folder_name_is_marked_for_a_folder_holding_a_worn_item_only() {
        // the decision of the explorer's tiles and of the folder column's
        // `entry_tinted_worn`
        let mut inv = inventory();
        folder(&mut inv, 11, 7, -1, FetchState::Fetched);
        item(&mut inv, 40, 11, 13);
        let worn = HashSet::from([id(40)]);
        let mut view = ViewCache::default();
        view.follow_worn(&inv, &worn, true);
        assert!(folder_holds_worn(&view, id(11), true));
        assert!(folder_holds_worn(&view, id(7), true), "at any depth");
        assert!(!folder_holds_worn(&view, id(3), true), "a folder without a worn item");
        assert!(
            !folder_holds_worn(&view, id(40), false),
            "the worn item's own tile is not this rule's"
        );
        view.follow_worn(&inv, &worn, false);
        assert!(!folder_holds_worn(&view, id(11), true), "the switch off");
    }

    #[test]
    fn the_folder_column_caret_leaves_hidden_subfolders_out_only_with_the_switch() {
        let mut inv = inventory();
        // an ordinary folder (11) whose only subfolder is an empty Textures
        // folder (12); another (13) with an ordinary subfolder too
        folder(&mut inv, 11, 7, -1, FetchState::Fetched);
        folder(&mut inv, 12, 11, 0, FetchState::Fetched);
        folder(&mut inv, 13, 7, -1, FetchState::Fetched);
        folder(&mut inv, 14, 13, 0, FetchState::Fetched);
        folder(&mut inv, 15, 13, -1, FetchState::Fetched);
        let caret = |view: &ViewCache, inv: &Inventory, n: u128| has_shown_subfolders(&inv.folders[&id(n)].children, view.hidden_folders());
        let mut view = ViewCache::default();
        view.prepare(&inv, Sort::default());
        // off: upstream's `!folder.children.is_empty()` for every folder
        assert!(view.hidden_folders().is_empty(), "off: nothing hidden, nothing computed");
        for (n, folder) in &inv.folders {
            assert_eq!(
                has_shown_subfolders(&folder.children, view.hidden_folders()),
                !folder.children.is_empty(),
                "{n}"
            );
        }
        view.hide_empty_system_folders(true);
        view.prepare(&inv, Sort::default());
        assert!(!caret(&view, &inv, 11), "only a hidden subfolder: no caret");
        assert!(caret(&view, &inv, 13), "a subfolder shown: its caret");
        assert!(caret(&view, &inv, 1), "the root lists other folders");
        // the Textures folder holds something: shown, and the caret is back
        item(&mut inv, 20, 12, 0);
        view.prepare(&inv, Sort::default());
        assert!(caret(&view, &inv, 11));
    }

    #[test]
    fn the_path_bar_lists_leave_hidden_folders_out_but_keep_the_path() {
        let mut inv = inventory();
        // the root's subfolders as the path bar lists them (breadcrumb.rs
        // subfolders: every folder, named)
        let listed = |inv: &Inventory| -> Vec<(Uuid, String)> {
            inv.folders[&inv.root]
                .children
                .iter()
                .map(|n| (*n, inv.folders[n].info.name.clone()))
                .collect()
        };
        let ids = |list: Vec<(Uuid, String)>| -> Vec<Uuid> { list.into_iter().map(|(n, _)| n).collect() };
        let mut view = ViewCache::default();
        view.prepare(&inv, Sort::default());
        assert_eq!(
            ids(path_bar_subfolders(listed(&inv), view.hidden_folders(), None)),
            ids(listed(&inv)),
            "off: the list as upstream"
        );
        view.hide_empty_system_folders(true);
        view.prepare(&inv, Sort::default());
        let shown = ids(path_bar_subfolders(listed(&inv), view.hidden_folders(), None));
        assert!(!shown.contains(&id(2)), "the empty Textures folder left out");
        assert_eq!(shown.len(), listed(&inv).len() - 1, "nothing else: {shown:?}");
        assert!(shown.contains(&id(4)) && shown.contains(&id(10)), "contents not known yet: listed");
        // the explorer inside the hidden folder: its parent's drop-down keeps it
        assert!(ids(path_bar_subfolders(listed(&inv), view.hidden_folders(), Some(id(2)))).contains(&id(2)));
        // it holds something: listed again
        item(&mut inv, 20, 2, 0);
        view.prepare(&inv, Sort::default());
        assert!(ids(path_bar_subfolders(listed(&inv), view.hidden_folders(), None)).contains(&id(2)));
    }

    #[test]
    fn the_explorer_tiles_get_the_switch_without_the_folder_column() {
        let inv = inventory();
        let shown = |view: &ViewCache| -> Vec<Uuid> { view.children_iter(inv.root, true, inv.lib_root).collect() };
        // a fresh view, nothing drawn before it: the switch still reaches it
        let mut view = ViewCache::default();
        prepare_view(&mut view, &inv, Sort::default(), true);
        assert!(!shown(&view).contains(&id(2)), "on: the empty Textures folder left out");
        prepare_view(&mut view, &inv, Sort::default(), false);
        assert!(shown(&view).contains(&id(2)), "off: as upstream");
        let mut upstream = ViewCache::default();
        upstream.prepare(&inv, Sort::default());
        assert_eq!(shown(&view), shown(&upstream), "off: the same list as upstream's view");
    }

    /// Every palette the viewer builds: the skin, high contrast, each colour
    /// blindness adaptation of both, a light and a coloured interface, and
    /// custom accents on a dark and a light interface.
    fn palettes() -> Vec<(String, Palette)> {
        use crate::colorblind::{Deficiency, Vision};
        use crate::interface_colors::{InterfaceColors, derive};
        let skin = crate::theme::Theme::default().skin_palette();
        let mut out = Vec::new();
        for (name, base) in [("skin", skin), ("high contrast", crate::high_contrast::palette())] {
            for d in Deficiency::ALL {
                out.push((format!("{name}, {d:?}"), crate::colorblind::palette(base, Vision::new(d, 1.0))));
            }
        }
        let light = InterfaceColors {
            surface: Some([0xF4, 0xF5, 0xF8, 255]),
            text: Some([0x1F, 0x24, 0x30, 255]),
            accent: None,
            teal: None,
        };
        let pink = InterfaceColors {
            accent: Some([0x14, 0xB8, 0xA6, 255]),
            surface: Some([0x3A, 0x24, 0x33, 255]),
            text: Some([0xFC, 0xE7, 0xF3, 255]),
            teal: None,
        };
        out.push(("light interface".into(), derive(skin, &light).0));
        out.push(("pink interface".into(), derive(skin, &pink).0));
        for [r, g, b] in [
            [0xEF, 0x44, 0x44],
            [0x22, 0xC5, 0x5E],
            [0xF5, 0x9E, 0x0B],
            [0x3B, 0x82, 0xF6],
            [0xEC, 0x48, 0x99],
            [0x14, 0xB8, 0xA6],
            [0x80, 0x80, 0x80],
        ] {
            for (name, colors) in [("dark", InterfaceColors::default()), ("light", light.clone())] {
                let chosen = InterfaceColors {
                    accent: Some([r, g, b, 255]),
                    ..colors
                };
                out.push((format!("{name}, accent #{r:02X}{g:02X}{b:02X}"), derive(skin, &chosen).0));
            }
        }
        out
    }

    fn hex(c: Color32) -> String {
        format!("#{:02X}{:02X}{:02X}", c.r(), c.g(), c.b())
    }

    fn hue_gap(a: f64, b: f64) -> f64 {
        let d = (a - b).rem_euclid(std::f64::consts::TAU);
        d.min(std::f64::consts::TAU - d)
    }

    #[test]
    fn the_worn_folders_colour_reads_on_every_palette() {
        use crate::interface_colors::{contrast, oklab, worn_folder_color, worn_folder_faces};
        let distance = |a: Color32, b: Color32| {
            let (x, y) = (oklab(a), oklab(b));
            ((x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2) + (x[2] - y[2]).powi(2)).sqrt()
        };
        for (name, p) in palettes() {
            let c = worn_folder_color(&p);
            eprintln!(
                "{name}: worn {} ink {} accent {} panel {} field {}: {:.2}:1 on the panel ({:.2} the text), {:.2}:1 on the fields",
                hex(c),
                hex(p.ink),
                hex(p.violet),
                hex(p.panel),
                hex(p.field),
                contrast(c, p.panel),
                contrast(p.ink, p.panel),
                contrast(c, p.field)
            );
            assert!(contrast(c, p.panel) >= 4.5, "{name}: {} on the panel", hex(c));
            assert!(contrast(c, p.field) >= 4.5, "{name}: {} on the fields", hex(c));
            for face in worn_folder_faces(&p) {
                assert!(contrast(c, face) >= 3.0, "{name}: {} on the row face {}", hex(c), hex(face));
            }
            assert!(
                distance(c, p.ink) >= 0.08,
                "{name}: {} too close to the text {}",
                hex(c),
                hex(p.ink)
            );
            assert!(
                distance(c, p.violet) >= 0.08,
                "{name}: {} too close to the accent {}",
                hex(c),
                hex(p.violet)
            );
        }
    }

    #[test]
    fn the_worn_folders_colour_is_the_mix_turned_a_quarter_away_from_danger() {
        use crate::interface_colors::{oklab, worn_folder_color};
        let hue = |lab: [f64; 3]| lab[2].atan2(lab[1]);
        let chroma = |lab: [f64; 3]| lab[1].hypot(lab[2]);
        let quarter = std::f64::consts::FRAC_PI_2;
        for (name, p) in palettes() {
            let (ink, accent) = (oklab(p.ink), oklab(p.violet));
            if chroma(accent) < 0.02 {
                // no hue to turn (the monochrome vision, a grey accent): a grey
                assert!(chroma(oklab(worn_folder_color(&p))) < 0.02, "{name}");
                continue;
            }
            let mix = [(ink[0] + accent[0]) / 2.0, (ink[1] + accent[1]) / 2.0, (ink[2] + accent[2]) / 2.0];
            let base = if chroma(mix) < 0.02 { hue(accent) } else { hue(mix) };
            let got = hue(oklab(worn_folder_color(&p)));
            // a quarter of the wheel from the mix, up to the rounding to 8 bits
            assert!(
                (hue_gap(got, base) - quarter).abs() < 0.07,
                "{name}: turned {:.1} degrees",
                hue_gap(got, base).to_degrees()
            );
            // on the side farther from the danger colour
            let danger = hue(oklab(p.danger));
            let other = hue_gap(base - quarter, danger).max(hue_gap(base + quarter, danger));
            assert!(hue_gap(got, danger) >= other - 0.07, "{name}: the side nearer the danger colour");
        }
        // the default skin: violet's mix turns toward cyan, away from red
        let skin = crate::theme::Theme::default().skin_palette();
        let c = worn_folder_color(&skin);
        assert!(c.b() > c.r() && c.g() > c.r(), "{}", hex(c));
    }

    #[test]
    fn the_worn_folders_colour_in_both_styles() {
        let p = crate::theme::Theme::default().skin_palette();
        let color = crate::interface_colors::worn_folder_color(&p);
        // Aurora's rows, tiles and folder column; the Legacy tree's rows
        assert_eq!(worn_folder_name_color(&p, true, false), Some(color));
        // the Legacy tree's selected row, the full accent: the selection's text
        assert_eq!(worn_folder_name_color(&p, true, true), None);
        // a folder without a worn item, or the switch off: as upstream
        assert_eq!(worn_folder_name_color(&p, false, false), None);
        // another palette, another colour (the memo follows the palette)
        let hc = crate::high_contrast::palette();
        assert_eq!(
            worn_folder_name_color(&hc, true, false),
            Some(crate::interface_colors::worn_folder_color(&hc))
        );
        assert_eq!(worn_folder_name_color(&p, true, false), Some(color));
    }

    /// The inventory object of a settings file, read as the viewer reads the
    /// file (`tolerant::from_value`), with the paths it had to leave out.
    fn inventory_of(inventory: &str) -> (super::super::view::InventoryPreferences, Vec<String>) {
        let file = serde_json::from_str(&format!(r#"{{"inventory": {inventory}}}"#)).expect("test JSON");
        let read = crate::tolerant::from_value::<crate::settings::Settings>(file, "settings.json").expect("a settings file");
        (read.value.inventory, read.dropped)
    }

    /// What the viewer writes back of the inventory preferences.
    fn saved(prefs: &super::super::view::InventoryPreferences) -> serde_json::Value {
        serde_json::to_value(prefs).expect("saved")
    }

    #[test]
    fn a_settings_file_of_the_bold_switch_keeps_it_on() {
        for on in [true, false] {
            let (prefs, dropped) = inventory_of(&format!(r#"{{"bold_worn_folders": {on}}}"#));
            assert!(dropped.is_empty(), "{dropped:?}");
            assert_eq!(prefs.mark_worn_folders, on);
            let saved = saved(&prefs);
            assert_eq!(saved["mark_worn_folders"], on);
            assert!(saved.get("bold_worn_folders").is_none(), "the first name is never written again");
        }
    }

    #[test]
    fn the_worn_folders_switch_reads_its_own_key() {
        for on in [true, false] {
            let (prefs, dropped) = inventory_of(&format!(r#"{{"mark_worn_folders": {on}}}"#));
            assert!(dropped.is_empty(), "{dropped:?}");
            assert_eq!(prefs.mark_worn_folders, on);
            assert_eq!(saved(&prefs)["mark_worn_folders"], on);
        }
    }

    #[test]
    fn both_names_of_the_worn_folders_switch_keep_the_inventory_preferences() {
        // a file written after going back to a build of the first name: both
        // keys, and another preference changed; the switch's own key wins
        for (mark, bold) in [(true, false), (false, true)] {
            let (prefs, dropped) = inventory_of(&format!(
                r#"{{"confirm_delete": false, "mark_worn_folders": {mark}, "bold_worn_folders": {bold}}}"#
            ));
            assert!(dropped.is_empty(), "nothing left out: {dropped:?}");
            assert_eq!(prefs.mark_worn_folders, mark);
            assert!(!prefs.confirm_delete, "the rest of the inventory object is kept");
            let saved = saved(&prefs);
            assert_eq!(saved["mark_worn_folders"], mark);
            assert!(saved.get("bold_worn_folders").is_none());
        }
    }

    #[test]
    fn no_worn_folders_switch_in_the_file_leaves_it_off() {
        let (prefs, dropped) = inventory_of("{}");
        assert!(dropped.is_empty(), "{dropped:?}");
        assert!(!prefs.mark_worn_folders);
        assert_eq!(prefs, super::super::view::InventoryPreferences::default());
        // a round trip keeps the preferences equal (nothing left in the
        // read-only fields)
        let on = super::super::view::InventoryPreferences {
            mark_worn_folders: true,
            ..Default::default()
        };
        let back: super::super::view::InventoryPreferences = serde_json::from_value(saved(&on)).expect("read back");
        assert_eq!(back, on);
    }
}
