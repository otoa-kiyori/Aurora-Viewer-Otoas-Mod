// aurora-local-patch: media-paste-system-clipboard-module
//! Linux: Paste on a media page types the system clipboard's text into the
//! focused field, as typed characters and never by script. The page, drawn
//! off screen, cannot read that clipboard itself, and `edit_paste` only gives
//! it what was copied inside it. Whichever was copied last is pasted. The
//! text is never logged or kept: it may be a password.

use super::keys;
use aurora_media::{EditCommand, MediaPlugin, Modifiers};
use std::cell::{Cell, RefCell};
use std::hash::{DefaultHasher, Hasher};
use winit::keyboard::KeyCode;

/// The most a paste types, in UTF-16 code units (one event each).
const MAX_UNITS: usize = 8192;

/// Hash and length of a clipboard text: enough to tell whether it changed.
type Print = (u64, usize);

thread_local! {
    /// The system clipboard's text, only while a key is handled ([`offer`]).
    static OFFERED: RefCell<Option<String>> = const { RefCell::new(None) };
    /// The system clipboard when a page was last told to cut or copy.
    static AT_PAGE_COPY: Cell<Option<Print>> = const { Cell::new(None) };
}

/// Forgets the offered text when dropped.
pub struct Offer;

impl Drop for Offer {
    fn drop(&mut self) {
        OFFERED.with_borrow_mut(|offered| *offered = None);
    }
}

/// For the handling of one key press: when it is Cut, Copy or Paste for a
/// page (`page`), `read` gets the system clipboard's text, held until the
/// returned value is dropped.
pub fn offer(page: bool, letter: Option<char>, code: KeyCode, mods: Modifiers, read: impl FnOnce() -> Option<String>) -> Offer {
    let wanted = match keys::edit_shortcut(letter, code, mods) {
        Some(EditCommand::Paste) => true,
        // noted only where the page gets the command
        Some(EditCommand::Cut | EditCommand::Copy) => keys::page_cuts(),
        _ => false,
    };
    if page && wanted {
        let text = read();
        OFFERED.with_borrow_mut(|offered| *offered = text);
    }
    Offer
}

/// Called for a command about to go to a page. True when the system
/// clipboard's text stands in for it: the command is then not sent.
pub(super) fn instead(p: &mut MediaPlugin, cmd: EditCommand, repeat: bool) -> bool {
    match cmd {
        EditCommand::Cut | EditCommand::Copy => {
            // the page's copy stays in the page: remember what the system
            // clipboard held then, to know whether it changed since
            AT_PAGE_COPY.set(OFFERED.with_borrow(|offered| offered.as_deref().map(fingerprint)));
            false
        }
        EditCommand::Paste => {
            let Some((text, units)) = OFFERED.with_borrow(|offered| to_type(offered.as_deref(), AT_PAGE_COPY.get())) else {
                return false;
            };
            // once per press: a held key would type it again and again
            if !repeat {
                if units > MAX_UNITS {
                    log::info!("media: pasted text cut to {MAX_UNITS} of {units} UTF-16 units");
                }
                keys::type_text(p, &text);
            }
            true
        }
        _ => false,
    }
}

fn fingerprint(text: &str) -> Print {
    let mut hasher = DefaultHasher::new();
    hasher.write(text.as_bytes());
    (hasher.finish(), text.len())
}

/// What a Paste types, with the length it had before the cap; None when the
/// page pastes its own copy (`edit_paste`): no system text, or unchanged
/// since the page's cut or copy.
fn to_type(system: Option<&str>, at_page_copy: Option<Print>) -> Option<(String, usize)> {
    let system = system?;
    if at_page_copy == Some(fingerprint(system)) {
        return None;
    }
    let mut text = String::new();
    let mut units = 0;
    // no control character, line ends included: one typed into a form field
    // can submit the form
    for c in system.chars().filter(|c| !c.is_control()) {
        units += c.len_utf16();
        if units <= MAX_UNITS {
            text.push(c);
        }
    }
    (!text.is_empty()).then_some((text, units))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paste_takes_whichever_was_copied_last() {
        let page = Some(fingerprint("copied before"));
        assert_eq!(to_type(Some("copied before"), page), None, "the page's own copy is newer");
        assert_eq!(to_type(None, page), None);
        assert_eq!(to_type(Some("\r\n"), None), None);
        assert_eq!(to_type(Some("made\tup\r\nwords\u{7f}\n"), page), Some(("madeupwords".into(), 11)));
        let long = "a".repeat(MAX_UNITS + 1);
        let cut = to_type(Some(&long), None).map(|(text, units)| (text.len(), units));
        assert_eq!(cut, Some((MAX_UNITS, MAX_UNITS + 1)));
    }
}
