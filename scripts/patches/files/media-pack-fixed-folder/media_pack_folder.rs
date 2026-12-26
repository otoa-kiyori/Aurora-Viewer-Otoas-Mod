// aurora-local-patch: media-pack-fixed-folder-module
//! Where the media plugins pack is installed: one folder, [`CURRENT`],
//! whatever the pack's number. A per-application firewall identifies the
//! plugin programs by their real path, so that path must not change with the
//! pack (a real folder, not a link: a link is resolved to what it names).
//! The pack's number stays recorded inside (manifest, `archive.sha256`).

use crate::media_pack::claim;
use std::{fs, path::Path};

/// The folder of the installed pack, and the name of its lock
/// (`.in-use-current`).
pub const CURRENT: &str = "current";

/// The folder named by the highest pack number, as earlier viewers left it.
fn numbered(root: &Path) -> Option<String> {
    fs::read_dir(root)
        .ok()?
        .flatten()
        .filter(|e| e.file_type().is_ok_and(|t| t.is_dir()))
        .filter_map(|e| e.file_name().into_string().ok())
        .filter_map(|name| Some((name.parse::<u32>().ok()?, name)))
        .max()
        .map(|(_, name)| name)
}

/// A numbered folder becomes [`CURRENT`] when there is none, so that a pack
/// already there is not downloaded again. Left alone while a viewer uses it.
/// The usual completeness check then tells whether it is the wanted pack.
pub(crate) fn take_over(root: &Path) {
    let current = root.join(CURRENT);
    if current.exists() {
        return;
    }
    let Some(name) = numbered(root) else { return };
    // both held until the rename is done: no viewer uses the old folder, and
    // none replaces the new one meanwhile
    let Some(_old) = claim(root, &name) else { return };
    let Some(_new) = claim(root, CURRENT) else { return };
    match fs::rename(root.join(&name), &current) {
        Ok(()) => log::info!("media plugins: folder {name} renamed to {CURRENT}"),
        Err(e) => log::warn!("media plugins: folder {name} not renamed to {CURRENT}: {e}"),
    }
}

/// True when a downloaded pack could not be put in place: a viewer uses
/// [`CURRENT`], or a numbered folder could not be taken over (`take_over`
/// comes first).
pub(crate) fn blocked(root: &Path) -> bool {
    if root.join(CURRENT).exists() {
        claim(root, CURRENT).is_none()
    } else {
        numbered(root).is_some()
    }
}
