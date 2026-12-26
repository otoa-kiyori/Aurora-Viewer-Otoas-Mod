// aurora-local-patch: cef-system-dns-module
//! Which resolver the embedded browser uses. By default it is the browser's
//! own DNS client: with the system resolver, names are looked up by another
//! process than the one that connects, so a per-program firewall can no longer
//! match its name rules and in-world video stalls. A folder seeded for the
//! system resolver earlier (a kept profile lasts between runs) is put back.
//!
//! `AURORA_CEF_SYSTEM_DNS=1` turns the system resolver on for a launch.
//!
//! UNVERIFIED for this CEF build: the Chromium keys, and that it reads
//! `Local State` at the root of the folder the plugin gives it.

use serde_json::{Map, Value, json};
use std::path::Path;
use std::sync::OnceLock;

/// Chromium's browser-wide preferences, at the root of its user data.
const FILE: &str = "Local State";

/// Whether this launch asked for the system resolver.
static SYSTEM: OnceLock<bool> = OnceLock::new();

/// Have every browser's folder seeded, or put back, before it starts.
pub fn register() {
    let asked = std::env::var_os("AURORA_CEF_SYSTEM_DNS").is_some_and(|v| v == "1");
    if *SYSTEM.get_or_init(|| asked) {
        log::info!("web: the browser will use the system resolver (AURORA_CEF_SYSTEM_DNS=1)");
    }
    let _ = aurora_media::media::BROWSER_FOLDER_SEED.set(seed);
}

/// What became of a folder's file.
#[derive(Debug, PartialEq)]
enum Outcome {
    Written,
    Unchanged,
    /// Not what Chromium writes, untouched.
    NotUnderstood,
}

fn seed(dir: &Path) {
    let system = SYSTEM.get() == Some(&true);
    match write(dir, system) {
        Ok(Outcome::Written) if system => log::info!("web: browser set to use the system resolver"),
        Ok(Outcome::Written) => log::info!("web: browser put back to its own DNS client"),
        Ok(Outcome::Unchanged) => {}
        Ok(Outcome::NotUnderstood) => log::warn!("web: the browser's Local State is not understood, left as it is"),
        Err(e) => log::warn!("web: the browser's Local State was not seeded ({e})"),
    }
}

/// Our keys set in `dir`'s file (`system`) or taken out of it, every other one
/// kept.
fn write(dir: &Path, system: bool) -> std::io::Result<Outcome> {
    let path = dir.join(FILE);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => Some(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e),
    };
    let new = if system {
        merged(text.as_deref())
    } else {
        // no file: nothing was ever seeded, and none is made
        let Some(text) = text else {
            return Ok(Outcome::Unchanged);
        };
        match restored(&text) {
            Some(None) => return Ok(Outcome::Unchanged),
            Some(new) => new,
            None => None,
        }
    };
    let Some(new) = new else {
        return Ok(Outcome::NotUnderstood);
    };
    std::fs::create_dir_all(dir)?;
    // whole or not at all
    let tmp = dir.join("Local State.aurora");
    std::fs::write(&tmp, new)?;
    std::fs::rename(&tmp, &path)?;
    Ok(Outcome::Written)
}

/// The values that send lookups to the system resolver.
fn ours() -> [(&'static str, &'static str, Value); 3] {
    [
        ("async_dns", "enabled", json!(false)),
        ("async_dns", "additional_dns_query_types_enabled", json!(false)),
        ("dns_over_https", "mode", json!("off")),
    ]
}

/// `text` (None: no file yet) with our keys set.
fn merged(text: Option<&str>) -> Option<String> {
    let mut state = match text {
        Some(text) => serde_json::from_str(text).ok()?,
        None => Value::Object(Map::new()),
    };
    let root = state.as_object_mut()?;
    for (section, key, value) in ours() {
        root.entry(section)
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut()?
            .insert(key.to_string(), value);
    }
    Some(state.to_string())
}

/// `text` without our values. None: not understood. Some(None): none of them
/// is there. A key with another value is not ours and stays.
fn restored(text: &str) -> Option<Option<String>> {
    let mut state: Value = serde_json::from_str(text).ok()?;
    let root = state.as_object_mut()?;
    let mut changed = false;
    for (section, key, value) in ours() {
        let Some(map) = root.get_mut(section).and_then(Value::as_object_mut) else {
            continue;
        };
        if map.get(key) != Some(&value) {
            continue;
        }
        map.remove(key);
        changed = true;
        // only a section emptied here goes
        if map.is_empty() {
            root.remove(section);
        }
    }
    Some(changed.then(|| state.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeding_and_undoing_touch_only_our_values() {
        let dir = std::env::temp_dir().join(format!("aurora-system-dns-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let run = |system| write(&dir, system).expect("write");
        let read = || std::fs::read_to_string(dir.join(FILE)).expect("Local State");
        let parsed = || serde_json::from_str::<Value>(&read()).expect("json");
        let put = |text: &str| std::fs::write(dir.join(FILE), text).expect("put");

        assert_eq!(run(false), Outcome::Unchanged);
        assert!(!dir.join(FILE).exists());

        assert_eq!(run(true), Outcome::Written);
        put(r#"{"async_dns":{"other":1},"profile":{"kept":true}}"#);
        assert_eq!(run(true), Outcome::Written);
        assert_eq!(
            parsed(),
            json!({
                "async_dns": {"other": 1, "enabled": false, "additional_dns_query_types_enabled": false},
                "dns_over_https": {"mode": "off"},
                "profile": {"kept": true},
            })
        );

        assert_eq!(run(false), Outcome::Written);
        assert_eq!(parsed(), json!({"async_dns": {"other": 1}, "profile": {"kept": true}}));
        assert_eq!(run(false), Outcome::Unchanged);

        let theirs = r#"{"async_dns":{"enabled":true},"dns_over_https":{"mode":"secure"}}"#;
        put(theirs);
        assert_eq!(run(false), Outcome::Unchanged);
        assert_eq!(read(), theirs);

        put("{broken");
        for system in [true, false] {
            assert_eq!(run(system), Outcome::NotUnderstood);
            assert_eq!(read(), "{broken");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}
