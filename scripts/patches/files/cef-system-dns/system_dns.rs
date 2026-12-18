// aurora-local-patch: cef-system-dns-module
//! Experiment: the embedded browser resolves names through the system
//! resolver instead of its own DNS client, so that a per-application firewall
//! can tie each address it connects to with a name (it holds the others
//! behind a prompt, and the video stops meanwhile).
//!
//! UNVERIFIED for this CEF build: the Chromium keys, and that it reads
//! `Local State` at the root of the folder the plugin gives it.
//! `AURORA_CEF_SYSTEM_DNS=0` turns it off for a launch.

use serde_json::{Map, Value, json};
use std::path::Path;

/// Chromium's browser-wide preferences, at the root of its user data.
const FILE: &str = "Local State";

/// Have every browser's folder seeded before it starts.
pub fn register() {
    if std::env::var_os("AURORA_CEF_SYSTEM_DNS").is_some_and(|v| v == "0") {
        log::info!("web: the browser keeps its own DNS client (AURORA_CEF_SYSTEM_DNS=0)");
        return;
    }
    let _ = aurora_media::media::BROWSER_FOLDER_SEED.set(seed);
}

fn seed(dir: &Path) {
    match write(dir) {
        Ok(true) => log::info!("web: browser set to use the system resolver"),
        Ok(false) => log::warn!("web: the browser's Local State is not understood, left as it is"),
        Err(e) => log::warn!("web: the browser's Local State was not seeded ({e})"),
    }
}

/// Our keys set in `dir`'s file, every other one kept. Ok(false): a file
/// that is not what Chromium writes, untouched.
fn write(dir: &Path) -> std::io::Result<bool> {
    let path = dir.join(FILE);
    let text = match std::fs::read_to_string(&path) {
        Ok(text) => Some(text),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => return Err(e),
    };
    let Some(new) = merged(text.as_deref()) else {
        return Ok(false);
    };
    std::fs::create_dir_all(dir)?;
    // whole or not at all
    let tmp = dir.join("Local State.aurora");
    std::fs::write(&tmp, new)?;
    std::fs::rename(&tmp, &path)?;
    Ok(true)
}

/// `text` (None: no file yet) with our keys set.
fn merged(text: Option<&str>) -> Option<String> {
    let mut state = match text {
        Some(text) => serde_json::from_str(text).ok()?,
        None => Value::Object(Map::new()),
    };
    let root = state.as_object_mut()?;
    for (section, key, value) in [
        ("async_dns", "enabled", json!(false)),
        ("async_dns", "additional_dns_query_types_enabled", json!(false)),
        ("dns_over_https", "mode", json!("off")),
    ] {
        root.entry(section)
            .or_insert_with(|| Value::Object(Map::new()))
            .as_object_mut()?
            .insert(key.to_string(), value);
    }
    Some(state.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seeding_keeps_what_is_there_and_leaves_a_broken_file_alone() {
        let dir = std::env::temp_dir().join(format!("aurora-system-dns-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let read = || std::fs::read_to_string(dir.join(FILE)).expect("Local State");
        assert!(write(&dir).expect("no file yet"));
        std::fs::write(dir.join(FILE), r#"{"async_dns":{"other":1},"profile":{"kept":true}}"#).expect("old");
        assert!(write(&dir).expect("merge"));
        assert_eq!(
            serde_json::from_str::<Value>(&read()).expect("json"),
            json!({
                "async_dns": {"other": 1, "enabled": false, "additional_dns_query_types_enabled": false},
                "dns_over_https": {"mode": "off"},
                "profile": {"kept": true},
            })
        );
        std::fs::write(dir.join(FILE), "{broken").expect("broken");
        assert!(!write(&dir).expect("left alone"));
        assert_eq!(read(), "{broken");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
