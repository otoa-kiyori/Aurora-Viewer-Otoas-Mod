//! A folder shown in the system's file manager: the snapshot folder, the
//! logs, a report's files (local patch set).
// aurora-local-patch: open-folder-portal-module
//!
//! Elsewhere the system's opener is started for the folder, as before
//! ([`crate::open_path::open`]). On Linux the desktop portal is asked first
//! (`org.freedesktop.portal.OpenURI` on the session bus, as the import's
//! file picker asks `FileChooser`), and the opener is only what is tried
//! when the portal does not do it. The opener (`xdg-open`) hands the
//! folder to the desktop's own launcher as a child of the viewer, inside
//! whatever confines the viewer, and under a mandatory access control
//! profile that launcher can fail without a word: the button then does
//! nothing. The portal starts the file manager from the desktop's side,
//! outside the viewer's confinement.
//!
//! The portal takes a descriptor, not a path, and has two requests:
//! - `OpenFile` on a folder's descriptor opens that folder in the file
//!   manager (the program set for `inode/directory`): a folder alone;
//! - `OpenDirectory` on a file's descriptor shows the folder that holds
//!   the file, the file selected: a folder with a file to show in it, as
//!   Explorer's `/select` and Finder's `-R` do on the other systems.
//!   (`OpenDirectory` on a folder's own descriptor would show its parent
//!   with the folder selected, which is not what "Open folder" says.)
//!
//! The request is made on a thread of its own, so a slow bus never holds a
//! frame, and its answer (a `Response` signal) is waited for there: the
//! opener is started when the bus or the portal is missing, the call is
//! refused or the answer says it failed. Nothing is started twice: an
//! answer that the user closed the portal's question, or no answer in
//! time (the question may still be open), ends it there.

use std::path::Path;

/// Shows `folder` in the file manager; `file`, when it is given and still
/// there, is selected in its folder where the system can. Returns once the
/// request is on its way: what fails after that is written to the log.
pub fn open(folder: &Path, file: Option<&Path>) -> std::io::Result<()> {
    #[cfg(target_os = "linux")]
    {
        let ask = portal::Ask::of(folder, file);
        let opener = folder.to_owned();
        let asked = std::thread::Builder::new()
            .name("aurora-open-folder".into())
            .spawn(move || portal::show_or_open(&ask, &opener));
        match asked {
            Ok(_) => Ok(()),
            Err(error) => {
                log::warn!("open folder: no thread to ask the desktop portal ({error})");
                crate::open_path::open(folder)
            }
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = file;
        crate::open_path::open(folder)
    }
}

#[cfg(target_os = "linux")]
mod portal {
    use futures_lite::StreamExt;
    use std::collections::HashMap;
    use std::path::{Path, PathBuf};
    use std::time::Duration;
    use zbus::message::Type;
    use zbus::zvariant::{Fd, OwnedObjectPath, OwnedValue, Value};
    use zbus::{Connection, MatchRule, MessageStream, Proxy};

    const DESTINATION: &str = "org.freedesktop.portal.Desktop";
    const PATH: &str = "/org/freedesktop/portal/desktop";
    const OPEN_URI: &str = "org.freedesktop.portal.OpenURI";
    const REQUEST: &str = "org.freedesktop.portal.Request";

    /// How long the portal's answer is waited for. A file manager starts
    /// well within it; a portal that asks the user which program to use
    /// may take longer, and is left to it.
    const ANSWER_WAIT: Duration = Duration::from_secs(30);

    /// What the portal is asked.
    #[derive(Debug, Clone, PartialEq, Eq)]
    pub(super) enum Ask {
        /// `OpenFile` on the folder: the file manager opens it.
        Folder(PathBuf),
        /// `OpenDirectory` on the file: its folder is shown, the file selected.
        Item(PathBuf),
    }

    impl Ask {
        /// A file that is no longer there (deleted since it was saved), or
        /// that is no file, leaves the folder alone to open.
        pub(super) fn of(folder: &Path, file: Option<&Path>) -> Self {
            match file {
                Some(file) if file.is_file() => Self::Item(file.to_owned()),
                _ => Self::Folder(folder.to_owned()),
            }
        }

        fn method(&self) -> &'static str {
            match self {
                Self::Folder(_) => "OpenFile",
                Self::Item(_) => "OpenDirectory",
            }
        }

        /// What the descriptor given to the portal is opened on.
        fn path(&self) -> &Path {
            match self {
                Self::Folder(path) | Self::Item(path) => path,
            }
        }
    }

    /// What became of a request the portal took.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(super) enum Answer {
        Opened,
        /// The user closed the portal's question (which program to use).
        Dismissed,
        /// The portal could not do it.
        Failed(u32),
        /// No answer in time: the portal may still be asking.
        Waiting,
    }

    impl Answer {
        /// From the code of a `Response` signal: 0 success, 1 the user
        /// cancelled the interaction, 2 (or anything else) it ended some
        /// other way.
        fn of(code: u32) -> Self {
            match code {
                0 => Self::Opened,
                1 => Self::Dismissed,
                other => Self::Failed(other),
            }
        }

        /// Whether the system's opener is to be started instead.
        fn opener_needed(self) -> bool {
            matches!(self, Self::Failed(_))
        }
    }

    fn options(token: &str) -> HashMap<&'static str, Value<'_>> {
        HashMap::from([("handle_token", Value::from(token))])
    }

    /// Asks the portal on `bus` and waits up to `wait` for its answer.
    /// An error is a request the portal never took.
    async fn show_on(bus: &Connection, ask: &Ask, wait: Duration) -> anyhow::Result<Answer> {
        // read-only, close-on-exec; a folder opens this way too
        let target = std::fs::File::open(ask.path())?;
        let portal = Proxy::new(bus, DESTINATION, PATH, OPEN_URI).await?;
        // Listening before the call: a fast answer may come before the
        // call's own reply. The request's path is the one the call returns
        // (a portal may ignore the token).
        let rule = MatchRule::builder()
            .msg_type(Type::Signal)
            .sender(DESTINATION)?
            .interface(REQUEST)?
            .member("Response")?
            .build();
        let mut responses = MessageStream::for_match_rule(rule, bus, Some(16)).await?;
        let token = format!("aurora_open_{}", uuid::Uuid::new_v4().simple());
        // no parent window: the file manager is a window of its own
        let request: OwnedObjectPath = portal.call(ask.method(), &("", Fd::from(&target), options(&token))).await?;
        let answer = async {
            while let Some(message) = responses.next().await {
                let message = message?;
                if message.header().path() == Some(&*request) {
                    let (code, _): (u32, HashMap<String, OwnedValue>) = message.body().deserialize()?;
                    return Ok(Answer::of(code));
                }
            }
            Err(anyhow::anyhow!("the portal went away before its answer"))
        };
        let late = async {
            async_io::Timer::after(wait).await;
            Ok(Answer::Waiting)
        };
        futures_lite::future::or(answer, late).await
    }

    /// The whole of it, on the caller's thread: the portal asked on the
    /// session bus, and the system's opener started for `folder` when the
    /// portal did not open anything.
    pub(super) fn show_or_open(ask: &Ask, folder: &Path) {
        let asked = futures_lite::future::block_on(async { show_on(&Connection::session().await?, ask, ANSWER_WAIT).await });
        let failure = match asked {
            Ok(answer) if !answer.opener_needed() => {
                log::info!("open folder: the desktop portal's {} ended as {answer:?}", ask.method());
                return;
            }
            Ok(answer) => format!("{answer:?}"),
            Err(error) => error.to_string(),
        };
        log::warn!(
            "open folder: the desktop portal's {} did not show {} ({failure}); starting the system's opener",
            ask.method(),
            ask.path().display()
        );
        if let Err(error) = crate::open_path::open(folder) {
            log::warn!("open folder: {} not opened ({error})", folder.display());
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::os::fd::AsRawFd;
        use std::sync::{Arc, Mutex, PoisonError};
        use zbus::zvariant::OwnedFd;

        /// A folder of the test's own, with a file in it.
        struct Scratch(PathBuf);

        impl Scratch {
            fn new() -> Self {
                let dir = std::env::temp_dir().join(format!("aurora-open-folder-{}", uuid::Uuid::new_v4()));
                std::fs::create_dir_all(dir.join("photos")).expect("folder");
                std::fs::write(dir.join("photos").join("one.png"), b"png").expect("file");
                // (the portal names what a descriptor is of by its real path)
                Self(dir.canonicalize().expect("real path"))
            }
        }

        impl Drop for Scratch {
            fn drop(&mut self) {
                let _ = std::fs::remove_dir_all(&self.0);
            }
        }

        #[test]
        fn a_folder_is_opened_and_a_file_is_shown_in_its_folder() {
            let scratch = Scratch::new();
            let folder = scratch.0.join("photos");
            let file = folder.join("one.png");
            assert_eq!(Ask::of(&folder, None), Ask::Folder(folder.clone()));
            assert_eq!(Ask::of(&folder, Some(&file)), Ask::Item(file.clone()));
            // a file deleted since, or a folder given as the file: the folder alone
            assert_eq!(Ask::of(&folder, Some(&folder.join("gone.png"))), Ask::Folder(folder.clone()));
            assert_eq!(Ask::of(&folder, Some(&scratch.0)), Ask::Folder(folder.clone()));
            let opened = Ask::Folder(folder.clone());
            let shown = Ask::Item(file.clone());
            assert_eq!((opened.method(), opened.path()), ("OpenFile", folder.as_path()));
            assert_eq!((shown.method(), shown.path()), ("OpenDirectory", file.as_path()));
            // what the request stands on: a folder gives a descriptor as a file does
            assert!(std::fs::File::open(opened.path()).is_ok());
        }

        #[test]
        fn only_a_failure_starts_the_opener() {
            assert_eq!(Answer::of(0), Answer::Opened);
            assert_eq!(Answer::of(1), Answer::Dismissed);
            assert_eq!(Answer::of(2), Answer::Failed(2));
            assert_eq!(Answer::of(9), Answer::Failed(9));
            for (answer, opener) in [
                (Answer::Opened, false),
                // (the user said no to the portal's question: no second window)
                (Answer::Dismissed, false),
                (Answer::Waiting, false),
                (Answer::Failed(2), true),
            ] {
                assert_eq!(answer.opener_needed(), opener, "{answer:?}");
            }
            assert_eq!(options("aurora_open_fixture")["handle_token"], Value::from("aurora_open_fixture"));
        }

        /// A message bus of the test's own (dbus-daemon), gone with it;
        /// the same set-up as the session lock's bus tests.
        struct TestBus {
            daemon: std::process::Child,
            dir: PathBuf,
            address: String,
        }

        impl TestBus {
            /// None without dbus-daemon.
            fn start() -> Option<Self> {
                use std::io::BufRead;
                let dir = std::env::temp_dir().join(format!("aurora-open-folder-bus-{}", uuid::Uuid::new_v4()));
                std::fs::create_dir_all(&dir).ok()?;
                let config = dir.join("bus.conf");
                let rules = format!(
                    "<busconfig><type>session</type><listen>unix:dir={}</listen><auth>EXTERNAL</auth>\
                     <policy context=\"default\"><allow send_destination=\"*\" eavesdrop=\"true\"/>\
                     <allow eavesdrop=\"true\"/><allow own=\"*\"/></policy></busconfig>",
                    dir.display()
                );
                std::fs::write(&config, rules).ok()?;
                let daemon = std::process::Command::new("dbus-daemon")
                    .arg(format!("--config-file={}", config.display()))
                    .args(["--nofork", "--print-address"])
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::null())
                    .spawn();
                let Ok(mut daemon) = daemon else {
                    let _ = std::fs::remove_dir_all(&dir);
                    return None;
                };
                let mut address = String::new();
                if let Some(out) = daemon.stdout.take() {
                    let _ = std::io::BufReader::new(out).read_line(&mut address);
                }
                let bus = Self {
                    daemon,
                    dir,
                    address: address.trim().to_owned(),
                };
                (!bus.address.is_empty()).then_some(bus)
            }
        }

        impl Drop for TestBus {
            fn drop(&mut self) {
                let _ = self.daemon.kill();
                let _ = self.daemon.wait();
                let _ = std::fs::remove_dir_all(&self.dir);
            }
        }

        type Calls = Arc<Mutex<Vec<(&'static str, PathBuf)>>>;

        /// A portal that notes what it is asked and answers with `code`
        /// (None: it never answers).
        struct FakePortal {
            code: Option<u32>,
            calls: Calls,
        }

        impl FakePortal {
            /// As the real one: the request's path is made of the caller's
            /// bus name and its token, and what the descriptor is of is
            /// read from the descriptor itself.
            async fn take(
                &self,
                method: &'static str,
                fd: OwnedFd,
                mut options: HashMap<String, OwnedValue>,
                header: zbus::message::Header<'_>,
                bus: &Connection,
            ) -> zbus::fdo::Result<OwnedObjectPath> {
                let failed = |what: String| zbus::fdo::Error::Failed(what);
                let path = std::fs::read_link(format!("/proc/self/fd/{}", fd.as_raw_fd())).map_err(|e| failed(e.to_string()))?;
                let token = options.remove("handle_token").ok_or_else(|| failed("no handle_token".into()))?;
                let token = String::try_from(token).map_err(|e| failed(e.to_string()))?;
                let caller = header
                    .sender()
                    .map(|name| name.as_str().trim_start_matches(':').replace('.', "_"))
                    .unwrap_or_default();
                let request = format!("/org/freedesktop/portal/desktop/request/{caller}/{token}");
                self.calls.lock().unwrap_or_else(PoisonError::into_inner).push((method, path));
                if let Some(code) = self.code {
                    // before the call's reply, as a fast portal's answer may come
                    bus.emit_signal(
                        None::<&str>,
                        request.as_str(),
                        REQUEST,
                        "Response",
                        &(code, HashMap::<&str, Value<'_>>::new()),
                    )
                    .await
                    .map_err(|e| failed(e.to_string()))?;
                }
                OwnedObjectPath::try_from(request).map_err(|e| failed(e.to_string()))
            }
        }

        #[zbus::interface(name = "org.freedesktop.portal.OpenURI")]
        impl FakePortal {
            async fn open_file(
                &self,
                parent_window: &str,
                fd: OwnedFd,
                options: HashMap<String, OwnedValue>,
                #[zbus(header)] header: zbus::message::Header<'_>,
                #[zbus(connection)] bus: &Connection,
            ) -> zbus::fdo::Result<OwnedObjectPath> {
                assert_eq!(parent_window, "");
                self.take("OpenFile", fd, options, header, bus).await
            }

            async fn open_directory(
                &self,
                parent_window: &str,
                fd: OwnedFd,
                options: HashMap<String, OwnedValue>,
                #[zbus(header)] header: zbus::message::Header<'_>,
                #[zbus(connection)] bus: &Connection,
            ) -> zbus::fdo::Result<OwnedObjectPath> {
                assert_eq!(parent_window, "");
                self.take("OpenDirectory", fd, options, header, bus).await
            }
        }

        /// The request as the portal receives it, on a bus of the test's
        /// own with a portal of the test's own (no window opens): the
        /// method, the descriptor of the right thing, and each answer.
        #[test]
        fn the_portal_is_asked_with_a_descriptor_and_its_answer_is_read() {
            let Some(bus) = TestBus::start() else {
                eprintln!("no dbus-daemon: the open folder portal's bus test is skipped");
                return;
            };
            let scratch = Scratch::new();
            let folder = scratch.0.join("photos");
            let file = folder.join("one.png");
            futures_lite::future::block_on(async {
                let client = zbus::connection::Builder::address(bus.address.as_str())?.build().await?;
                let wait = Duration::from_secs(10);
                // no portal on the bus: an error, the opener's turn
                assert!(show_on(&client, &Ask::Folder(folder.clone()), wait).await.is_err());
                // what cannot be opened is not asked for at all
                assert!(show_on(&client, &Ask::Folder(folder.join("none")), wait).await.is_err());
                for (code, answer) in [
                    (Some(0), Answer::Opened),
                    (Some(1), Answer::Dismissed),
                    (Some(2), Answer::Failed(2)),
                    (None, Answer::Waiting),
                ] {
                    let calls = Calls::default();
                    let portal = FakePortal {
                        code,
                        calls: calls.clone(),
                    };
                    let service = zbus::connection::Builder::address(bus.address.as_str())?
                        .name(DESTINATION)?
                        .serve_at(PATH, portal)?
                        .build()
                        .await?;
                    // (the portal that never answers is waited for a moment only)
                    let wait = if code.is_some() { wait } else { Duration::from_millis(300) };
                    assert_eq!(show_on(&client, &Ask::Folder(folder.clone()), wait).await?, answer, "{code:?}");
                    assert_eq!(show_on(&client, &Ask::Item(file.clone()), wait).await?, answer, "{code:?}");
                    let calls = calls.lock().unwrap_or_else(PoisonError::into_inner).clone();
                    assert_eq!(calls, [("OpenFile", folder.clone()), ("OpenDirectory", file.clone())], "{code:?}");
                    service.release_name(DESTINATION).await?;
                    drop(service);
                }
                anyhow::Ok(())
            })
            .expect("the test bus answers");
        }
    }
}
