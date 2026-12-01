//! Checks GitHub for a newer release. Copies installed by the Windows setup program can
//! download the new setup program and run it, either right away or when gltf-view exits.

use anyhow::{Context as _, Result, ensure};
use semver::Version;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::ffi::OsString;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::time::Duration;

/// Release asset name of the Windows setup program (`OutputBaseFilename` in packaging/windows/gltf-view.iss).
const SETUP_ASSET: &str = "gltf-view-windows-x64-setup.exe";

/// A release newer than this build.
#[derive(Clone, Debug)]
pub struct Release {
    pub version: Version,
    /// The release page on GitHub.
    pub page: String,
    /// Set when this copy can install the release itself.
    pub setup: Option<Setup>,
}

/// The release's setup program, and how to run it for this installation.
#[derive(Clone, Debug, PartialEq)]
pub struct Setup {
    url: String,
    size: u64,
    sha256: String,
    installed: Installed,
}

/// How the setup program installed the running copy.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Installed {
    CurrentUser,
    AllUsers,
}

/// A downloaded setup program, checked again against `sha256` before it runs.
#[derive(Clone, Debug)]
pub struct Downloaded {
    path: PathBuf,
    sha256: String,
    installed: Installed,
}

/// What happens once the setup program has installed the update.
pub enum Then {
    /// Nothing; gltf-view is exiting and the user starts it again later.
    Exit,
    /// gltf-view starts again, opening `open` if set.
    Relaunch { open: Option<PathBuf> },
}

/// Asks GitHub for the latest release. `Ok(None)` when this build is up to date.
pub fn check() -> Result<Option<Release>> {
    let repo = env!("CARGO_PKG_REPOSITORY").trim_start_matches("https://github.com/");
    let json = agent()
        .get(format!("https://api.github.com/repos/{repo}/releases/latest"))
        .header("Accept", "application/vnd.github+json")
        .call()
        .context("could not reach GitHub")?
        .body_mut()
        .read_to_string()?;
    let current = Version::parse(crate::VERSION).expect("Cargo.toml version is semver");
    parse_latest(&json, &current, installed())
}

/// Parses a GitHub `releases/latest` response into the release to offer, if it is newer than `current`.
fn parse_latest(json: &str, current: &Version, installed: Option<Installed>) -> Result<Option<Release>> {
    let release: Value = serde_json::from_str(json).context("GitHub sent an invalid release")?;
    let tag = release["tag_name"].as_str().context("release has no tag")?;
    let version = Version::parse(tag.trim_start_matches('v')).with_context(|| format!("release tag {tag} is not a version"))?;
    if version <= *current {
        return Ok(None);
    }
    let page = release["html_url"].as_str().context("release has no page")?.to_owned();
    let setup = installed.and_then(|installed| {
        let asset = release["assets"].as_array()?.iter().find(|a| a["name"] == SETUP_ASSET)?;
        Some(Setup {
            url: asset["browser_download_url"].as_str()?.to_owned(),
            size: asset["size"].as_u64()?,
            sha256: asset["digest"].as_str()?.strip_prefix("sha256:")?.to_owned(),
            installed,
        })
    });
    Ok(Some(Release { version, page, setup }))
}

impl Setup {
    /// Downloads the setup program, or reuses an earlier download, and checks its SHA-256.
    /// `progress` gets the downloaded fraction each time it passes another percent.
    pub fn download(&self, progress: impl Fn(f32)) -> Result<Downloaded> {
        let dir = std::env::temp_dir().join("gltf-view-update");
        // Named by content, so a copy of gltf-view that downloaded this release earlier left the same file.
        let path = dir.join(format!("{}.exe", self.sha256));
        if !path.exists() || sha256(&mut std::fs::File::open(&path)?, |_| Ok(()))? != self.sha256 {
            std::fs::create_dir_all(&dir)?;
            // Drop setup programs of other releases.
            for entry in std::fs::read_dir(&dir)?.flatten() {
                if !entry.file_name().to_string_lossy().starts_with(&self.sha256) {
                    let _ = std::fs::remove_file(entry.path());
                }
            }
            let part = dir.join(format!("{}.{}.part", self.sha256, std::process::id()));
            let mut file = std::fs::File::create(&part)?;
            let mut body = agent().get(&self.url).call().context("could not download the update")?.into_body().into_reader();
            let (mut received, mut percent) = (0, 0);
            let digest = sha256(&mut body, |chunk| {
                file.write_all(chunk)?;
                received += chunk.len() as u64;
                if received > self.size {
                    return Err(std::io::Error::other("the download is larger than the release says"));
                }
                let p = received * 100 / self.size.max(1);
                if p > percent {
                    percent = p;
                    progress(p as f32 / 100.0);
                }
                Ok(())
            })?;
            ensure!(digest == self.sha256, "the download is damaged (SHA-256 {digest}, expected {})", self.sha256);
            drop(file);
            std::fs::rename(&part, &path)?;
        }
        Ok(Downloaded { path, sha256: self.sha256.clone(), installed: self.installed })
    }
}

impl Downloaded {
    /// Checks the setup program again and starts it. gltf-view must exit right after: the
    /// setup program closes any copy still running before it replaces the files.
    pub fn run(&self, then: Then) -> Result<()> {
        // The file sits in the user's temp folder, maybe for hours, and an all-users update runs it
        // elevated. Hold it open without write sharing so it can't change between the check and the start.
        let mut file = std::fs::OpenOptions::new();
        file.read(true);
        #[cfg(windows)]
        std::os::windows::fs::OpenOptionsExt::share_mode(&mut file, 1 /* FILE_SHARE_READ */);
        let mut file = file.open(&self.path).context("the downloaded update is gone")?;
        ensure!(sha256(&mut file, |_| Ok(()))? == self.sha256, "the downloaded update changed on disk");
        std::process::Command::new(&self.path)
            .args(setup_args(self.installed, &then))
            .spawn()
            .context("could not start the setup program")?;
        Ok(())
    }
}

/// Command line for an unattended update with the Inno Setup program.
fn setup_args(installed: Installed, then: &Then) -> Vec<OsString> {
    let mode = match installed {
        Installed::CurrentUser => "/CURRENTUSER",
        Installed::AllUsers => "/ALLUSERS",
    };
    let mut args: Vec<OsString> = vec!["/SUPPRESSMSGBOXES".into(), "/NORESTART".into(), mode.into()];
    match then {
        Then::Exit => args.push("/VERYSILENT".into()),
        Then::Relaunch { open } => {
            // /SILENT shows only the progress window. /RELAUNCH and /OPEN are read by gltf-view.iss.
            args.extend(["/SILENT".into(), "/RELAUNCH".into()]);
            if let Some(open) = open {
                let mut arg = OsString::from("/OPEN=");
                arg.push(open);
                args.push(arg);
            }
        }
    }
    args
}

/// Reads `from` to the end, passing each chunk to `sink`, and returns the hex SHA-256.
fn sha256(from: &mut impl Read, mut sink: impl FnMut(&[u8]) -> std::io::Result<()>) -> Result<String> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0; 64 * 1024];
    loop {
        let n = from.read(&mut buf)?;
        if n == 0 {
            return Ok(format!("{:x}", hasher.finalize()));
        }
        hasher.update(&buf[..n]);
        sink(&buf[..n])?;
    }
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .https_only(true)
        .user_agent(concat!("gltf-view/", env!("CARGO_PKG_VERSION")))
        .timeout_connect(Some(Duration::from_secs(15)))
        .timeout_recv_response(Some(Duration::from_secs(30)))
        .timeout_per_read(Some(Duration::from_secs(30)))
        .build()
        .into()
}

/// How the setup program installed the running executable, if it did.
#[cfg(windows)]
fn installed() -> Option<Installed> {
    use winreg::RegKey;
    use winreg::enums::{HKEY_CURRENT_USER, HKEY_LOCAL_MACHINE};
    // Named by AppId in packaging/windows/gltf-view.iss; per-user installs write it to HKCU, all-users to HKLM.
    const KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\{6F1D2C3B-8E4A-4F5B-9C7D-2A1B3C4D5E6F}_is1";
    let exe_dir = std::env::current_exe().ok()?.parent()?.canonicalize().ok()?;
    [(HKEY_CURRENT_USER, Installed::CurrentUser), (HKEY_LOCAL_MACHINE, Installed::AllUsers)].into_iter().find_map(|(root, installed)| {
        let dir: String = RegKey::predef(root).open_subkey(KEY).ok()?.get_value("InstallLocation").ok()?;
        (std::path::Path::new(&dir).canonicalize().ok()? == exe_dir).then_some(installed)
    })
}

#[cfg(not(windows))]
fn installed() -> Option<Installed> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    const LATEST: &str = r#"{
        "tag_name": "v0.3.0",
        "html_url": "https://github.com/jasonbeverage/gltf-view/releases/tag/v0.3.0",
        "assets": [
            { "name": "gltf-view-windows-x64.zip", "size": 9, "digest": "sha256:aa",
              "browser_download_url": "https://example.com/zip" },
            { "name": "gltf-view-windows-x64-setup.exe", "size": 7889856, "digest": "sha256:87a3",
              "browser_download_url": "https://example.com/setup.exe" }
        ]
    }"#;

    fn v(s: &str) -> Version {
        Version::parse(s).unwrap()
    }

    #[test]
    fn newer_release_offers_its_setup_program() {
        let r = parse_latest(LATEST, &v("0.2.0"), Some(Installed::CurrentUser)).unwrap().unwrap();
        assert_eq!(r.version, v("0.3.0"));
        assert_eq!(r.page, "https://github.com/jasonbeverage/gltf-view/releases/tag/v0.3.0");
        assert_eq!(
            r.setup,
            Some(Setup {
                url: "https://example.com/setup.exe".into(),
                size: 7889856,
                sha256: "87a3".into(),
                installed: Installed::CurrentUser
            })
        );
    }

    #[test]
    fn same_or_older_release_is_not_offered() {
        assert!(parse_latest(LATEST, &v("0.3.0"), None).unwrap().is_none());
        assert!(parse_latest(LATEST, &v("0.4.0-beta.1"), None).unwrap().is_none());
    }

    #[test]
    fn prerelease_build_is_offered_the_final_release() {
        assert!(parse_latest(LATEST, &v("0.3.0-beta.1"), None).unwrap().is_some());
    }

    #[test]
    fn copies_not_installed_by_setup_only_get_the_release_page() {
        let r = parse_latest(LATEST, &v("0.2.0"), None).unwrap().unwrap();
        assert!(r.setup.is_none());
    }

    #[test]
    fn release_without_a_checksum_cannot_be_installed() {
        let json = LATEST.replace(r#""digest": "sha256:87a3","#, "");
        let r = parse_latest(&json, &v("0.2.0"), Some(Installed::CurrentUser)).unwrap().unwrap();
        assert!(r.setup.is_none());
    }

    #[test]
    fn setup_arguments() {
        let s = |args: Vec<OsString>| args.into_iter().map(|a| a.into_string().unwrap()).collect::<Vec<_>>().join(" ");
        assert_eq!(
            s(setup_args(Installed::CurrentUser, &Then::Exit)),
            "/SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /VERYSILENT"
        );
        assert_eq!(
            s(setup_args(Installed::AllUsers, &Then::Relaunch { open: Some(r"C:\My Models\a.glb".into()) })),
            r"/SUPPRESSMSGBOXES /NORESTART /ALLUSERS /SILENT /RELAUNCH /OPEN=C:\My Models\a.glb"
        );
        assert_eq!(
            s(setup_args(Installed::CurrentUser, &Then::Relaunch { open: None })),
            "/SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /SILENT /RELAUNCH"
        );
    }

    #[test]
    fn sha256_streams_through_the_sink() {
        let mut seen = Vec::new();
        let digest = sha256(&mut &b"abc"[..], |c| {
            seen.extend_from_slice(c);
            Ok(())
        })
        .unwrap();
        assert_eq!(digest, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
        assert_eq!(seen, b"abc");
    }
}
