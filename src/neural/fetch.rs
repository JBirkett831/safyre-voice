//! Download an LLVC checkpoint, verify its checksum, convert to `.llvc`.

use super::{MODEL_NAMES, model_path, models_dir, pth, weights};
use sha2::{Digest, Sha256};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

const BASE: &str = "https://huggingface.co/KoeAI/llvc_models/resolve/main/models/checkpoints";
const SHA_LLVC: &str = "cceb7ab9621f84d62d283725ae3281cacb04f762d6a088fe3e97c1a29d4b8c0e";
const SHA_LLVC_NC: &str = "0e034098420b7bec24298b5473423c56d69dfa29546b08b212fc883688a9ae35";
const NOMINAL_BYTES: u64 = 39_000_000;

/// Download `name`, verify, convert; returns the `.llvc` path.
pub fn fetch(name: &str, progress: &mut dyn FnMut(u64, u64)) -> Result<PathBuf, String> {
    if !MODEL_NAMES.contains(&name) {
        return Err(format!(
            "unknown model '{name}' (expected one of {MODEL_NAMES:?})"
        ));
    }
    let sha = if name == "llvc" {
        SHA_LLVC
    } else {
        SHA_LLVC_NC
    };
    let url = format!("{BASE}/{name}/G_500000.pth");
    std::fs::create_dir_all(models_dir())
        .map_err(|e| format!("create {}: {e}", models_dir().display()))?;
    let dest = model_path(name);
    fetch_from(&url, sha, &dest, progress)?;
    Ok(dest)
}

struct RemoveOnDrop(PathBuf);
impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

/// curl options: a stalled or endless download ends in an error (no
/// connection in 20 s, under 1 kB/s for 30 s, over 60 MB). An https URL
/// may only redirect to https (tests use file:// URLs).
fn curl_args(url: &str) -> Vec<&'static str> {
    let mut a = vec![
        "--fail",
        "--location",
        "--silent",
        "--show-error",
        "--connect-timeout",
        "20",
        "--speed-limit",
        "1000",
        "--speed-time",
        "30",
        "--max-filesize",
        "60000000",
    ];
    if url.starts_with("https://") {
        a.extend(["--proto", "=https", "--proto-redir", "=https"]);
    }
    a
}

fn fetch_from(
    url: &str,
    sha256: &str,
    dest_llvc: &Path,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<(), String> {
    let stem = dest_llvc
        .file_stem()
        .and_then(|s| s.to_str())
        .ok_or("bad destination")?;
    let part = dest_llvc.with_file_name(format!("{stem}.pth.part"));
    let _guard = RemoveOnDrop(part.clone());
    let mut child = Command::new("curl")
        .args(curl_args(url))
        .arg("-o")
        .arg(&part)
        .arg(url)
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                "curl not found".to_string()
            } else {
                format!("curl: {e}")
            }
        })?;
    let status = loop {
        match child.try_wait().map_err(|e| format!("curl: {e}"))? {
            Some(s) => break s,
            None => {
                let n = std::fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
                progress(n, NOMINAL_BYTES);
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    };
    if !status.success() {
        let mut msg = String::new();
        if let Some(mut e) = child.stderr.take() {
            let _ = e.read_to_string(&mut msg);
        }
        return Err(format!("download failed: {}", msg.trim()));
    }
    let size = std::fs::metadata(&part)
        .map(|m| m.len())
        .map_err(|e| format!("{}: {e}", part.display()))?;
    progress(size, size);

    let mut f = std::fs::File::open(&part).map_err(|e| format!("{}: {e}", part.display()))?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("read {}: {e}", part.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let got: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if !got.eq_ignore_ascii_case(sha256) {
        return Err(format!("checksum mismatch (expected {sha256}, got {got})"));
    }
    let tensors = pth::read_pth(&part)?;
    weights::write_llvc(dest_llvc, &tensors)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("sv-fetch-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn bad_sha_leaves_nothing() {
        let src = tmp("bad-src");
        let dst = tmp("bad-dst");
        std::fs::write(src.join("x.pth"), b"hello").unwrap();
        let url = format!("file://{}", src.join("x.pth").display());
        let e = fetch_from(&url, SHA_LLVC, &dst.join("llvc.llvc"), &mut |_, _| {}).unwrap_err();
        assert!(e.contains("checksum"), "{e}");
        assert_eq!(std::fs::read_dir(&dst).unwrap().count(), 0);
        let _ = std::fs::remove_dir_all(src);
        let _ = std::fs::remove_dir_all(dst);
    }

    #[test]
    fn good_file_converts() {
        let pth = models_dir().join("llvc.pth");
        let reference = model_path("llvc");
        if !pth.exists() || !reference.exists() {
            eprintln!("skipped: local llvc weights not present");
            return;
        }
        let dst = tmp("good-dst");
        let url = format!("file://{}", pth.display());
        fetch_from(&url, SHA_LLVC, &dst.join("llvc.llvc"), &mut |_, _| {}).unwrap();
        let a = weights::read_llvc(&dst.join("llvc.llvc")).unwrap();
        let b = weights::read_llvc(&reference).unwrap();
        assert_eq!(a, b);
        assert_eq!(std::fs::read_dir(&dst).unwrap().count(), 1);
        let _ = std::fs::remove_dir_all(dst);
    }

    #[test]
    fn curl_args_bound_the_download() {
        let a = curl_args(&format!("{BASE}/llvc/G_500000.pth")).join(" ");
        for want in [
            "--connect-timeout 20",
            "--speed-limit 1000 --speed-time 30",
            "--max-filesize 60000000",
            "--proto =https --proto-redir =https",
        ] {
            assert!(a.contains(want), "{want} missing: {a}");
        }
        // local test files keep working
        let f = curl_args("file:///tmp/x.pth").join(" ");
        assert!(f.contains("--speed-time 30") && !f.contains("--proto"));
    }

    #[test]
    fn unknown_model_name() {
        assert!(fetch("foo", &mut |_, _| {}).is_err());
    }
}
