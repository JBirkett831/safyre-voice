//! Neural voice conversion.

pub mod fetch;
pub mod llvc;
pub mod pth;
pub mod resample;
pub mod weights;

use std::path::PathBuf;

/// The two released LLVC checkpoints (with / without the conv prenet).
pub const MODEL_NAMES: [&str; 2] = ["llvc", "llvc_nc"];

/// Where converted `.llvc` weights live: `$XDG_DATA_HOME` (if non-empty) or
/// `$HOME/.local/share`, then `safyre-voice/models`.
pub fn models_dir() -> PathBuf {
    if let Some(x) = std::env::var_os("XDG_DATA_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(x).join("safyre-voice").join("models");
    }
    let home = std::env::var_os("HOME").unwrap_or_else(|| ".".into());
    PathBuf::from(home)
        .join(".local")
        .join("share")
        .join("safyre-voice")
        .join("models")
}

pub fn model_path(name: &str) -> PathBuf {
    models_dir().join(format!("{name}.llvc"))
}
