//! Neural voice conversion.

pub mod fetch;
pub mod llvc;
pub mod path;
pub mod pth;
pub mod resample;
pub mod weights;
pub mod worker;

use std::path::{Path, PathBuf};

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

/// Load checkpoint `name` (`<dir>/<name>.llvc`); a missing file says how
/// to get it.
pub fn load_model_from(dir: &Path, name: &str) -> Result<llvc::Llvc, String> {
    let path = dir.join(format!("{name}.llvc"));
    if !path.exists() {
        return Err(format!(
            "neural model {name} not found at {}; download it with `safyre-voice --fetch-model {name}`",
            path.display()
        ));
    }
    llvc::Llvc::load(&path)
}

/// Allocation counter for tests: counts allocations made on the calling
/// thread only (tests run in parallel).
#[cfg(test)]
pub(crate) mod test_alloc {
    thread_local! {
        static ALLOCS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    struct Counting;
    unsafe impl std::alloc::GlobalAlloc for Counting {
        unsafe fn alloc(&self, l: std::alloc::Layout) -> *mut u8 {
            let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
            unsafe { std::alloc::System.alloc(l) }
        }
        unsafe fn dealloc(&self, p: *mut u8, l: std::alloc::Layout) {
            unsafe { std::alloc::System.dealloc(p, l) }
        }
        unsafe fn realloc(&self, p: *mut u8, l: std::alloc::Layout, n: usize) -> *mut u8 {
            let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
            unsafe { std::alloc::System.realloc(p, l, n) }
        }
    }
    #[global_allocator]
    static A: Counting = Counting;

    /// Allocations made so far on this thread.
    pub fn count() -> usize {
        ALLOCS.with(|c| c.get())
    }
}
