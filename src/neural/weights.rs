//! The flat `.llvc` weights file written by `scripts/llvc-convert.py`.
//! Little-endian: `b"LLVC0001"`, u32 tensor count, then per tensor
//! u16 name length, name (utf-8), u8 ndim, u32 dims, f32 data (row-major).

use std::path::Path;

const MAGIC: &[u8; 8] = b"LLVC0001";

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

pub fn read_llvc(path: &Path) -> Result<Vec<Tensor>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let bad = || format!("{}: not an LLVC weights file", path.display());
    if b.len() < 12 || &b[..8] != MAGIC {
        return Err(bad());
    }
    let mut p = 8usize;
    let mut take = |n: usize| -> Result<&[u8], String> {
        let s = b
            .get(p..p.checked_add(n).ok_or_else(bad)?)
            .ok_or_else(bad)?;
        p += n;
        Ok(s)
    };
    let u32le = |s: &[u8]| u32::from_le_bytes(s.try_into().unwrap()) as usize;
    let count = u32le(take(4)?);
    let mut out = Vec::new();
    for _ in 0..count {
        let nl = u16::from_le_bytes(take(2)?.try_into().unwrap()) as usize;
        let name = String::from_utf8(take(nl)?.to_vec()).map_err(|_| bad())?;
        let nd = take(1)?[0] as usize;
        let mut shape = Vec::with_capacity(nd);
        for _ in 0..nd {
            shape.push(u32le(take(4)?));
        }
        let n = shape
            .iter()
            .try_fold(1usize, |a, &d| a.checked_mul(d))
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(bad)?;
        let data = take(n)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        out.push(Tensor { name, shape, data });
    }
    Ok(out)
}

/// Writes to `path.tmp`, then renames over `path`.
pub fn write_llvc(path: &Path, t: &[Tensor]) -> Result<(), String> {
    let mut b = Vec::new();
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&(t.len() as u32).to_le_bytes());
    for x in t {
        let nl = u16::try_from(x.name.len()).map_err(|_| format!("name too long: {}", x.name))?;
        b.extend_from_slice(&nl.to_le_bytes());
        b.extend_from_slice(x.name.as_bytes());
        b.push(u8::try_from(x.shape.len()).map_err(|_| "too many dims".to_string())?);
        for &d in &x.shape {
            b.extend_from_slice(&(d as u32).to_le_bytes());
        }
        if x.shape.iter().product::<usize>() != x.data.len() {
            return Err(format!("{}: shape does not match data", x.name));
        }
        for v in &x.data {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp);
    std::fs::write(&tmp, &b).map_err(|e| format!("{}: {e}", tmp.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<Tensor> {
        vec![
            Tensor {
                name: "a.weight".into(),
                shape: vec![2, 3],
                data: vec![1.0, -2.5, 3.0, 4.0, 0.0, 6.5],
            },
            Tensor {
                name: "b".into(),
                shape: vec![1],
                data: vec![0.25],
            },
        ]
    }

    fn tmpdir() -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!(
            "sv-weights-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn roundtrip_llvc() {
        let p = tmpdir().join("rt.llvc");
        write_llvc(&p, &sample()).unwrap();
        assert!(!p.with_extension("llvc.tmp").exists());
        assert_eq!(read_llvc(&p).unwrap(), sample());
    }

    #[test]
    fn truncated_llvc_is_error() {
        let d = tmpdir();
        let p = d.join("full.llvc");
        write_llvc(&p, &sample()).unwrap();
        let b = std::fs::read(&p).unwrap();
        let cut = d.join("cut.llvc");
        // Cut in the middle of the first tensor's data.
        std::fs::write(&cut, &b[..8 + 4 + 2 + 8 + 1 + 8 + 5]).unwrap();
        assert!(read_llvc(&cut).is_err());
    }
}
