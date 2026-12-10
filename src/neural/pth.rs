//! Strict reader for PyTorch `.pth` checkpoints (zip of stored entries plus a
//! pickle). This is NOT a general unpickler: it interprets a fixed whitelist of
//! opcodes and three globals, and rejects anything else anywhere in the
//! stream. Nothing is ever executed. Only the top-level `"model"` state dict
//! is returned, in pickle order.

use super::weights::Tensor;
use std::collections::HashMap;
use std::path::Path;
use std::rc::Rc;

const MAX_PICKLE: usize = 64 << 20;
const MAX_DIMS: usize = 8;
/// Container nesting limit (real state dicts are ~4 deep); keeps drop/recursion shallow.
const MAX_DEPTH: u32 = 64;
/// Cap on the pickle value stack, MARK stack and memo.
const MAX_ITEMS: usize = 1_000_000;

pub fn read_pth(path: &Path) -> Result<Vec<Tensor>, String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    read_pth_bytes(&b).map_err(|e| format!("{}: {e}", path.display()))
}

// ---------------------------------------------------------------- zip

struct Entry {
    start: usize,
    len: usize,
}

fn le16(b: &[u8], p: usize) -> Result<usize, String> {
    let s = b
        .get(p..p.checked_add(2).ok_or("truncated zip")?)
        .ok_or("truncated zip")?;
    Ok(u16::from_le_bytes([s[0], s[1]]) as usize)
}

fn le32(b: &[u8], p: usize) -> Result<usize, String> {
    let s = b
        .get(p..p.checked_add(4).ok_or("truncated zip")?)
        .ok_or("truncated zip")?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize)
}

fn read_zip(b: &[u8]) -> Result<HashMap<String, Entry>, String> {
    // End of central directory: last 22+comment bytes.
    if b.len() < 22 {
        return Err("not a zip file (too short)".into());
    }
    let lo = b.len().saturating_sub(22 + 65535);
    let eocd = (lo..=b.len() - 22)
        .rev()
        .find(|&i| b[i..i + 4] == [0x50, 0x4b, 0x05, 0x06])
        .ok_or("not a zip file (no end of central directory)")?;
    let count = le16(b, eocd + 10)?;
    let cd_off = le32(b, eocd + 16)?;
    if count == 0xFFFF || cd_off == 0xFFFF_FFFF {
        return Err("zip64 archives are not supported".into());
    }
    let mut out = HashMap::new();
    let mut p = cd_off;
    for _ in 0..count {
        if b.get(p..p.saturating_add(4)) != Some(&[0x50, 0x4b, 0x01, 0x02][..]) {
            return Err("bad zip central directory".into());
        }
        let flags = le16(b, p + 8)?;
        let method = le16(b, p + 10)?;
        let csize = le32(b, p + 20)?;
        let usize_ = le32(b, p + 24)?;
        let nlen = le16(b, p + 28)?;
        let elen = le16(b, p + 30)?;
        let clen = le16(b, p + 32)?;
        let lh = le32(b, p + 42)?;
        let name_end = p.checked_add(46 + nlen).ok_or("truncated zip")?;
        let name = b.get(p + 46..name_end).ok_or("truncated zip")?;
        let name = String::from_utf8(name.to_vec()).map_err(|_| "bad zip entry name")?;
        if method != 0 {
            return Err(format!(
                "zip entry {name}: compression method {method} not supported"
            ));
        }
        if flags & 1 != 0 {
            return Err(format!("zip entry {name}: encrypted"));
        }
        if csize != usize_ || csize == 0xFFFF_FFFF {
            return Err(format!("zip entry {name}: bad size"));
        }
        if b.get(lh..lh.saturating_add(4)) != Some(&[0x50, 0x4b, 0x03, 0x04][..]) {
            return Err(format!("zip entry {name}: bad local header"));
        }
        let start = lh
            .checked_add(30 + le16(b, lh + 26)? + le16(b, lh + 28)?)
            .ok_or("truncated zip")?;
        let end = start.checked_add(csize).ok_or("truncated zip")?;
        if end > b.len() {
            return Err(format!("zip entry {name}: truncated"));
        }
        if out
            .insert(name.clone(), Entry { start, len: csize })
            .is_some()
        {
            return Err(format!("duplicate zip entry {name}"));
        }
        p = name_end
            .checked_add(elen)
            .and_then(|v| v.checked_add(clen))
            .ok_or("truncated zip")?;
    }
    Ok(out)
}

// ---------------------------------------------------------------- pickle

#[derive(Clone, Copy, PartialEq)]
enum Glob {
    OrderedDict,
    FloatStorage,
    Rebuild,
}

#[derive(Clone)]
enum V {
    None,
    Bool,
    Int(i64),
    Float,
    Str(Rc<str>),
    Tuple(Rc<Vec<V>>, u32),
    List(Vec<V>, u32),
    Dict(Vec<(V, V)>, u32),
    Global(Glob),
    Storage(Rc<str>),
    Tensor(Rc<TensorRef>),
}

struct TensorRef {
    key: Rc<str>,
    offset: usize,
    shape: Vec<usize>,
}

fn kind(v: &V) -> &'static str {
    match v {
        V::None => "None",
        V::Bool => "bool",
        V::Int(_) => "int",
        V::Float => "float",
        V::Str(_) => "str",
        V::Tuple(..) => "tuple",
        V::List(..) => "list",
        V::Dict(..) => "dict",
        V::Global(_) => "global",
        V::Storage(_) => "storage",
        V::Tensor(_) => "tensor",
    }
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let e = self.p.checked_add(n).ok_or("truncated pickle")?;
        let s = self.b.get(self.p..e).ok_or("truncated pickle")?;
        self.p = e;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn line(&mut self) -> Result<&'a str, String> {
        let rest = &self.b[self.p..];
        let n = rest
            .iter()
            .position(|&c| c == b'\n')
            .ok_or("truncated pickle")?;
        self.p += n + 1;
        std::str::from_utf8(&rest[..n]).map_err(|_| "bad text in pickle".to_string())
    }
}

fn depth(v: &V) -> u32 {
    match v {
        V::Tuple(_, d) | V::List(_, d) | V::Dict(_, d) => *d,
        _ => 0,
    }
}

fn tuple(v: Vec<V>) -> Result<V, String> {
    let d = 1 + v.iter().map(depth).max().unwrap_or(0);
    if d > MAX_DEPTH {
        return Err("pickle nesting too deep".into());
    }
    Ok(V::Tuple(Rc::new(v), d))
}

fn pop(st: &mut Vec<V>) -> Result<V, String> {
    st.pop().ok_or_else(|| "pickle stack underflow".to_string())
}

fn to_usize(v: &V) -> Result<usize, String> {
    match v {
        V::Int(i) if *i >= 0 => Ok(*i as usize),
        _ => Err("expected a non-negative integer in pickle".into()),
    }
}

fn int_tuple(v: &V) -> Result<Vec<usize>, String> {
    match v {
        V::Tuple(t, _) if t.len() <= MAX_DIMS => t.iter().map(to_usize).collect(),
        _ => Err("expected a short tuple of integers in pickle".into()),
    }
}

fn reduce(f: V, args: V) -> Result<V, String> {
    let V::Tuple(a, _) = args else {
        return Err("REDUCE arguments are not a tuple".into());
    };
    match f {
        V::Global(Glob::OrderedDict) if a.is_empty() => Ok(V::Dict(Vec::new(), 1)),
        V::Global(Glob::Rebuild) if a.len() >= 4 => {
            let V::Storage(key) = &a[0] else {
                return Err("_rebuild_tensor_v2: first argument is not a storage".into());
            };
            let offset = to_usize(&a[1])?;
            let shape = int_tuple(&a[2])?;
            let stride = int_tuple(&a[3])?;
            if shape.len() != stride.len() {
                return Err("_rebuild_tensor_v2: shape/stride rank mismatch".into());
            }
            let n = shape
                .iter()
                .try_fold(1usize, |x, &d| x.checked_mul(d))
                .ok_or("tensor too large")?;
            let mut acc = 1usize;
            let mut contiguous = true;
            for (d, s) in shape.iter().zip(&stride).rev() {
                contiguous &= *s == acc;
                acc = acc.saturating_mul(*d);
            }
            if n > 1 && !contiguous {
                return Err("non-contiguous tensor".into());
            }
            Ok(V::Tensor(Rc::new(TensorRef {
                key: key.clone(),
                offset,
                shape,
            })))
        }
        _ => Err("unsupported call in pickle".into()),
    }
}

fn run_pickle(b: &[u8]) -> Result<V, String> {
    let mut r = Rd { b, p: 0 };
    let mut st: Vec<V> = Vec::new();
    let mut marks: Vec<usize> = Vec::new();
    // `None` marks a memoised mutable container (list/dict), which can't be shared.
    let mut memo: HashMap<u32, Option<V>> = HashMap::new();

    fn to_mark(st: &mut Vec<V>, marks: &mut Vec<usize>) -> Result<Vec<V>, String> {
        let m = marks.pop().ok_or("pickle: no MARK")?;
        if m > st.len() {
            return Err("pickle: bad MARK".into());
        }
        Ok(st.split_off(m))
    }
    fn put(memo: &mut HashMap<u32, Option<V>>, st: &[V], i: u32) -> Result<(), String> {
        let top = st.last().ok_or("pickle stack underflow")?;
        let e = match top {
            V::List(..) | V::Dict(..) => None,
            v => Some(v.clone()),
        };
        memo.insert(i, e);
        Ok(())
    }
    fn get(memo: &HashMap<u32, Option<V>>, st: &mut Vec<V>, i: u32) -> Result<(), String> {
        match memo.get(&i) {
            Some(Some(v)) => st.push(v.clone()),
            Some(None) => return Err("pickle: reference to a memoised list/dict".into()),
            None => return Err("pickle: BINGET of unset memo".into()),
        }
        Ok(())
    }

    loop {
        if st.len() > MAX_ITEMS || marks.len() > MAX_ITEMS || memo.len() > MAX_ITEMS {
            return Err("pickle too large".into());
        }
        let at = r.p;
        let op = r.u8()?;
        match op {
            0x80 => {
                let v = r.u8()?;
                if !(2..=5).contains(&v) {
                    return Err(format!("unsupported pickle protocol {v}"));
                }
            }
            b'.' => return st.pop().ok_or_else(|| "empty pickle".to_string()),
            b'(' => marks.push(st.len()),
            b'}' => st.push(V::Dict(Vec::new(), 1)),
            b']' => st.push(V::List(Vec::new(), 1)),
            b')' => st.push(tuple(Vec::new())?),
            b't' => {
                let v = to_mark(&mut st, &mut marks)?;
                st.push(tuple(v)?);
            }
            0x85..=0x87 => {
                let n = (op - 0x84) as usize;
                if st.len() < n {
                    return Err("pickle stack underflow".into());
                }
                let v = st.split_off(st.len() - n);
                st.push(tuple(v)?);
            }
            b's' | b'u' => {
                let items = if op == b's' {
                    let v = pop(&mut st)?;
                    let k = pop(&mut st)?;
                    vec![k, v]
                } else {
                    to_mark(&mut st, &mut marks)?
                };
                if items.len() % 2 != 0 {
                    return Err("pickle: odd SETITEMS".into());
                }
                let Some(V::Dict(d, dd)) = st.last_mut() else {
                    return Err("pickle: SETITEM on a non-dict".into());
                };
                let mut it = items.into_iter();
                while let (Some(k), Some(v)) = (it.next(), it.next()) {
                    *dd = (*dd).max(1 + depth(&k).max(depth(&v)));
                    d.push((k, v));
                }
                if *dd > MAX_DEPTH {
                    return Err("pickle nesting too deep".into());
                }
            }
            b'a' | b'e' => {
                let items = if op == b'a' {
                    vec![pop(&mut st)?]
                } else {
                    to_mark(&mut st, &mut marks)?
                };
                let Some(V::List(l, ld)) = st.last_mut() else {
                    return Err("pickle: APPEND on a non-list".into());
                };
                for x in &items {
                    *ld = (*ld).max(1 + depth(x));
                }
                if *ld > MAX_DEPTH {
                    return Err("pickle nesting too deep".into());
                }
                l.extend(items);
            }
            b'b' => {
                let _state = pop(&mut st)?;
                if !matches!(st.last(), Some(V::Dict(..))) {
                    return Err("pickle: BUILD on a non-dict".into());
                }
            }
            b'R' => {
                let args = pop(&mut st)?;
                let f = pop(&mut st)?;
                st.push(reduce(f, args)?);
            }
            b'c' => {
                let m = r.line()?;
                let n = r.line()?;
                let g = match (m, n) {
                    ("collections", "OrderedDict") => Glob::OrderedDict,
                    ("torch", "FloatStorage") => Glob::FloatStorage,
                    ("torch._utils", "_rebuild_tensor_v2") => Glob::Rebuild,
                    _ => return Err(format!("disallowed pickle global: {m} {n}")),
                };
                st.push(V::Global(g));
            }
            b'Q' => {
                let pid = pop(&mut st)?;
                let V::Tuple(t, _) = pid else {
                    return Err("pickle: bad persistent id".into());
                };
                match &t[..] {
                    [
                        V::Str(tag),
                        V::Global(Glob::FloatStorage),
                        V::Str(key),
                        V::Str(_),
                        V::Int(_),
                    ] if &**tag == "storage" => {
                        st.push(V::Storage(key.clone()));
                    }
                    _ => return Err("pickle: unsupported persistent id (only FloatStorage)".into()),
                }
            }
            b'q' => {
                let i = r.u8()? as u32;
                put(&mut memo, &st, i)?;
            }
            b'r' => {
                let i = r.u32()?;
                put(&mut memo, &st, i)?;
            }
            b'h' => {
                let i = r.u8()? as u32;
                get(&memo, &mut st, i)?;
            }
            b'j' => {
                let i = r.u32()?;
                get(&memo, &mut st, i)?;
            }
            b'J' => st.push(V::Int(r.u32()? as i32 as i64)),
            b'K' => st.push(V::Int(r.u8()? as i64)),
            b'M' => {
                let s = r.take(2)?;
                st.push(V::Int(u16::from_le_bytes([s[0], s[1]]) as i64));
            }
            b'G' => {
                r.take(8)?;
                st.push(V::Float);
            }
            b'X' => {
                let n = r.u32()? as usize;
                let s = std::str::from_utf8(r.take(n)?).map_err(|_| "bad utf-8 in pickle")?;
                st.push(V::Str(s.into()));
            }
            b'N' => st.push(V::None),
            0x89 => st.push(V::Bool),
            _ => {
                return Err(format!(
                    "disallowed pickle opcode 0x{op:02x} at offset {at}"
                ));
            }
        }
    }
}

// ---------------------------------------------------------------- glue

fn read_pth_bytes(b: &[u8]) -> Result<Vec<Tensor>, String> {
    let zip = read_zip(b)?;
    let mut pk = zip.keys().filter(|n| n.ends_with("/data.pkl"));
    let (Some(pkl), None) = (pk.next(), pk.next()) else {
        return Err("expected exactly one <prefix>/data.pkl in the archive".into());
    };
    let prefix = &pkl[..pkl.len() - "data.pkl".len()];
    let e = &zip[pkl];
    if e.len > MAX_PICKLE {
        return Err("data.pkl too large".into());
    }
    let top = run_pickle(&b[e.start..e.start + e.len])?;
    let V::Dict(top, _) = top else {
        return Err(format!(
            "checkpoint top level is a {}, not a dict",
            kind(&top)
        ));
    };
    let mut models = top
        .into_iter()
        .filter(|(k, _)| matches!(k, V::Str(s) if &**s == "model"))
        .map(|(_, v)| v);
    let model = models.next().ok_or("checkpoint has no \"model\" entry")?;
    if models.next().is_some() {
        return Err("checkpoint has duplicate \"model\" entries".into());
    }
    let V::Dict(model, _) = model else {
        return Err(format!("\"model\" is a {}, not a dict", kind(&model)));
    };
    if let Some(bo) = zip.get(&format!("{prefix}byteorder"))
        && &b[bo.start..bo.start + bo.len] != b"little"
    {
        return Err("checkpoint byteorder is not little-endian".into());
    }
    // Hostile pickles can reference one big storage many times; never emit more
    // floats than the archive file itself could hold.
    // (Entries may overlap in a hostile zip, so bound by the file size, not entry sizes.)
    let mut budget = b.len() / 4;
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::with_capacity(model.len().min(4096));
    for (k, v) in model {
        let V::Str(name) = k else {
            return Err("state dict key is not a string".into());
        };
        let V::Tensor(t) = v else {
            return Err(format!("{name}: a {}, not a tensor", kind(&v)));
        };
        if !seen.insert(name.clone()) {
            return Err(format!("duplicate tensor name {name}"));
        }
        let n: usize = t.shape.iter().product(); // checked at build time
        let sname = format!("{prefix}data/{}", t.key);
        let se = zip
            .get(&sname)
            .ok_or_else(|| format!("{name}: missing storage {sname}"))?;
        let lo = t.offset.checked_mul(4).ok_or("tensor offset overflow")?;
        let hi = t
            .offset
            .checked_add(n)
            .and_then(|x| x.checked_mul(4))
            .ok_or("tensor size overflow")?;
        budget = budget
            .checked_sub(n)
            .ok_or("tensors exceed the archive's total size")?;
        if hi > se.len {
            return Err(format!("{name}: storage {sname} too small"));
        }
        let raw = &b[se.start + lo..se.start + hi];
        let data = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        out.push(Tensor {
            name: name.to_string(),
            shape: t.shape.clone(),
            data,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural::{models_dir, weights::read_llvc};

    /// Minimal zip with stored/other-method entries (CRC is not checked).
    fn zip(entries: &[(&str, u16, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for (name, method, data) in entries {
            let off = out.len() as u32;
            let mut common = Vec::new();
            common.extend(20u16.to_le_bytes());
            common.extend(0u16.to_le_bytes());
            common.extend(method.to_le_bytes());
            common.extend([0u8; 4]);
            common.extend(0u32.to_le_bytes());
            common.extend((data.len() as u32).to_le_bytes());
            common.extend((data.len() as u32).to_le_bytes());
            common.extend((name.len() as u16).to_le_bytes());
            common.extend(0u16.to_le_bytes());
            out.extend(b"PK\x03\x04");
            out.extend(&common);
            out.extend(name.as_bytes());
            out.extend(*data);
            cd.extend(b"PK\x01\x02");
            cd.extend(20u16.to_le_bytes());
            cd.extend(&common);
            cd.extend(0u16.to_le_bytes());
            cd.extend(0u16.to_le_bytes());
            cd.extend(0u16.to_le_bytes());
            cd.extend(0u32.to_le_bytes());
            cd.extend(off.to_le_bytes());
            cd.extend(name.as_bytes());
        }
        let cd_off = out.len() as u32;
        out.extend(&cd);
        out.extend(b"PK\x05\x06\0\0\0\0");
        out.extend((entries.len() as u16).to_le_bytes());
        out.extend((entries.len() as u16).to_le_bytes());
        out.extend((cd.len() as u32).to_le_bytes());
        out.extend(cd_off.to_le_bytes());
        out.extend(0u16.to_le_bytes());
        out
    }

    fn with_pkl(pkl: &[u8]) -> Result<Vec<Tensor>, String> {
        read_pth_bytes(&zip(&[("x/data.pkl", 0, pkl)]))
    }

    fn s(t: &str) -> Vec<u8> {
        let mut v = vec![b'X'];
        v.extend((t.len() as u32).to_le_bytes());
        v.extend(t.as_bytes());
        v
    }

    /// {"model": OrderedDict([("w", tensor(storage "0", offset 1, shape (2,)))])}
    fn tiny_pickle() -> Vec<u8> {
        let mut p = vec![0x80, 2, b'}'];
        p.extend(s("model"));
        p.extend(b"ccollections\nOrderedDict\n)R(");
        p.extend(s("w"));
        p.extend(b"ctorch._utils\n_rebuild_tensor_v2\n((");
        p.extend(s("storage"));
        p.extend(b"ctorch\nFloatStorage\n");
        p.extend(s("0"));
        p.extend(s("cpu"));
        p.extend(b"K\x03tQK\x01K\x02\x85K\x01\x85\x89ccollections\nOrderedDict\n)RtRus.");
        p
    }

    #[test]
    fn reads_synthetic_checkpoint() {
        let mut st = Vec::new();
        for f in [9.0f32, 1.5, -2.0] {
            st.extend(f.to_le_bytes());
        }
        let z = zip(&[("x/data.pkl", 0, &tiny_pickle()), ("x/data/0", 0, &st)]);
        let t = read_pth_bytes(&z).unwrap();
        assert_eq!(
            t,
            vec![Tensor {
                name: "w".into(),
                shape: vec![2],
                data: vec![1.5, -2.0]
            }]
        );
        // storage too small
        let z = zip(&[("x/data.pkl", 0, &tiny_pickle()), ("x/data/0", 0, &st[..8])]);
        assert!(read_pth_bytes(&z).is_err());
    }

    #[test]
    fn rejects_foreign_global() {
        let e = with_pkl(b"\x80\x02cos\nsystem\nq\x00.").unwrap_err();
        assert!(e.contains("os system"), "{e}");
        // also deep inside an otherwise valid stream
        let mut p = tiny_pickle();
        p.splice(2..2, b"cbuiltins\neval\n0".iter().copied());
        assert!(with_pkl(&p).unwrap_err().contains("builtins eval"));
    }

    #[test]
    fn rejects_unknown_opcode() {
        let e = with_pkl(b"\x80\x02ios\nsystem\n.").unwrap_err();
        assert!(e.contains("opcode"), "{e}");
        assert!(with_pkl(b"\x80\x02\x88.").is_err()); // NEWTRUE not whitelisted
    }

    #[test]
    fn deep_nesting_errors_not_aborts() {
        let mut p = b"\x80\x02)".to_vec();
        p.extend(std::iter::repeat_n(0x85u8, 1_000_000));
        p.push(b'.');
        assert!(with_pkl(&p).unwrap_err().contains("deep"));
        let mut l = b"\x80\x02".to_vec();
        for _ in 0..100_000 {
            l.extend(b"]"); // stack of lists
        }
        for _ in 0..100_000 {
            l.extend(b"a"); // append top onto the one below: nests deeper each time
        }
        l.push(b'.');
        assert!(with_pkl(&l).unwrap_err().contains("deep"));
    }

    #[test]
    fn rejects_duplicates_and_floods() {
        // duplicate tensor name: splice a second ("w", tensor) pair via BINGET-free rebuild
        let one = tiny_pickle();
        let mut dup = one.clone();
        // before the final `u` (SETITEMS): repeat the key + tensor bytes
        let start = dup.windows(2).position(|w| w == b"X\x01").unwrap();
        let end = dup.len() - 3; // "RuS" tail: ...tR u s .
        let pair = dup[start..end].to_vec();
        dup.splice(end..end, pair);
        let st = [0u8; 12];
        let z = zip(&[("x/data.pkl", 0, &dup), ("x/data/0", 0, &st)]);
        assert!(read_pth_bytes(&z).unwrap_err().contains("duplicate"));
        // duplicate "model" key
        let mut p = vec![0x80, 2, b'}', b'('];
        for _ in 0..2 {
            p.extend(s("model"));
            p.push(b'}');
        }
        p.extend(b"u.");
        assert!(with_pkl(&p).unwrap_err().contains("duplicate"));
        // flood: same tensor under many names via memo, tiny archive
        let mut p = vec![0x80, 2, b'}'];
        p.extend(s("model"));
        p.extend(b"ccollections\nOrderedDict\n)R(");
        p.extend(s("a"));
        p.extend(b"ctorch._utils\n_rebuild_tensor_v2\n((");
        p.extend(s("storage"));
        p.extend(b"ctorch\nFloatStorage\n");
        p.extend(s("0"));
        p.extend(s("cpu"));
        p.extend(b"K\x03tQK\x00Kd\x85K\x01\x85\x89ccollections\nOrderedDict\n)RtRq\x07");
        for i in 0..50u8 {
            p.extend(s(&format!("n{i}")));
            p.extend(b"h\x07");
        }
        p.extend(b"us.");
        let z = zip(&[("x/data.pkl", 0, &p), ("x/data/0", 0, &[0u8; 400])]);
        assert!(read_pth_bytes(&z).unwrap_err().contains("exceed"));
    }

    #[test]
    fn aliased_zip_entries_cannot_inflate_budget() {
        // 100-float storage; two central entries (data/0, data/1) share one local header.
        let st = [0u8; 400];
        // pkl: one tensor of 100 floats from storage "0", aliased under 40 names
        let mut p = vec![0x80, 2, b'}'];
        p.extend(s("model"));
        p.extend(b"ccollections\nOrderedDict\n)R(");
        p.extend(s("a"));
        p.extend(b"ctorch._utils\n_rebuild_tensor_v2\n((");
        p.extend(s("storage"));
        p.extend(b"ctorch\nFloatStorage\n");
        p.extend(s("0"));
        p.extend(s("cpu"));
        p.extend(b"K\x64tQK\x00Kd\x85K\x01\x85\x89ccollections\nOrderedDict\n)RtRq\x07");
        for i in 0..40u8 {
            p.extend(s(&format!("n{i}")));
            p.extend(b"h\x07");
        }
        p.extend(b"us.");
        let mut z2 = zip(&[
            ("x/data.pkl", 0, &p),
            ("x/data/0", 0, &st),
            ("x/data/1", 0, &st),
        ]);
        let cds: Vec<usize> = (0..z2.len() - 4)
            .filter(|&i| z2[i..i + 4] == *b"PK\x01\x02")
            .collect();
        let off: [u8; 4] = z2[cds[1] + 42..cds[1] + 46].try_into().unwrap();
        z2[cds[2] + 42..cds[2] + 46].copy_from_slice(&off);
        assert!(read_pth_bytes(&z2).unwrap_err().contains("exceed"));
    }

    #[test]
    fn oversized_stacks_error() {
        let mut p = b"\x80\x02".to_vec();
        p.extend(std::iter::repeat_n(b')', 1_100_000));
        assert!(with_pkl(&p).unwrap_err().contains("too large"));
        let mut p = b"\x80\x02".to_vec();
        p.extend(std::iter::repeat_n(b'(', 1_100_000));
        assert!(with_pkl(&p).unwrap_err().contains("too large"));
        let mut p = b"\x80\x02)".to_vec();
        for i in 0..1_100_000u32 {
            p.push(b'r');
            p.extend(i.to_le_bytes());
        }
        assert!(with_pkl(&p).unwrap_err().contains("too large"));
    }

    #[test]
    fn rejects_compressed_entry() {
        let z = zip(&[("x/data.pkl", 8, b"\x80\x02N.")]);
        assert!(read_pth_bytes(&z).unwrap_err().contains("compression"));
    }

    #[test]
    fn malformed_input_errors_without_panic() {
        let good = zip(&[
            ("x/data.pkl", 0, &tiny_pickle()),
            ("x/data/0", 0, &[0u8; 12]),
        ]);
        assert!(read_pth_bytes(&good).is_ok());
        for n in 0..good.len() {
            assert!(read_pth_bytes(&good[..n]).is_err(), "prefix {n}");
        }
        let pk = tiny_pickle();
        for n in 0..pk.len() {
            assert!(with_pkl(&pk[..n]).is_err(), "pickle prefix {n}");
        }
        for junk in [
            &b"\x80\x02t."[..],
            b"\x80\x02.",
            b"\x80\x02h\x00.",
            b"\x80\x02(u.",
            b"\x80\x02}(KK\xffs.",
        ] {
            assert!(with_pkl(junk).is_err());
        }
    }

    #[test]
    fn matches_python_converter() {
        for name in crate::neural::MODEL_NAMES {
            let pth = models_dir().join(format!("{name}.pth"));
            let llvc = models_dir().join(format!("{name}.llvc"));
            if !pth.exists() || !llvc.exists() {
                eprintln!(
                    "skipped: {name}.pth/.llvc not in {}",
                    models_dir().display()
                );
                continue;
            }
            let a = read_pth(&pth).unwrap();
            let b = read_llvc(&llvc).unwrap();
            assert_eq!(a.len(), b.len(), "{name}");
            for (x, y) in a.iter().zip(&b) {
                assert_eq!(x.name, y.name);
                assert_eq!(x.shape, y.shape, "{}", x.name);
                assert!(
                    x.data
                        .iter()
                        .zip(&y.data)
                        .all(|(p, q)| p.to_bits() == q.to_bits())
                        && x.data.len() == y.data.len(),
                    "{}",
                    x.name
                );
            }
            eprintln!("{name}: {} tensors identical", a.len());
        }
    }
}
