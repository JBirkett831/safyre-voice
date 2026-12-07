//! LLVC (Koe AI, "Low-latency Real-time Voice Conversion on CPU", MIT) in
//! plain Rust: the streaming forward pass of `model.py`'s `Net` in eval mode
//! (no dropout) for the released 16 kHz checkpoints `llvc` (with the cached
//! conv prenet) and `llvc_nc` (without).
//!
//! One call converts `CHUNK` = 208 new samples (13 frames of L = 16) and
//! returns 208 output samples, exactly like `infer.py --stream` with
//! chunk_factor 1: each chunk is fed with the previous chunk's last 2·L
//! samples in front (the in_conv lookahead) and all context buffers carry over.
//! Activations are kept time-major (`[frame][channel]`).

use std::collections::HashMap;
use std::path::Path;

use super::weights::{Tensor, read_llvc};

pub const SR: u32 = 16000;
pub const L: usize = 16;
pub const FRAMES: usize = 13; // dec_chunk_size
pub const CHUNK: usize = FRAMES * L; // 208 samples = 13 ms
const ENC: usize = 512;
const DEC: usize = 256;
const ENC_LAYERS: usize = 8;
const HEADS: usize = 8;
const CTX: usize = 13; // dec_buf_len
const OUT_BUF: usize = 4;
const KIN: usize = 3 * L; // in_conv kernel (lookahead)
const KOUT: usize = (OUT_BUF + 1) * L; // out_conv kernel
const PRE_LAYERS: usize = 12;
const EPS: f32 = 1e-5;

struct Tensors(HashMap<String, (Vec<usize>, Vec<f32>)>);

impl Tensors {
    fn new(t: Vec<Tensor>) -> Self {
        Tensors(t.into_iter().map(|x| (x.name, (x.shape, x.data))).collect())
    }

    fn get(&mut self, name: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let (s, d) = self
            .0
            .remove(name)
            .ok_or_else(|| format!("weights: missing {name}"))?;
        if s != shape {
            return Err(format!("weights: {name} is {s:?}, expected {shape:?}"));
        }
        Ok(d)
    }
}

struct Ln {
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Ln {
    fn load(t: &mut Tensors, p: &str, n: usize) -> Result<Self, String> {
        Ok(Ln {
            w: t.get(&format!("{p}.weight"), &[n])?,
            b: t.get(&format!("{p}.bias"), &[n])?,
        })
    }
    fn apply(&self, x: &mut [f32]) {
        let n = x.len() as f32;
        let mean = x.iter().sum::<f32>() / n;
        let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + EPS).sqrt();
        for ((v, w), b) in x.iter_mut().zip(&self.w).zip(&self.b) {
            *v = (*v - mean) * inv * w + b;
        }
    }
}

/// Dense layer, `w` row-major `[out][in]`.
struct Linear {
    w: Vec<f32>,
    b: Vec<f32>,
    n_in: usize,
}

impl Linear {
    fn load(t: &mut Tensors, p: &str, n_out: usize, n_in: usize, conv: bool) -> Result<Self, String> {
        let shape: &[usize] = if conv { &[n_out, n_in, 1] } else { &[n_out, n_in] };
        Ok(Linear {
            w: t.get(&format!("{p}.weight"), shape)?,
            b: t.get(&format!("{p}.bias"), &[n_out])?,
            n_in,
        })
    }
    /// `y[t] = W x[t] + b` for every frame; x is `[T][n_in]`, y `[T][n_out]`.
    fn apply(&self, x: &[f32], y: &mut [f32]) {
        let n_out = self.b.len();
        let t = x.len() / self.n_in;
        for (o, (row, &b)) in self.w.chunks_exact(self.n_in).zip(&self.b).enumerate() {
            for f in 0..t {
                y[f * n_out + o] = b + dot(row, &x[f * self.n_in..(f + 1) * self.n_in]);
            }
        }
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    // 16 independent lanes so LLVM can keep NEON registers busy.
    let mut acc = [0.0f32; 16];
    let (ca, ra) = a.split_at(a.len() / 16 * 16);
    let (cb, rb) = b.split_at(ca.len());
    for (x, y) in ca.chunks_exact(16).zip(cb.chunks_exact(16)) {
        for i in 0..16 {
            acc[i] += x[i] * y[i];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for (x, y) in ra.iter().zip(rb) {
        s += x * y;
    }
    s
}

fn relu(x: &mut [f32]) {
    for v in x {
        *v = v.max(0.0);
    }
}

struct EncLayer {
    dw_w: Vec<f32>, // [512][3]
    dw_b: Vec<f32>,
    ln1: Ln,
    pw: Linear,
    ln2: Ln,
    dil: usize,
    buf: Vec<f32>, // [2·dil][512], oldest first
}

struct Mha {
    inp: Linear, // 768 x 256
    out: Linear,
}

impl Mha {
    fn load(t: &mut Tensors, p: &str) -> Result<Self, String> {
        Ok(Mha {
            inp: Linear {
                w: t.get(&format!("{p}.in_proj_weight"), &[3 * DEC, DEC])?,
                b: t.get(&format!("{p}.in_proj_bias"), &[3 * DEC])?,
                n_in: DEC,
            },
            out: Linear::load(t, &format!("{p}.out_proj"), DEC, DEC, false)?,
        })
    }

    /// Queries `q` ([nq][256]) attend over `kv` ([nk][256]); result [nq][256].
    fn apply(&self, q: &[f32], kv: &[f32], out: &mut [f32], sc: &mut MhaScratch) {
        let nq = q.len() / DEC;
        let nk = kv.len() / DEC;
        let hd = DEC / HEADS;
        let scale = 1.0 / (hd as f32).sqrt();
        let w = &self.inp.w;
        let b = &self.inp.b;
        let proj = |x: &[f32], part: usize, n: usize, y: &mut [f32]| {
            for o in 0..DEC {
                let row = &w[(part * DEC + o) * DEC..(part * DEC + o + 1) * DEC];
                for f in 0..n {
                    y[f * DEC + o] = b[part * DEC + o] + dot(row, &x[f * DEC..(f + 1) * DEC]);
                }
            }
        };
        let MhaScratch { qp, kp, vp, ctx, s } = sc;
        proj(q, 0, nq, qp);
        proj(kv, 1, nk, kp);
        proj(kv, 2, nk, vp);
        ctx[..nq * DEC].fill(0.0);
        for h in 0..HEADS {
            let r = h * hd..(h + 1) * hd;
            for i in 0..nq {
                let qi = &qp[i * DEC..][r.clone()];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..nk {
                    s[j] = dot(qi, &kp[j * DEC..][r.clone()]) * scale;
                    mx = mx.max(s[j]);
                }
                let mut sum = 0.0;
                for v in s.iter_mut() {
                    *v = (*v - mx).exp();
                    sum += *v;
                }
                let c = &mut ctx[i * DEC..][r.clone()];
                for j in 0..nk {
                    let p = s[j] / sum;
                    for (cv, vv) in c.iter_mut().zip(&vp[j * DEC..][r.clone()]) {
                        *cv += p * vv;
                    }
                }
            }
        }
        self.out.apply(&ctx[..nq * DEC], out);
    }
}

/// Preallocated work arrays for [`Mha::apply`] (sized for the longest window).
struct MhaScratch {
    qp: Vec<f32>,
    kp: Vec<f32>,
    vp: Vec<f32>,
    ctx: Vec<f32>,
    s: Vec<f32>,
}

impl MhaScratch {
    fn new() -> Self {
        let win = CTX + FRAMES;
        MhaScratch {
            qp: vec![0.0; FRAMES * DEC],
            kp: vec![0.0; win * DEC],
            vp: vec![0.0; win * DEC],
            ctx: vec![0.0; FRAMES * DEC],
            s: vec![0.0; win],
        }
    }
}

/// Preallocated activations for [`Llvc::process`].
struct Scratch {
    xin: Vec<f32>,
    e: Vec<f32>,
    h: Vec<f32>,
    h2: Vec<f32>,
    din: Vec<f32>,
    li: Vec<f32>,
    mem: Vec<f32>,
    tgt: Vec<f32>,
    mem_ctx: Vec<f32>,
    tgt_ctx: Vec<f32>,
    a: Vec<f32>,
    t1: Vec<f32>,
    ff: Vec<f32>,
    frames: Vec<f32>,
    mha: MhaScratch,
}

impl Scratch {
    fn new() -> Self {
        let win = CTX + FRAMES;
        let z = |n: usize| vec![0.0f32; n];
        Scratch {
            xin: z(FRAMES * ENC),
            e: z(FRAMES * ENC),
            h: z(FRAMES * ENC),
            h2: z(FRAMES * ENC),
            din: z((2 * (1 << (ENC_LAYERS - 1)) + FRAMES) * ENC),
            li: z(FRAMES * ENC),
            mem: z(FRAMES * DEC),
            tgt: z(FRAMES * DEC),
            mem_ctx: z(win * DEC),
            tgt_ctx: z(win * DEC),
            a: z(FRAMES * DEC),
            t1: z(FRAMES * DEC),
            ff: z(FRAMES * 2 * DEC),
            frames: z((OUT_BUF + FRAMES) * ENC),
            mha: MhaScratch::new(),
        }
    }
}

pub struct Llvc {
    pre: Option<Vec<[f32; 8]>>, // per layer: filter w[3], b, gate w[3], b
    pre_ctx: [f32; 2 * PRE_LAYERS],
    in_conv: Vec<f32>, // [512][48]
    label: Vec<f32>,   // constant label embedding (label = 0)
    enc: Vec<EncLayer>,
    e2d_e: (Vec<f32>, Vec<f32>), // grouped 512->256: w[256][2], b
    e2d_l: (Vec<f32>, Vec<f32>),
    d2e: (Vec<f32>, Vec<f32>), // grouped 256->512: w[512], b
    pe: Vec<f32>,              // [26][256]
    sa: Mha,
    ca: Mha,
    lin1: Linear,
    lin2: Linear,
    norm: [Ln; 3],
    dec_mem: Vec<f32>, // [13][256]
    dec_tgt: Vec<f32>, // [13][256]
    out_conv: Vec<f32>, // [80][512]
    out_buf: Vec<f32>,  // [4][512]
    front: [f32; 2 * L],
    sc: Scratch,
}

impl Llvc {
    pub fn load(path: &Path) -> Result<Self, String> {
        Self::from_tensors(read_llvc(path)?)
    }

    pub fn from_tensors(t: Vec<Tensor>) -> Result<Self, String> {
        let mut t = Tensors::new(t);
        let pre = if t.0.contains_key("convnet_pre.down_convs.0.filter.weight") {
            let mut v = Vec::new();
            for i in 0..PRE_LAYERS {
                let p = format!("convnet_pre.down_convs.{i}");
                let fw = t.get(&format!("{p}.filter.weight"), &[1, 1, 3])?;
                let fb = t.get(&format!("{p}.filter.bias"), &[1])?;
                let gw = t.get(&format!("{p}.gate.weight"), &[1, 1, 3])?;
                let gb = t.get(&format!("{p}.gate.bias"), &[1])?;
                v.push([fw[0], fw[1], fw[2], fb[0], gw[0], gw[1], gw[2], gb[0]]);
            }
            Some(v)
        } else {
            None
        };
        let in_conv = t.get("in_conv.0.weight", &[ENC, 1, KIN])?;

        // Label embedding of the all-zero label: a constant vector.
        let w0 = t.get("label_embedding.0.weight", &[512, 1])?;
        let mut l1 = t.get("label_embedding.0.bias", &[512])?; // W·0 + b
        let _ = w0;
        Ln::load(&mut t, "label_embedding.1", 512)?.apply(&mut l1);
        relu(&mut l1);
        let lin = Linear::load(&mut t, "label_embedding.3", ENC, 512, false)?;
        let mut label = vec![0.0; ENC];
        lin.apply(&l1, &mut label);
        Ln::load(&mut t, "label_embedding.4", ENC)?.apply(&mut label);
        relu(&mut label);

        let mut enc = Vec::new();
        for i in 0..ENC_LAYERS {
            let p = format!("mask_gen.encoder.dcc_layers.dcc_{i}.layers");
            let dil = 1 << i;
            enc.push(EncLayer {
                dw_w: t.get(&format!("{p}.0.weight"), &[ENC, 1, 3])?,
                dw_b: t.get(&format!("{p}.0.bias"), &[ENC])?,
                ln1: Ln::load(&mut t, &format!("{p}.1"), ENC)?,
                pw: Linear::load(&mut t, &format!("{p}.3"), ENC, ENC, true)?,
                ln2: Ln::load(&mut t, &format!("{p}.4"), ENC)?,
                dil,
                buf: vec![0.0; 2 * dil * ENC],
            });
        }
        let e2d_e = (
            t.get("mask_gen.proj_e2d_e.0.weight", &[DEC, 2, 1])?,
            t.get("mask_gen.proj_e2d_e.0.bias", &[DEC])?,
        );
        let e2d_l = (
            t.get("mask_gen.proj_e2d_l.0.weight", &[DEC, 2, 1])?,
            t.get("mask_gen.proj_e2d_l.0.bias", &[DEC])?,
        );
        let d2e = (
            t.get("mask_gen.proj_d2e.0.weight", &[ENC, 1, 1])?,
            t.get("mask_gen.proj_d2e.0.bias", &[ENC])?,
        );
        let mut pe = t.get("mask_gen.decoder.pos_enc.pe", &[1, 200, DEC])?;
        pe.truncate((CTX + FRAMES) * DEC);
        let p = "mask_gen.decoder.tf_dec_layers.0";
        let sa = Mha::load(&mut t, &format!("{p}.self_attn"))?;
        let ca = Mha::load(&mut t, &format!("{p}.multihead_attn"))?;
        let lin1 = Linear::load(&mut t, &format!("{p}.linear1"), 2 * DEC, DEC, false)?;
        let lin2 = Linear::load(&mut t, &format!("{p}.linear2"), DEC, 2 * DEC, false)?;
        let norm = [
            Ln::load(&mut t, &format!("{p}.norm1"), DEC)?,
            Ln::load(&mut t, &format!("{p}.norm2"), DEC)?,
            Ln::load(&mut t, &format!("{p}.norm3"), DEC)?,
        ];
        let oc = t.get("out_conv.0.weight", &[ENC, 1, KOUT])?;
        let mut out_conv = vec![0.0f32; KOUT * ENC]; // transposed to [k][c]
        for c in 0..ENC {
            for k in 0..KOUT {
                out_conv[k * ENC + c] = oc[c * KOUT + k];
            }
        }
        if !t.0.is_empty() {
            let mut k: Vec<_> = t.0.keys().collect();
            k.sort();
            return Err(format!("weights: unexpected tensors {k:?}"));
        }
        Ok(Llvc {
            pre,
            pre_ctx: [0.0; 2 * PRE_LAYERS],
            in_conv,
            label,
            enc,
            e2d_e,
            e2d_l,
            d2e,
            pe,
            sa,
            ca,
            lin1,
            lin2,
            norm,
            dec_mem: vec![0.0; CTX * DEC],
            dec_tgt: vec![0.0; CTX * DEC],
            out_conv,
            out_buf: vec![0.0; OUT_BUF * ENC],
            front: [0.0; 2 * L],
            sc: Scratch::new(),
        })
    }

    pub fn reset(&mut self) {
        self.pre_ctx = [0.0; 2 * PRE_LAYERS];
        for l in &mut self.enc {
            l.buf.fill(0.0);
        }
        self.dec_mem.fill(0.0);
        self.dec_tgt.fill(0.0);
        self.out_buf.fill(0.0);
        self.front = [0.0; 2 * L];
    }

    /// Converts 208 new 16 kHz samples into 208 output samples.
    pub fn process(&mut self, input: &[f32; CHUNK], output: &mut [f32; CHUNK]) {
        const N: usize = 2 * L + CHUNK;
        let mut x = [0.0f32; N];
        x[..2 * L].copy_from_slice(&self.front);
        x[2 * L..].copy_from_slice(input);
        self.front.copy_from_slice(&input[CHUNK - 2 * L..]);

        // Cached conv prenet, skip connection "add".
        if let Some(pre) = &self.pre {
            let mut y = x;
            for (i, w) in pre.iter().enumerate() {
                let mut cin = [0.0f32; N + 2];
                cin[..2].copy_from_slice(&self.pre_ctx[2 * i..2 * i + 2]);
                cin[2..].copy_from_slice(&y);
                self.pre_ctx[2 * i..2 * i + 2].copy_from_slice(&cin[N..]);
                for t in 0..N {
                    let f = w[3] + w[0] * cin[t] + w[1] * cin[t + 1] + w[2] * cin[t + 2];
                    let g = w[7] + w[4] * cin[t] + w[5] * cin[t + 1] + w[6] * cin[t + 2];
                    y[t] = cin[t + 2] + f.tanh() * sigmoid(g);
                }
            }
            for (a, b) in x.iter_mut().zip(&y) {
                *a += b;
            }
        }

        let Scratch { xin, e, h, h2, din, li, mem, tgt, mem_ctx, tgt_ctx, a, t1, ff, frames, mha } = &mut self.sc;

        // in_conv: [13][512], ReLU.
        for (c, w) in self.in_conv.chunks_exact(KIN).enumerate() {
            for f in 0..FRAMES {
                xin[f * ENC + c] = dot(w, &x[f * L..f * L + KIN]).max(0.0);
            }
        }

        // Dilated causal conv encoder.
        e.copy_from_slice(xin);
        for l in &mut self.enc {
            let d = l.dil;
            let blen = 2 * d;
            // dcc_in = [buf (2d frames); e (13 frames)]
            let tot = blen + FRAMES;
            let din = &mut din[..tot * ENC];
            din[..blen * ENC].copy_from_slice(&l.buf);
            din[blen * ENC..].copy_from_slice(e);
            l.buf.copy_from_slice(&din[(tot - blen) * ENC..]);
            for f in 0..FRAMES {
                let r = &mut h[f * ENC..(f + 1) * ENC];
                let a = &din[f * ENC..];
                let b = &din[(f + d) * ENC..];
                let c = &din[(f + 2 * d) * ENC..];
                for ch in 0..ENC {
                    let w = &l.dw_w[ch * 3..ch * 3 + 3];
                    r[ch] = l.dw_b[ch] + w[0] * a[ch] + w[1] * b[ch] + w[2] * c[ch];
                }
                l.ln1.apply(r);
                relu(r);
            }
            l.pw.apply(h, h2);
            for r in h2.chunks_exact_mut(ENC) {
                l.ln2.apply(r);
                relu(r);
            }
            for (a, b) in e.iter_mut().zip(h2.iter()) {
                *a += b;
            }
        }

        // Label integration and projections to the decoder width.
        li.copy_from_slice(e);
        for r in li.chunks_exact_mut(ENC) {
            for (v, l) in r.iter_mut().zip(&self.label) {
                *v *= l;
            }
        }
        let group2 = |p: &(Vec<f32>, Vec<f32>), x: &[f32], y: &mut [f32]| {
            for f in 0..FRAMES {
                for o in 0..DEC {
                    let v = p.1[o] + p.0[2 * o] * x[f * ENC + 2 * o] + p.0[2 * o + 1] * x[f * ENC + 2 * o + 1];
                    y[f * DEC + o] = v.max(0.0);
                }
            }
        };
        group2(&self.e2d_e, e, mem);
        group2(&self.e2d_l, li, tgt);

        // Causal transformer decoder, one window of CTX + 13 tokens.
        mem_ctx[..CTX * DEC].copy_from_slice(&self.dec_mem);
        mem_ctx[CTX * DEC..].copy_from_slice(mem);
        self.dec_mem.copy_from_slice(mem);
        tgt_ctx[..CTX * DEC].copy_from_slice(&self.dec_tgt);
        tgt_ctx[CTX * DEC..].copy_from_slice(tgt);
        self.dec_tgt.copy_from_slice(tgt);
        for (a, p) in mem_ctx.iter_mut().zip(&self.pe) {
            *a += p;
        }
        for (a, p) in tgt_ctx.iter_mut().zip(&self.pe) {
            *a += p;
        }
        let q = &tgt_ctx[CTX * DEC..];
        self.sa.apply(q, tgt_ctx, a, mha);
        for ((t, x), y) in t1.iter_mut().zip(q).zip(a.iter()) {
            *t = x + y;
        }
        t1.chunks_exact_mut(DEC).for_each(|r| self.norm[0].apply(r));
        self.ca.apply(t1, mem_ctx, a, mha);
        for (x, y) in t1.iter_mut().zip(a.iter()) {
            *x += y;
        }
        t1.chunks_exact_mut(DEC).for_each(|r| self.norm[1].apply(r));
        self.lin1.apply(t1, ff);
        relu(ff);
        self.lin2.apply(ff, a);
        for (x, y) in t1.iter_mut().zip(a.iter()) {
            *x += y;
        }
        t1.chunks_exact_mut(DEC).for_each(|r| self.norm[2].apply(r));

        // proj_d2e, skip connection with the label-integrated encoding, mask.
        for f in 0..FRAMES {
            for o in 0..ENC {
                let m = (self.d2e.1[o] + self.d2e.0[o] * t1[f * DEC + o / 2]).max(0.0);
                xin[f * ENC + o] *= li[f * ENC + o] + m;
            }
        }

        // Output transposed conv over [out_buf (4); x (13)] frames, crop
        // padding 64 on each side, tanh.
        frames[..OUT_BUF * ENC].copy_from_slice(&self.out_buf);
        frames[OUT_BUF * ENC..].copy_from_slice(xin);
        self.out_buf.copy_from_slice(&frames[FRAMES * ENC..]);
        let nf = OUT_BUF + FRAMES;
        let pad = OUT_BUF * L;
        // y_full[16 f + k] += sum_c w[c][k] x[f][c]; keep y_full[pad..pad+208].
        let mut kern = [0.0f32; KOUT];
        let mut acc = [0.0f32; CHUNK];
        let wt = &self.out_conv; // [k][c]
        for f in 0..nf {
            let xf = &frames[f * ENC..(f + 1) * ENC];
            for k in 0..KOUT {
                kern[k] = dot(&wt[k * ENC..(k + 1) * ENC], xf);
            }
            for k in 0..KOUT {
                let n = f * L + k;
                if n >= pad && n < pad + CHUNK {
                    acc[n - pad] += kern[k];
                }
            }
        }
        for (o, a) in output.iter_mut().zip(&acc) {
            *o = a.tanh();
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Converts a whole 16 kHz signal chunk by chunk (zero-padded to whole
/// chunks); the output has the input's length.
pub fn convert(model: &mut Llvc, x: &[f32]) -> Vec<f32> {
    model.reset();
    let mut y = Vec::with_capacity(x.len() + CHUNK);
    let mut inb = [0.0f32; CHUNK];
    let mut outb = [0.0f32; CHUNK];
    for c in x.chunks(CHUNK) {
        inb.fill(0.0);
        inb[..c.len()].copy_from_slice(c);
        model.process(&inb, &mut outb);
        y.extend_from_slice(&outb);
    }
    y.truncate(x.len());
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neural::model_path;

    pub fn test_input() -> Vec<f32> {
        (0..3 * CHUNK)
            .map(|n| 0.3 * (2.0 * std::f32::consts::PI * 130.0 * n as f32 / 16000.0).sin())
            .collect()
    }

    fn golden_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/neural/golden_llvc.bin")
    }

    fn run(name: &str) -> Option<Vec<f32>> {
        let p = model_path(name);
        if !p.exists() {
            eprintln!("skipping: {} missing", p.display());
            return None;
        }
        let mut m = Llvc::load(&p).unwrap();
        Some(convert(&mut m, &test_input()))
    }

    #[test]
    fn golden_first_chunks() {
        let Some(y) = run("llvc") else { return };
        let g: Vec<f32> = std::fs::read(golden_path())
            .expect("golden_llvc.bin")
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(g.len(), 3 * CHUNK);
        let worst = y.iter().zip(&g).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-5, "max diff {worst}");
    }

    #[test]
    fn llvc_and_nc_differ() {
        let (Some(a), Some(b)) = (run("llvc"), run("llvc_nc")) else { return };
        let d = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(d > 1e-3, "outputs identical (max diff {d})");
    }

    thread_local! {
        static ALLOCS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// Counts allocations made on the calling thread only (tests run in parallel).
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

    #[test]
    fn process_does_not_allocate() {
        let p = model_path("llvc");
        if !p.exists() {
            return;
        }
        let mut m = Llvc::load(&p).unwrap();
        let x = test_input();
        let mut inb = [0.0f32; CHUNK];
        let mut outb = [0.0f32; CHUNK];
        inb.copy_from_slice(&x[..CHUNK]);
        m.process(&inb, &mut outb);
        let before = ALLOCS.with(|c| c.get());
        for _ in 0..10 {
            m.process(&inb, &mut outb);
        }
        assert_eq!(ALLOCS.with(|c| c.get()) - before, 0);
    }

    /// Run once: `cargo test make_golden -- --ignored`.
    #[test]
    #[ignore]
    fn make_golden() {
        let mut m = Llvc::load(&model_path("llvc")).unwrap();
        let y = convert(&mut m, &test_input());
        let b: Vec<u8> = y.iter().flat_map(|v| v.to_le_bytes()).collect();
        std::fs::write(golden_path(), b).unwrap();
    }
}
