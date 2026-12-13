//! Objective "how female and how natural" evaluation on real speech.
//!
//! `--eval CORPUS` (layout from `scripts/fetch-corpus.sh`): trains a small
//! gender classifier (diagonal GMMs on MFCC, with and without log F0) on the
//! `train/` speakers, then reports per group — real male, real female and
//! converted male (the `test/male` files through the voice chain) — pitch,
//! formants, spectral tilt, HNR, jitter/shimmer, % of voiced frames judged
//! female, and artefact measures (short broadband ticks, ticks at voicing
//! edges, period-doubling / subharmonic energy, HF above the input band).
//!
//! All measures run at 16 kHz (the corpus bandwidth) except F0 tracking,
//! jitter/shimmer and the >10 kHz artefact energy, which use 48 kHz.

use crate::analysis::{self, percentile, rms};
use crate::dsp::chain::process_offline;
use crate::dsp::filters::{Biquad, lin_to_db};
use crate::dsp::pitch;
use crate::params::Params;
use crate::wav;
use std::path::{Path, PathBuf};

const SR: f32 = 48000.0;
const SR16: f32 = 16000.0;
const WIN: usize = 640; // 40 ms at 16 kHz
const HOP16: usize = 160; // 10 ms
const NFFT: usize = 1024;
const NMEL: usize = 26;
const NCEP: usize = 12;
/// Feature vector: MFCC c1..c12 then log F0.
pub const NFEAT: usize = NCEP + 1;
/// Lookback of the streaming tracker: its estimate at index i describes the
/// window ending at (i+1)*HOP, i.e. centred ~690 samples earlier.
const TRACK_LAG: usize = 690;

// ---------------------------------------------------------------- FFT

fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let ang = -2.0 * std::f32::consts::PI / len as f32;
        for start in (0..n).step_by(len) {
            for k in 0..len / 2 {
                let (s, c) = (ang * k as f32).sin_cos();
                let a = start + k;
                let b = a + len / 2;
                let tr = re[b] * c - im[b] * s;
                let ti = re[b] * s + im[b] * c;
                re[b] = re[a] - tr;
                im[b] = im[a] - ti;
                re[a] += tr;
                im[a] += ti;
            }
        }
        len <<= 1;
    }
}

fn power_spectrum(frame: &[f32], window: &[f32]) -> Vec<f32> {
    let mut re = vec![0.0f32; NFFT];
    let mut im = vec![0.0f32; NFFT];
    for (i, (x, w)) in frame.iter().zip(window).enumerate() {
        re[i] = x * w;
    }
    fft(&mut re, &mut im);
    (0..=NFFT / 2)
        .map(|k| re[k] * re[k] + im[k] * im[k])
        .collect()
}

fn mel(f: f32) -> f32 {
    2595.0 * (1.0 + f / 700.0).log10()
}

fn mel_inv(m: f32) -> f32 {
    700.0 * (10f32.powf(m / 2595.0) - 1.0)
}

/// Triangular mel filters (80–7600 Hz) as (first bin, weights).
fn mel_bank() -> Vec<(usize, Vec<f32>)> {
    let (lo, hi) = (mel(80.0), mel(7600.0));
    let edges: Vec<f32> = (0..NMEL + 2)
        .map(|i| mel_inv(lo + (hi - lo) * i as f32 / (NMEL + 1) as f32) * NFFT as f32 / SR16)
        .collect();
    (0..NMEL)
        .map(|m| {
            let (a, b, c) = (edges[m], edges[m + 1], edges[m + 2]);
            let first = a.ceil() as usize;
            let last = c.floor() as usize;
            let w = (first..=last)
                .map(|k| {
                    let k = k as f32;
                    if k <= b {
                        (k - a) / (b - a)
                    } else {
                        (c - k) / (c - b)
                    }
                    .max(0.0)
                })
                .collect();
            (first, w)
        })
        .collect()
}

fn mfcc(ps: &[f32], bank: &[(usize, Vec<f32>)]) -> [f32; NCEP] {
    let logs: Vec<f32> = bank
        .iter()
        .map(|(first, w)| {
            let e: f32 = w.iter().enumerate().map(|(i, wv)| wv * ps[first + i]).sum();
            (e + 1e-10).ln()
        })
        .collect();
    let mut c = [0.0f32; NCEP];
    for (q, cv) in c.iter_mut().enumerate() {
        let q1 = (q + 1) as f32;
        *cv = logs
            .iter()
            .enumerate()
            .map(|(m, l)| l * (std::f32::consts::PI * q1 * (m as f32 + 0.5) / NMEL as f32).cos())
            .sum::<f32>()
            * (2.0 / NMEL as f32).sqrt();
    }
    c
}

// ---------------------------------------------------------- per file

/// Everything measured on one file; groups pool these.
#[derive(Default, Clone)]
pub struct FileStats {
    pub name: String,
    pub f0s: Vec<f32>,
    /// F0 track (every `pitch::HOP` samples, None = unvoiced).
    pub track: Vec<Option<f32>>,
    /// RMS of 40 ms frames every 10 ms (16 kHz analysis).
    pub levels: Vec<f32>,
    pub formants: Vec<[f32; 3]>,
    ltas: Vec<f64>,
    ltas_n: usize,
    pub hnr: Vec<f32>,
    /// r(2T) − r(T) per voiced frame (> 0 means period doubling).
    pub doubling: Vec<f32>,
    /// Subharmonic-to-harmonic energy ratio (dB) per voiced frame.
    pub shr: Vec<f32>,
    jit: (f64, f64, usize),
    shim: (f64, f64, usize),
    pub feats: Vec<[f32; NFEAT]>,
    /// Positive log-spectral flux (dB) between consecutive voiced frames.
    pub flux: Vec<f32>,
    pub ticks: usize,
    /// 1 ms frame index (16 kHz) of every tick.
    pub tick_pos: Vec<usize>,
    pub edge_ticks: usize,
    pub edges: usize,
    pub active_s: f32,
    /// Energy above 12 kHz relative to total (dB); the corpus input has none.
    pub hf_db: f32,
}

fn ncc(x: &[f32], a: usize, b: usize, n: usize) -> f32 {
    let (mut ab, mut aa, mut bb) = (0.0f32, 0.0f32, 0.0f32);
    for k in 0..n {
        let (u, v) = (x[a + k], x[b + k]);
        ab += u * v;
        aa += u * u;
        bb += v * v;
    }
    ab / (aa * bb).sqrt().max(1e-12)
}

/// Best normalised correlation of the frame at `start` (length n) with
/// itself shifted by a lag within ±5 % of `lag`.
fn best_r(x: &[f32], start: usize, n: usize, lag: f32) -> Option<f32> {
    let lo = (lag * 0.95).floor() as usize;
    let hi = (lag * 1.05).ceil() as usize;
    if start + hi + n > x.len() || lo < 2 {
        return None;
    }
    (lo..=hi)
        .map(|l| ncc(x, start, start + l, n))
        .reduce(f32::max)
}

/// Cycle-by-cycle periods and amplitudes inside voiced runs (48 kHz) for
/// local jitter and shimmer.
fn jitter_shimmer(x: &[f32], track: &[Option<f32>]) -> ((f64, f64, usize), (f64, f64, usize)) {
    let mut lp = [
        Biquad::lowpass(SR, 2000.0, 0.54),
        Biquad::lowpass(SR, 2000.0, 1.31),
    ];
    let y: Vec<f32> = x
        .iter()
        .map(|&s| lp.iter_mut().fold(s, |a, f| f.process(a)))
        .collect();
    let f0_at = |pos: usize| -> Option<f32> {
        let i = (pos + TRACK_LAG) / pitch::HOP;
        track.get(i).copied().flatten()
    };
    let (mut jd, mut jt, mut jn) = (0.0f64, 0.0f64, 0usize);
    let (mut sd, mut sa, mut sn) = (0.0f64, 0.0f64, 0usize);
    let mut pos = 0usize;
    let mut prev: Option<(f32, f32)> = None;
    while pos + 2000 < y.len() {
        let Some(f0) = f0_at(pos) else {
            prev = None;
            pos += pitch::HOP;
            continue;
        };
        let t = SR / f0;
        let half = (t / 2.0) as usize;
        if pos < half {
            pos += pitch::HOP;
            continue;
        }
        let a = pos - half;
        let lo = (t * 0.85) as usize;
        let hi = (t * 1.15) as usize;
        if a + hi + 2 * half + 2 >= y.len() {
            break;
        }
        let rs: Vec<f32> = (lo - 1..=hi + 1)
            .map(|l| ncc(&y, a, a + l, 2 * half))
            .collect();
        let mut bi = 1;
        for i in 1..rs.len() - 1 {
            if rs[i] > rs[bi] {
                bi = i;
            }
        }
        if rs[bi] < 0.7 {
            prev = None;
            pos += half;
            continue;
        }
        let (l, c, r) = (rs[bi - 1], rs[bi], rs[bi + 1]);
        let den = l - 2.0 * c + r;
        let d = if den.abs() > 1e-9 {
            (0.5 * (l - r) / den).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let period = (lo - 1 + bi) as f32 + d;
        let amp = rms(&y[a..a + 2 * half]);
        if let Some((pp, pa)) = prev {
            jd += (period - pp).abs() as f64;
            jt += period as f64;
            jn += 1;
            sd += (amp - pa).abs() as f64;
            sa += amp as f64;
            sn += 1;
        }
        prev = Some((period, amp));
        pos += (lo - 1 + bi).max(1);
    }
    ((jd, jt, jn), (sd, sa, sn))
}

/// Local jitter and shimmer of a whole signal (48 kHz), in %.
pub fn jitter_shimmer_pct(x: &[f32]) -> (f32, f32) {
    let ((jd, jt, _), (sd, sa, _)) = jitter_shimmer(x, &pitch::track(SR, x));
    (
        (100.0 * jd / jt.max(1e-12)) as f32,
        (100.0 * sd / sa.max(1e-12)) as f32,
    )
}

/// Short broadband ticks: 1 ms frames of the >2 kHz band that stand 8 dB
/// above every frame 3–12 ms before and after (so glottal pulses, which
/// repeat within 12 ms, and plosive bursts, which last longer, do not
/// count) and are within 45 dB of the file's loudest frame. Returns the
/// tick frame indices.
fn ticks(x16: &[f32]) -> Vec<usize> {
    let mut hp = [
        Biquad::highpass(SR16, 2000.0, 0.54),
        Biquad::highpass(SR16, 2000.0, 1.31),
    ];
    let h: Vec<f32> = x16
        .iter()
        .map(|&s| hp.iter_mut().fold(s, |a, f| f.process(a)))
        .collect();
    let e: Vec<f32> = h.chunks(16).map(|c| lin_to_db(rms(c))).collect();
    let loudest = e.iter().cloned().fold(-200.0, f32::max);
    let mut out = vec![];
    for i in 12..e.len().saturating_sub(12) {
        if e[i] < loudest - 45.0 {
            continue;
        }
        let around = e[i - 12..=i - 3]
            .iter()
            .chain(&e[i + 3..=i + 12])
            .cloned()
            .fold(-200.0, f32::max);
        if e[i] > around + 8.0 && e[i] >= e[i - 1] && e[i] >= e[i + 1] {
            out.push(i);
        }
    }
    out
}

pub fn analyze(name: &str, x: &[f32]) -> FileStats {
    let mut st = FileStats {
        name: name.into(),
        ltas: vec![0.0; NFFT / 2 + 1],
        ..Default::default()
    };
    let track = pitch::track(SR, x);
    st.f0s = track.iter().flatten().copied().collect();
    st.track = track.clone();
    st.formants = analysis::formant_frames(SR, x);
    (st.jit, st.shim) = jitter_shimmer(x, &track);
    st.hf_db = analysis::hf_ratio_db(SR, x, 12000.0);

    let x16 = wav::resample(x, SR as u32, SR16 as u32);
    let levels = frame_levels16(&x16);
    let window: Vec<f32> = (0..WIN)
        .map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / WIN as f32).cos())
        .collect();
    let bank = mel_bank();
    let loudest = levels.iter().cloned().fold(0.0, f32::max);
    let active_floor = loudest * 10f32.powf(-35.0 / 20.0);
    st.levels = levels.clone();
    let f0_at16 = |c16: usize| -> Option<f32> {
        let i = (c16 * 3 + TRACK_LAG) / pitch::HOP;
        track.get(i).copied().flatten()
    };
    let mut prev_log: Option<Vec<f32>> = None;
    let mut active = 0usize;
    for (f, &level) in levels.iter().enumerate() {
        let start = f * HOP16;
        let centre = start + WIN / 2;
        if level < active_floor {
            prev_log = None;
            continue;
        }
        active += 1;
        let Some(f0) = f0_at16(centre) else {
            prev_log = None;
            continue;
        };
        let ps = power_spectrum(&x16[start..start + WIN], &window);
        for (a, p) in st.ltas.iter_mut().zip(&ps) {
            *a += *p as f64;
        }
        st.ltas_n += 1;
        let c = mfcc(&ps, &bank);
        let mut feat = [0.0f32; NFEAT];
        feat[..NCEP].copy_from_slice(&c);
        feat[NCEP] = f0.ln();
        st.feats.push(feat);
        // flux on the mel log energies' parent spectrum (0.1–8 kHz)
        let lg: Vec<f32> = ps.iter().map(|p| 10.0 * (p + 1e-10).log10()).collect();
        if let Some(pl) = &prev_log {
            let k0 = 100 * NFFT / SR16 as usize;
            let fl: f32 = lg[k0..]
                .iter()
                .zip(&pl[k0..])
                .map(|(a, b)| (a - b).max(0.0))
                .sum::<f32>()
                / (lg.len() - k0) as f32;
            st.flux.push(fl);
        }
        prev_log = Some(lg);
        // HNR and period doubling from normalised autocorrelation
        let lag = SR16 / f0;
        let n = WIN - (2.2 * lag) as usize;
        if n > 100
            && let (Some(r1), Some(r2)) = (
                best_r(&x16, start, n, lag),
                best_r(&x16, start, n, 2.0 * lag),
            )
        {
            let r = r1.clamp(1e-3, 0.999);
            st.hnr.push(10.0 * (r / (1.0 - r)).log10());
            st.doubling.push(r2 - r1);
        }
        // subharmonic-to-harmonic ratio, harmonics 1..8 below 4 kHz
        let bin = |f: f32| -> f32 {
            let k = (f * NFFT as f32 / SR16).round() as usize;
            ps[k.saturating_sub(1)..=(k + 1).min(NFFT / 2)]
                .iter()
                .cloned()
                .fold(0.0, f32::max)
        };
        let (mut h, mut s) = (0.0f32, 0.0f32);
        for k in 1..=8 {
            let fk = k as f32 * f0;
            if fk + f0 > 4000.0 {
                break;
            }
            h += bin(fk);
            s += bin(fk + 0.5 * f0);
        }
        if h > 0.0 {
            st.shr.push(10.0 * ((s + 1e-12) / h).log10());
        }
    }
    st.active_s = active as f32 * HOP16 as f32 / SR16;
    // ticks, and ticks within 30 ms of a voicing transition
    let tk = ticks(&x16);
    let mut edge_pos = vec![];
    for i in 1..track.len() {
        if track[i].is_some() != track[i - 1].is_some() {
            let p48 = (i * pitch::HOP).saturating_sub(TRACK_LAG);
            edge_pos.push(p48 / 3 / 16); // 1 ms frames at 16 kHz
        }
    }
    st.edges = edge_pos.len();
    st.ticks = tk.len();
    st.tick_pos = tk.clone();
    st.edge_ticks = tk
        .iter()
        .filter(|&&t| edge_pos.iter().any(|&e| t.abs_diff(e) <= 30))
        .count();
    st
}

// ---------------------------------------------------------- classifier

/// Diagonal-covariance Gaussian mixture.
#[derive(Clone, Debug)]
pub struct Gmm {
    w: Vec<f64>,
    mu: Vec<Vec<f64>>,
    var: Vec<Vec<f64>>,
}

impl Gmm {
    fn log_pdf_parts(&self, x: &[f64], out: &mut [f64]) -> f64 {
        let d = x.len() as f64;
        for (k, o) in out.iter_mut().enumerate() {
            let mut q = 0.0;
            let mut ld = 0.0;
            for ((xi, m), v) in x.iter().zip(&self.mu[k]).zip(&self.var[k]) {
                q += (xi - m).powi(2) / v;
                ld += v.ln();
            }
            *o = self.w[k].ln() - 0.5 * (q + ld + d * (2.0 * std::f64::consts::PI).ln());
        }
        let m = out.iter().cloned().fold(f64::MIN, f64::max);
        m + out.iter().map(|v| (v - m).exp()).sum::<f64>().ln()
    }

    pub fn log_likelihood(&self, x: &[f64]) -> f64 {
        let mut parts = vec![0.0; self.w.len()];
        self.log_pdf_parts(x, &mut parts)
    }

    pub fn train(data: &[Vec<f64>], k: usize, iters: usize) -> Gmm {
        let d = data[0].len();
        let n = data.len();
        // deterministic init: evenly spaced samples, a few k-means passes
        let mut mu: Vec<Vec<f64>> = (0..k)
            .map(|i| data[(i * n) / k + n / (2 * k)].clone())
            .collect();
        let mut assign = vec![0usize; n];
        for _ in 0..8 {
            for (i, x) in data.iter().enumerate() {
                let dist =
                    |m: &Vec<f64>| x.iter().zip(m).map(|(a, b)| (a - b).powi(2)).sum::<f64>();
                assign[i] = (0..k)
                    .min_by(|&a, &b| dist(&mu[a]).total_cmp(&dist(&mu[b])))
                    .unwrap();
            }
            for (c, m) in mu.iter_mut().enumerate() {
                let members: Vec<&Vec<f64>> = data
                    .iter()
                    .zip(&assign)
                    .filter(|(_, a)| **a == c)
                    .map(|(x, _)| x)
                    .collect();
                if members.is_empty() {
                    continue;
                }
                for j in 0..d {
                    m[j] = members.iter().map(|x| x[j]).sum::<f64>() / members.len() as f64;
                }
            }
        }
        let mut g = Gmm {
            w: vec![1.0 / k as f64; k],
            mu,
            var: vec![vec![1.0; d]; k],
        };
        let mut resp = vec![vec![0.0f64; k]; n];
        for _ in 0..iters {
            for (x, r) in data.iter().zip(resp.iter_mut()) {
                let tot = g.log_pdf_parts(x, r);
                for v in r.iter_mut() {
                    *v = (*v - tot).exp();
                }
            }
            for c in 0..k {
                let nk: f64 = resp.iter().map(|r| r[c]).sum::<f64>() + 1e-9;
                g.w[c] = (nk / n as f64).max(1e-6);
                for j in 0..d {
                    let m = data
                        .iter()
                        .zip(&resp)
                        .map(|(x, r)| r[c] * x[j])
                        .sum::<f64>()
                        / nk;
                    let v = data
                        .iter()
                        .zip(&resp)
                        .map(|(x, r)| r[c] * (x[j] - m).powi(2))
                        .sum::<f64>()
                        / nk;
                    g.mu[c][j] = m;
                    g.var[c][j] = v.max(1e-3);
                }
            }
        }
        g
    }
}

/// Male-vs-female classifier on standardised features `dims`.
pub struct GenderModel {
    dims: Vec<usize>,
    mean: Vec<f64>,
    std: Vec<f64>,
    male: Gmm,
    female: Gmm,
}

impl GenderModel {
    pub fn train(male: &[[f32; NFEAT]], female: &[[f32; NFEAT]], dims: &[usize]) -> Self {
        let all: Vec<&[f32; NFEAT]> = male.iter().chain(female).collect();
        let n = all.len() as f64;
        let mean: Vec<f64> = dims
            .iter()
            .map(|&j| all.iter().map(|f| f[j] as f64).sum::<f64>() / n)
            .collect();
        let std: Vec<f64> = dims
            .iter()
            .zip(&mean)
            .map(|(&j, m)| {
                (all.iter().map(|f| (f[j] as f64 - m).powi(2)).sum::<f64>() / n)
                    .sqrt()
                    .max(1e-6)
            })
            .collect();
        let mut gm = GenderModel {
            dims: dims.to_vec(),
            mean,
            std,
            male: Gmm {
                w: vec![],
                mu: vec![],
                var: vec![],
            },
            female: Gmm {
                w: vec![],
                mu: vec![],
                var: vec![],
            },
        };
        let m: Vec<Vec<f64>> = male.iter().map(|f| gm.norm(f)).collect();
        let f: Vec<Vec<f64>> = female.iter().map(|f| gm.norm(f)).collect();
        gm.male = Gmm::train(&m, 8, 25);
        gm.female = Gmm::train(&f, 8, 25);
        gm
    }

    fn norm(&self, f: &[f32; NFEAT]) -> Vec<f64> {
        self.dims
            .iter()
            .enumerate()
            .map(|(i, &j)| (f[j] as f64 - self.mean[i]) / self.std[i])
            .collect()
    }

    /// Log-likelihood ratio female vs male (> 0 = female).
    pub fn llr(&self, f: &[f32; NFEAT]) -> f64 {
        let x = self.norm(f);
        self.female.log_likelihood(&x) - self.male.log_likelihood(&x)
    }

    /// (% of frames female, % of files whose mean LLR is female).
    pub fn score(&self, files: &[FileStats]) -> (f32, f32) {
        let (mut fem, mut tot, mut ffem) = (0usize, 0usize, 0usize);
        for s in files {
            let l: Vec<f64> = s.feats.iter().map(|f| self.llr(f)).collect();
            fem += l.iter().filter(|v| **v > 0.0).count();
            tot += l.len();
            if !l.is_empty() && l.iter().sum::<f64>() > 0.0 {
                ffem += 1;
            }
        }
        (
            100.0 * fem as f32 / tot.max(1) as f32,
            100.0 * ffem as f32 / files.len().max(1) as f32,
        )
    }
}

// ---------------------------------------------------------- groups

pub struct GroupRow {
    pub name: String,
    pub files: usize,
    pub f0_med: f32,
    pub f0_iqr_st: f32,
    /// % of voiced frames below 140 Hz (male-range pitch: onsets that are
    /// not shifted yet, octave errors).
    pub f0_low: f32,
    pub f1: f32,
    pub f2: f32,
    pub f3: f32,
    pub tilt: f32,
    pub hnr: f32,
    pub jitter: f32,
    pub shimmer: f32,
    pub fem_full: (f32, f32),
    pub fem_timbre: (f32, f32),
    pub flux: f32,
    pub ticks_per_s: f32,
    pub edge_ticks: f32,
    pub doubling: f32,
    pub shr: f32,
    pub hf_db: f32,
    /// Converted only: ticks not present in the input (per second).
    pub new_ticks: Option<f32>,
}

fn med(mut v: Vec<f32>) -> f32 {
    percentile(&mut v, 0.5)
}

pub fn group_row(
    name: &str,
    files: &[FileStats],
    full: &GenderModel,
    timbre: &GenderModel,
) -> GroupRow {
    let f0s: Vec<f32> = files.iter().flat_map(|s| s.f0s.iter().copied()).collect();
    let p25 = percentile(&mut f0s.clone(), 0.25);
    let p75 = percentile(&mut f0s.clone(), 0.75);
    let fm = |i: usize| {
        med(files
            .iter()
            .flat_map(|s| s.formants.iter().map(move |f| f[i]))
            .filter(|v| *v > 0.0)
            .collect())
    };
    // LTAS slope in dB/octave, 300 Hz – 5 kHz
    let mut ltas = vec![0.0f64; NFFT / 2 + 1];
    let mut n = 0;
    for s in files {
        for (a, b) in ltas.iter_mut().zip(&s.ltas) {
            *a += b;
        }
        n += s.ltas_n;
    }
    let pts: Vec<(f64, f64)> = (1..ltas.len())
        .map(|k| {
            (
                k as f64 * SR16 as f64 / NFFT as f64,
                ltas[k] / n.max(1) as f64,
            )
        })
        .filter(|(f, _)| (300.0..=5000.0).contains(f))
        .map(|(f, p)| (f.log2(), 10.0 * (p + 1e-20).log10()))
        .collect();
    let mx = pts.iter().map(|p| p.0).sum::<f64>() / pts.len() as f64;
    let my = pts.iter().map(|p| p.1).sum::<f64>() / pts.len() as f64;
    let sxy: f64 = pts.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
    let sxx: f64 = pts.iter().map(|p| (p.0 - mx).powi(2)).sum();
    let sum3 = |f: fn(&FileStats) -> (f64, f64, usize)| {
        let (d, t) = files.iter().fold((0.0, 0.0), |acc, s| {
            let v = f(s);
            (acc.0 + v.0, acc.1 + v.1)
        });
        (100.0 * d / t.max(1e-12)) as f32
    };
    let active: f32 = files.iter().map(|s| s.active_s).sum();
    let edges: usize = files.iter().map(|s| s.edges).sum();
    let doubling: Vec<f32> = files
        .iter()
        .flat_map(|s| s.doubling.iter().copied())
        .collect();
    GroupRow {
        name: name.into(),
        files: files.len(),
        f0_med: percentile(&mut f0s.clone(), 0.5),
        f0_iqr_st: 12.0 * (p75 / p25).log2(),
        f0_low: 100.0 * f0s.iter().filter(|f| **f < 140.0).count() as f32 / f0s.len().max(1) as f32,
        f1: fm(0),
        f2: fm(1),
        f3: fm(2),
        tilt: (sxy / sxx) as f32,
        hnr: med(files.iter().flat_map(|s| s.hnr.iter().copied()).collect()),
        jitter: sum3(|s| s.jit),
        shimmer: sum3(|s| s.shim),
        fem_full: full.score(files),
        fem_timbre: timbre.score(files),
        flux: med(files.iter().flat_map(|s| s.flux.iter().copied()).collect()),
        ticks_per_s: files.iter().map(|s| s.ticks).sum::<usize>() as f32 / active.max(1e-3),
        edge_ticks: files.iter().map(|s| s.edge_ticks).sum::<usize>() as f32 / edges.max(1) as f32,
        doubling: 100.0 * doubling.iter().filter(|v| **v > 0.02).count() as f32
            / doubling.len().max(1) as f32,
        shr: med(files.iter().flat_map(|s| s.shr.iter().copied()).collect()),
        hf_db: med(files.iter().map(|s| s.hf_db).collect()),
        new_ticks: None,
    }
}

pub const HEADER: &str = "| group | files | F0 med Hz | F0 IQR st | F0<140 % | F1 | F2 | F3 | tilt dB/oct | HNR dB | jitter % | shimmer % | female % (F0+MFCC) frames/utts | female % (MFCC only) frames/utts | flux dB | ticks /s | ticks per voicing edge | doubling % | SHR dB | >12 kHz dB | new ticks /s |\n|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|";

impl GroupRow {
    pub fn markdown(&self) -> String {
        format!(
            "| {} | {} | {:.0} | {:.1} | {:.1} | {:.0} | {:.0} | {:.0} | {:.1} | {:.1} | {:.2} | {:.1} | {:.0} / {:.0} | {:.0} / {:.0} | {:.2} | {:.2} | {:.3} | {:.1} | {:.1} | {:.0} | {} |",
            self.name,
            self.files,
            self.f0_med,
            self.f0_iqr_st,
            self.f0_low,
            self.f1,
            self.f2,
            self.f3,
            self.tilt,
            self.hnr,
            self.jitter,
            self.shimmer,
            self.fem_full.0,
            self.fem_full.1,
            self.fem_timbre.0,
            self.fem_timbre.1,
            self.flux,
            self.ticks_per_s,
            self.edge_ticks,
            self.doubling,
            self.shr,
            self.hf_db,
            self.new_ticks.map_or("–".into(), |v| format!("{v:.2}"))
        )
    }
}

/// One line of the per-file measures that need no classifier.
pub fn file_line(s: &FileStats) -> String {
    let pct = |v: (f64, f64, usize)| 100.0 * v.0 / v.1.max(1e-12);
    let doubling = 100.0 * s.doubling.iter().filter(|v| **v > 0.02).count() as f32
        / s.doubling.len().max(1) as f32;
    format!(
        "{}: F0 {:.0}  HNR {:.1} dB  jitter {:.2} %  shimmer {:.1} %  doubling {:.1} %  SHR {:.1} dB  flux {:.2}  ticks {}  >12k {:.0} dB",
        s.name,
        med(s.f0s.clone()),
        med(s.hnr.clone()),
        pct(s.jit),
        pct(s.shim),
        doubling,
        med(s.shr.clone()),
        med(s.flux.clone()),
        s.ticks,
        s.hf_db
    )
}

// ---------------------------------------------------------- driver

fn wavs(dir: &Path) -> Vec<PathBuf> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir)
        .map(|r| {
            r.flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().is_some_and(|e| e == "wav"))
                .collect()
        })
        .unwrap_or_default();
    v.sort();
    v
}

/// Run `f` over items on a few threads, keeping order.
fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism()
        .map_or(2, |n| n.get())
        .min(6);
    let chunk = items.len().div_ceil(threads).max(1);
    std::thread::scope(|s| {
        let hs: Vec<_> = items
            .chunks(chunk)
            .map(|c| s.spawn(|| c.iter().map(&f).collect::<Vec<R>>()))
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    })
}

/// Simulated room/microphone: the test files are convolved with a
/// synthetic room impulse response and get pink background noise.
#[derive(Clone, Copy, Debug)]
pub struct Room {
    /// Speech (active level) to noise ratio in dB.
    pub snr_db: f32,
    /// Reverberation time in seconds (0 = dry).
    pub rt60: f32,
    /// Active speech level in dBFS after the room (None = unchanged).
    pub level_db: Option<f32>,
}

/// Synthetic RIR: direct path, then an exponentially decaying, slightly
/// low-passed noise tail starting 2 ms later, 4 dB below the direct path
/// in energy (a laptop mic ~0.5 m from the mouth in a small room).
fn rir(rt60: f32, seed: u32) -> Vec<f32> {
    let n = (rt60 * 1.2 * SR) as usize + 96;
    let mut h = vec![0.0f32; n];
    h[0] = 1.0;
    let mut nz = crate::dsp::noise::Noise::new(seed);
    let mut lp = Biquad::lowpass(SR, 5000.0, 0.707);
    let mut e = 0.0f32;
    for (i, v) in h.iter_mut().enumerate().skip(96) {
        let t = (i - 96) as f32 / SR;
        *v = lp.process(nz.sample()) * (-6.91 * t / rt60).exp();
        e += *v * *v;
    }
    let g = (10f32.powf(-0.4) / e.max(1e-12)).sqrt();
    for v in h.iter_mut().skip(96) {
        *v *= g;
    }
    h
}

/// FFT overlap-add convolution.
fn convolve(x: &[f32], h: &[f32]) -> Vec<f32> {
    let nfft = (2 * h.len()).next_power_of_two().max(1024);
    let fft = crate::dsp::fft::Fft::new(nfft);
    let (mut hr, mut hi) = (vec![0.0f32; nfft], vec![0.0f32; nfft]);
    hr[..h.len()].copy_from_slice(h);
    fft.run(&mut hr, &mut hi, false);
    let block = nfft - h.len();
    let mut y = vec![0.0f32; x.len() + nfft];
    let (mut re, mut im) = (vec![0.0f32; nfft], vec![0.0f32; nfft]);
    for (b, chunk) in x.chunks(block).enumerate() {
        re.fill(0.0);
        im.fill(0.0);
        re[..chunk.len()].copy_from_slice(chunk);
        fft.run(&mut re, &mut im, false);
        for k in 0..nfft {
            let (a, c) = (re[k], im[k]);
            re[k] = a * hr[k] - c * hi[k];
            im[k] = a * hi[k] + c * hr[k];
        }
        fft.run(&mut re, &mut im, true);
        for (k, v) in re.iter().enumerate() {
            y[b * block + k] += v / nfft as f32;
        }
    }
    y.truncate(x.len());
    y
}

/// Apply a simulated room to a speech file (level kept).
pub fn degrade(x: &[f32], room: Room, seed: u32) -> Vec<f32> {
    let level = analysis::active_level_db(SR, x);
    let mut y = if room.rt60 > 0.0 {
        convolve(x, &rir(room.rt60, seed))
    } else {
        x.to_vec()
    };
    let g = 10f32.powf((level - analysis::active_level_db(SR, &y)) / 20.0);
    // pink noise (Paul Kellet's economy filter)
    let mut nz = crate::dsp::noise::Noise::new(seed.wrapping_mul(2654435761) | 1);
    let (mut b0, mut b1, mut b2) = (0.0f32, 0.0f32, 0.0f32);
    let pink: Vec<f32> = (0..y.len())
        .map(|_| {
            let w = nz.sample();
            b0 = 0.99765 * b0 + w * 0.099046;
            b1 = 0.963 * b1 + w * 0.2965164;
            b2 = 0.57 * b2 + w * 1.0526913;
            b0 + b1 + b2 + w * 0.1848
        })
        .collect();
    let gn = 10f32.powf((level - room.snr_db) / 20.0) / rms(&pink).max(1e-12);
    let k = room
        .level_db
        .map_or(1.0, |l| 10f32.powf((l - level) / 20.0));
    for (v, n) in y.iter_mut().zip(&pink) {
        *v = k * (*v * g + gn * n);
    }
    y
}

fn seed_of(p: &Path) -> u32 {
    p.to_string_lossy()
        .bytes()
        .fold(2166136261u32, |h, b| (h ^ b as u32).wrapping_mul(16777619))
}

fn read_test(p: &Path, room: Option<Room>) -> Result<Vec<f32>, String> {
    let x = wav::read_mono(p, SR as u32)?;
    Ok(match room {
        Some(r) => degrade(&x, r, seed_of(p)),
        None => x,
    })
}

fn load_test(paths: &[PathBuf], room: Option<Room>) -> Result<Vec<FileStats>, String> {
    par_map(paths, |p| {
        let x = read_test(p, room)?;
        Ok(analyze(
            &p.file_stem().unwrap_or_default().to_string_lossy(),
            &x,
        ))
    })
    .into_iter()
    .collect()
}

fn load_and_analyze(paths: &[PathBuf]) -> Result<Vec<FileStats>, String> {
    par_map(paths, |p| {
        let x = wav::read_mono(p, SR as u32)?;
        Ok(analyze(
            &p.file_stem().unwrap_or_default().to_string_lossy(),
            &x,
        ))
    })
    .into_iter()
    .collect()
}

pub struct Models {
    pub full: GenderModel,
    pub timbre: GenderModel,
    /// The training speakers' measurements (extra reference rows).
    pub train_male: Vec<FileStats>,
    pub train_female: Vec<FileStats>,
}

pub fn train_models(corpus: &Path) -> Result<Models, String> {
    let m = load_and_analyze(&wavs(&corpus.join("train/male")))?;
    let f = load_and_analyze(&wavs(&corpus.join("train/female")))?;
    if m.is_empty() || f.is_empty() {
        return Err(format!(
            "no training files under {}/train",
            corpus.display()
        ));
    }
    let mf: Vec<[f32; NFEAT]> = m.iter().flat_map(|s| s.feats.iter().copied()).collect();
    let ff: Vec<[f32; NFEAT]> = f.iter().flat_map(|s| s.feats.iter().copied()).collect();
    let all: Vec<usize> = (0..NFEAT).collect();
    let timbre: Vec<usize> = (0..NCEP).collect();
    Ok(Models {
        full: GenderModel::train(&mf, &ff, &all),
        timbre: GenderModel::train(&mf, &ff, &timbre),
        train_male: m,
        train_female: f,
    })
}

/// RMS per analysis frame of a 16 kHz signal (the `FileStats::levels`
/// framing).
fn frame_levels16(x16: &[f32]) -> Vec<f32> {
    let n_frames = x16.len().saturating_sub(WIN) / HOP16;
    (0..n_frames)
        .map(|f| rms(&x16[f * HOP16..f * HOP16 + WIN]))
        .collect()
}

/// `FileStats::levels` of a 48 kHz signal.
pub fn frame_levels(x: &[f32]) -> Vec<f32> {
    frame_levels16(&wav::resample(x, SR as u32, SR16 as u32))
}

/// % of active input frames whose output, allowing 0–30 ms of latency, is
/// more than 20 dB quieter: speech the gate (or anything else) cut.
/// Activity (within 35 dB of the loudest frame) comes from `clean`, the
/// levels of the file before any simulated room, so reverb tails and
/// noise in pauses do not count as speech.
/// Also returns the output/input level ratio (dB) over the inactive
/// (pause) frames: how much background noise the gate removes.
pub fn dropouts(clean: &[Vec<f32>], input: &[FileStats], output: &[FileStats]) -> (f32, f32) {
    let (mut n, mut lost) = (0usize, 0usize);
    let (mut pin, mut pout) = (0.0f64, 0.0f64);
    for ((c, a), b) in clean.iter().zip(input).zip(output) {
        let loudest = c.iter().cloned().fold(0.0, f32::max);
        for (i, &l) in a.levels.iter().enumerate() {
            let cl = c.get(i).copied().unwrap_or(0.0);
            if cl < loudest * 10f32.powf(-35.0 / 20.0) {
                if let Some(&o) = b.levels.get(i + 1) {
                    pin += (l * l) as f64;
                    pout += (o * o) as f64;
                }
                continue;
            }
            n += 1;
            let out = b.levels[i.min(b.levels.len())..(i + 4).min(b.levels.len())]
                .iter()
                .cloned()
                .fold(0.0, f32::max);
            if out < l * 0.1 {
                lost += 1;
            }
        }
    }
    (
        100.0 * lost as f32 / n.max(1) as f32,
        (10.0 * ((pout + 1e-20) / (pin + 1e-20)).log10()) as f32,
    )
}

/// Voicing onsets of the input (runs of at least 20 tracker frames after at
/// least 4 unvoiced ones) and how the converted output starts there: time
/// until its F0 is above 1.3× the input F0, and how long it is voiced but
/// still at (about) the input pitch before that. Medians in ms.
/// Also returns the % of onsets whose output never reaches the shifted
/// pitch within 40 frames (counted as failed, not in the medians).
pub fn onsets(input: &[FileStats], output: &[FileStats]) -> (usize, f32, f32, f32) {
    let ms = pitch::HOP as f32 / SR * 1000.0;
    let (mut delays, mut unshifted) = (vec![], vec![]);
    let mut failed = 0usize;
    for (a, b) in input.iter().zip(output) {
        let (ti, to) = (&a.track, &b.track);
        for i0 in 4..ti.len().saturating_sub(40) {
            if ti[i0].is_none() || ti[i0 - 4..i0].iter().any(|v| v.is_some()) {
                continue;
            }
            if ti[i0..i0 + 20].iter().any(|v| v.is_none()) {
                continue;
            }
            let f_in = ti[i0 + 10].unwrap_or(0.0);
            let mut un = 0usize;
            let mut found = None;
            for (j, v) in to.iter().enumerate().skip(i0).take(40) {
                match v {
                    Some(f) if *f > 1.3 * f_in => {
                        found = Some(j - i0);
                        break;
                    }
                    Some(_) => un += 1,
                    None => {}
                }
            }
            if let Some(d) = found {
                delays.push(d as f32 * ms);
                unshifted.push(un as f32 * ms);
            } else {
                failed += 1;
            }
        }
    }
    let n = delays.len() + failed;
    let failed = 100.0 * failed as f32 / n.max(1) as f32;
    (n, med(delays), med(unshifted), failed)
}

pub fn run(
    corpus: &Path,
    p: &Params,
    out_dir: Option<&Path>,
    room: Option<Room>,
    calibrate: bool,
) -> Result<String, String> {
    let models = train_models(corpus)?;
    // Feminine converts the test set's men, Masculine its women
    let masc = p.direction == crate::params::Direction::Masculine;
    let (src_dir, other_dir) = if masc {
        ("test/female", "test/male")
    } else {
        ("test/male", "test/female")
    };
    let all_male = wavs(&corpus.join(src_dir));
    let speaker = |path: &PathBuf| -> String {
        let n = path.file_stem().unwrap_or_default().to_string_lossy();
        n.split('_').next().unwrap_or("").to_string()
    };
    // with --calibrate each speaker's first three sentences are used for
    // tuning only and the rest are scored
    let is_cal = |path: &PathBuf| -> bool {
        let sp = speaker(path);
        all_male
            .iter()
            .filter(|q| speaker(q) == sp)
            .take(3)
            .any(|q| q == path)
    };
    let male_paths: Vec<PathBuf> = all_male
        .iter()
        .filter(|q| !calibrate || !is_cal(q))
        .cloned()
        .collect();
    let female = load_test(&wavs(&corpus.join(other_dir)), room)?;
    let male = load_test(&male_paths, room)?;
    let clean_levels: Vec<Vec<f32>> = match room {
        None => male.iter().map(|m| m.levels.clone()).collect(),
        Some(_) => par_map(&male_paths, |p| {
            Ok(frame_levels(&wav::read_mono(p, SR as u32)?))
        })
        .into_iter()
        .collect::<Result<_, String>>()?,
    };
    if let Some(d) = out_dir {
        std::fs::create_dir_all(d).map_err(|e| e.to_string())?;
    }
    // per speaker: calibrate on their first three sentences
    let mut cal_lines = String::new();
    let mut per_speaker: Vec<(String, Params)> = vec![];
    if calibrate {
        let mut names: Vec<String> = all_male.iter().map(speaker).collect();
        names.dedup();
        for sp in names {
            let mut x = vec![];
            for path in all_male.iter().filter(|q| speaker(q) == sp && is_cal(q)) {
                x.extend(read_test(path, room)?);
            }
            let c = crate::calib::calibrate_for(p.direction, SR, &x)?;
            cal_lines.push_str(&format!(
                "  {sp}: F0 {:.0} Hz, F2 {:.0}, F3 {:.0} -> target {:.0} Hz, formants x{:.3}\n",
                c.f0, c.f2, c.f3, c.target_hz, c.formant
            ));
            let mut q = p.clone();
            q.target_hz = c.target_hz;
            q.formant = c.formant;
            per_speaker.push((sp, q));
        }
    }
    let conv: Vec<FileStats> = par_map(&male_paths, |path| {
        let x = read_test(path, room)?;
        let sp = speaker(path);
        let pp = per_speaker
            .iter()
            .find(|(n, _)| *n == sp)
            .map_or(p, |(_, q)| q);
        let y = process_offline(SR, pp, &x, 128)?;
        let name = path
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy()
            .to_string();
        if let Some(d) = out_dir {
            wav::write_mono(&d.join(format!("{name}.wav")), SR as u32, &y)?;
        }
        Ok(analyze(&name, &y))
    })
    .into_iter()
    .collect::<Result<_, String>>()?;
    let mut s = String::new();
    s.push_str(HEADER);
    s.push('\n');
    let (src_name, other_name) = if masc {
        ("real female", "real male")
    } else {
        ("real male", "real female")
    };
    for (name, g) in [
        (src_name, &male),
        (other_name, &female),
        ("train male (seen)", &models.train_male),
        ("train female (seen)", &models.train_female),
    ] {
        s.push_str(&group_row(name, g, &models.full, &models.timbre).markdown());
        s.push('\n');
    }
    let conv_name = if masc {
        "converted female"
    } else {
        "converted male"
    };
    let mut row = group_row(conv_name, &conv, &models.full, &models.timbre);
    let classified_male = (100.0 - row.fem_full.0, 100.0 - row.fem_full.1);
    // output ticks with no input tick 5 ms after to 40 ms before (latency)
    let new: usize = male
        .iter()
        .zip(&conv)
        .map(|(m, c)| {
            c.tick_pos
                .iter()
                .filter(|&&t| !m.tick_pos.iter().any(|&u| t + 5 >= u && t <= u + 40))
                .count()
        })
        .sum();
    row.new_ticks = Some(new as f32 / conv.iter().map(|c| c.active_s).sum::<f32>().max(1e-3));
    s.push_str(&row.markdown());
    s.push('\n');
    if masc {
        s.push_str(&format!(
            "\n{conv_name} classified male (F0+MFCC): {:.0} % of frames, {:.0} % of utterances\n",
            classified_male.0, classified_male.1
        ));
    }
    if calibrate {
        // the same scored files without calibration, for comparison
        let plain: Vec<FileStats> = par_map(&male_paths, |path| {
            let y = process_offline(SR, p, &read_test(path, room)?, 128)?;
            Ok(analyze("plain", &y))
        })
        .into_iter()
        .collect::<Result<_, String>>()?;
        let r = group_row(
            "converted, uncalibrated (same files)",
            &plain,
            &models.full,
            &models.timbre,
        );
        s.push_str(&r.markdown());
        s.push('\n');
    }
    let (n_on, delay, unshifted, failed) = onsets(&male, &conv);
    s.push_str(&format!(
        "\nvoicing onsets: {n_on}; median time from input voicing to shifted output pitch {delay:.1} ms; median voiced-but-unshifted output per onset {unshifted:.1} ms; never shifted within 40 frames {failed:.1} %\n"
    ));
    let (drop, pause) = dropouts(&clean_levels, &male, &conv);
    s.push_str(&format!(
        "dropouts (active input frames whose output is >20 dB quieter): {drop:.2} %; pauses out/in {pause:.1} dB\n"
    ));
    let eps = |g: &[FileStats]| {
        g.iter().map(|f| f.edges).sum::<usize>() as f32
            / g.iter().map(|f| f.active_s).sum::<f32>().max(1e-3)
    };
    let vf = |g: &[FileStats]| {
        let t: usize = g.iter().map(|f| f.track.len()).sum();
        100.0 * g.iter().map(|f| f.f0s.len()).sum::<usize>() as f32 / t.max(1) as f32
    };
    s.push_str(&format!(
        "voicing: input {:.1} % of frames, {:.2} edges per active s; output {:.1} %, {:.2} edges/s\n",
        vf(&male),
        eps(&male),
        vf(&conv),
        eps(&conv)
    ));
    if calibrate {
        s.push_str("\ncalibration (first three sentences per speaker, not scored):\n");
        s.push_str(&cal_lines);
    }
    s.push_str("\nconverted, per speaker: female % frames F0+MFCC / MFCC only, F0 median\n");
    let mut spk: Vec<String> = conv
        .iter()
        .map(|c| c.name.split('_').next().unwrap_or("").to_string())
        .collect();
    spk.dedup();
    for sp in spk {
        let files: Vec<FileStats> = conv
            .iter()
            .filter(|c| c.name.starts_with(&sp))
            .cloned()
            .collect();
        let (a, _) = models.full.score(&files);
        let (b, _) = models.timbre.score(&files);
        let f0 = med(files.iter().flat_map(|s| s.f0s.iter().copied()).collect());
        s.push_str(&format!("  {sp}: {a:.0} / {b:.0}  F0 {f0:.0}\n"));
    }
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Masculine evaluates the women of the test set, converted.
    #[test]
    fn masculine_run_converts_female_speakers() {
        use crate::params::{Direction, preset_for};
        use crate::synth;
        let dir = std::env::temp_dir().join(format!("sv-eval-{}", std::process::id()));
        let fem = |f: [f32; 3]| [f[0] * 1.17, f[1] * 1.17, f[2] * 1.15];
        for (sub, spk, f0, fm) in [
            ("test/male", "aaa", 110.0, synth::MALE_A),
            ("test/female", "bbb", 210.0, fem(synth::MALE_A)),
            ("train/male", "ccc", 105.0, synth::MALE_AE),
            ("train/female", "ddd", 205.0, fem(synth::MALE_AE)),
        ] {
            let d = dir.join(sub);
            std::fs::create_dir_all(&d).unwrap();
            for k in 0..2 {
                let x = synth::vowel(SR, f0 + k as f32 * 5.0, &fm, 1.0, 1.0);
                wav::write_mono(&d.join(format!("{spk}_{k}.wav")), SR as u32, &x).unwrap();
            }
        }
        let p = preset_for(Direction::Masculine, "Natural").unwrap();
        let r = run(&dir, &p, None, None, false);
        let _ = std::fs::remove_dir_all(&dir);
        let r = r.unwrap();
        assert!(r.contains("converted female"), "{r}");
        assert!(!r.contains("converted male"), "{r}");
        assert!(r.contains("classified male"), "{r}");
    }
    use crate::synth;

    #[test]
    fn fft_matches_a_sine() {
        let mut re: Vec<f32> = (0..NFFT)
            .map(|i| (2.0 * std::f32::consts::PI * 10.0 * i as f32 / NFFT as f32).cos())
            .collect();
        let mut im = vec![0.0; NFFT];
        fft(&mut re, &mut im);
        let mag: Vec<f32> = re
            .iter()
            .zip(&im)
            .map(|(a, b)| (a * a + b * b).sqrt())
            .collect();
        assert!((mag[10] - NFFT as f32 / 2.0).abs() < 1.0);
        assert!(mag[11] < 1e-2 && mag[200] < 1e-2);
    }

    #[test]
    fn gmm_separates_two_clusters() {
        let mut nz = crate::dsp::noise::Noise::new(3);
        let mk = |c: f32, nz: &mut crate::dsp::noise::Noise| -> Vec<[f32; NFEAT]> {
            (0..400)
                .map(|_| {
                    let mut f = [0.0; NFEAT];
                    for v in f.iter_mut() {
                        *v = c + nz.sample();
                    }
                    f
                })
                .collect()
        };
        let a = mk(0.0, &mut nz);
        let b = mk(1.0, &mut nz);
        let dims: Vec<usize> = (0..NFEAT).collect();
        let g = GenderModel::train(&a, &b, &dims);
        let fs = FileStats {
            feats: b.clone(),
            ..Default::default()
        };
        assert!(g.score(&[fs]).0 > 95.0);
    }

    #[test]
    fn vowel_measures_are_sane() {
        let x = synth::vowel(SR, 110.0, &synth::MALE_A, 1.5, 0.0);
        let s = analyze("v", &x);
        let f0 = med(s.f0s.clone());
        assert!((f0 - 110.0).abs() < 1.0);
        assert!(med(s.hnr.clone()) > 20.0, "{:?}", med(s.hnr.clone()));
        let jit = 100.0 * s.jit.0 / s.jit.1;
        assert!(jit < 0.2, "jitter {jit}");
        assert!(s.ticks == 0, "ticks {:?}", s.tick_pos);
    }
}
