//! Offline measurements used by tests and `--analyze`: F0 statistics, LPC
//! formants, loudness, DC, high-frequency / click metrics, delay.

use crate::dsp::filters::{Biquad, lin_to_db};
use crate::dsp::pitch;

pub fn rms(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / x.len() as f64).sqrt() as f32
}

pub fn peak(x: &[f32]) -> f32 {
    x.iter().fold(0.0f32, |m, v| m.max(v.abs()))
}

pub fn dc(x: &[f32]) -> f32 {
    if x.is_empty() {
        return 0.0;
    }
    (x.iter().map(|v| *v as f64).sum::<f64>() / x.len() as f64) as f32
}

/// RMS over the 20 ms frames that are within 30 dB of the loudest frame
/// (speech loudness that ignores pauses), in dBFS.
pub fn active_level_db(sr: f32, x: &[f32]) -> f32 {
    let n = (0.02 * sr) as usize;
    let frames: Vec<f32> = x.chunks(n).map(rms).collect();
    let loudest = frames.iter().cloned().fold(0.0, f32::max);
    let gate = loudest * 10f32.powf(-30.0 / 20.0);
    let act: Vec<f32> = frames.into_iter().filter(|&r| r > gate).collect();
    if act.is_empty() {
        return -120.0;
    }
    let p = act.iter().map(|r| r * r).sum::<f32>() / act.len() as f32;
    lin_to_db(p.sqrt())
}

pub fn percentile(v: &mut [f32], p: f32) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let i = ((v.len() - 1) as f32 * p).round() as usize;
    v[i]
}

#[derive(Clone, Copy, Debug)]
pub struct F0Stats {
    pub median: f32,
    pub p10: f32,
    pub p90: f32,
    pub voiced_fraction: f32,
}

pub fn f0_stats(sr: f32, x: &[f32]) -> F0Stats {
    let tr = pitch::track(sr, x);
    let mut v: Vec<f32> = tr.iter().flatten().copied().collect();
    let voiced_fraction = v.len() as f32 / tr.len().max(1) as f32;
    F0Stats {
        median: percentile(&mut v, 0.5),
        p10: percentile(&mut v, 0.1),
        p90: percentile(&mut v, 0.9),
        voiced_fraction,
    }
}

fn levinson(r: &[f64], order: usize) -> Option<Vec<f64>> {
    let mut a = vec![0.0f64; order + 1];
    a[0] = 1.0;
    let mut err = r[0];
    if err <= 0.0 {
        return None;
    }
    for i in 1..=order {
        let mut acc = r[i];
        for j in 1..i {
            acc += a[j] * r[i - j];
        }
        let k = -acc / err;
        let prev = a.clone();
        for j in 1..i {
            a[j] = prev[j] + k * prev[i - j];
        }
        a[i] = k;
        err *= 1.0 - k * k;
        if err <= 0.0 {
            return None;
        }
    }
    Some(a)
}

/// LPC polynomial (a[0] = 1) of a Hamming-windowed frame.
pub fn lpc(frame: &[f32], order: usize) -> Option<Vec<f64>> {
    let n = frame.len();
    let w: Vec<f64> = frame
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let h = 0.54 - 0.46 * (2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64).cos();
            *v as f64 * h
        })
        .collect();
    let mut r = vec![0.0f64; order + 1];
    for (lag, rv) in r.iter_mut().enumerate() {
        *rv = (0..n - lag).map(|i| w[i] * w[i + lag]).sum();
    }
    r[0] *= 1.0 + 1e-9;
    levinson(&r, order)
}

/// LPC power envelope 1/|A(e^jw)|^2 at frequency `f`.
fn lpc_power(a: &[f64], sr: f32, f: f64) -> f64 {
    let wv = 2.0 * std::f64::consts::PI * f / sr as f64;
    let (mut re, mut im) = (0.0, 0.0);
    for (j, aj) in a.iter().enumerate() {
        re += aj * (wv * j as f64).cos();
        im -= aj * (wv * j as f64).sin();
    }
    1.0 / (re * re + im * im)
}

/// LPC envelope peaks (Hz) of one frame at sample rate `sr`.
pub fn lpc_peaks(sr: f32, frame: &[f32], order: usize) -> Vec<f32> {
    let Some(a) = lpc(frame, order) else {
        return vec![];
    };
    let step = 5.0f64;
    let nf = (sr as f64 / 2.0 / step) as usize;
    let mag: Vec<f64> = (0..nf)
        .map(|k| lpc_power(&a, sr, k as f64 * step))
        .collect();
    let mut peaks = vec![];
    for k in 1..nf - 1 {
        if mag[k] > mag[k - 1] && mag[k] >= mag[k + 1] {
            // parabolic refine on log magnitude
            let (l, c, rr) = (mag[k - 1].ln(), mag[k].ln(), mag[k + 1].ln());
            let den = l - 2.0 * c + rr;
            let d = if den.abs() > 1e-12 {
                0.5 * (l - rr) / den
            } else {
                0.0
            };
            peaks.push(((k as f64 + d) * step) as f32);
        }
    }
    peaks
}

#[derive(Clone, Copy, Debug)]
pub struct Formants {
    pub f1: f32,
    pub f2: f32,
    pub frames: usize,
}

/// Voiced, loud analysis frames: pre-emphasised, low-passed, decimated to
/// 12 kHz, 30 ms long every 10 ms. Returns (rate, frames).
fn voiced_frames(sr: f32, x: &[f32]) -> (f32, Vec<Vec<f32>>) {
    let decim = 4usize;
    let dsr = sr / decim as f32;
    let mut lp = [
        Biquad::lowpass(sr, 5000.0, 0.54),
        Biquad::lowpass(sr, 5000.0, 1.31),
    ];
    let mut prev = 0.0f32;
    let mut d = Vec::with_capacity(x.len() / decim + 1);
    for (i, &s) in x.iter().enumerate() {
        let mut y = s - 0.94 * prev;
        prev = s;
        for f in lp.iter_mut() {
            y = f.process(y);
        }
        if i % decim == 0 {
            d.push(y);
        }
    }
    let f0 = pitch::track(sr, x);
    let flen = (0.03 * dsr) as usize;
    let hop = (0.01 * dsr) as usize;
    let mut frames = vec![];
    let mut start = 0;
    while start + flen <= d.len() {
        frames.push(start);
        start += hop;
    }
    let energies: Vec<f32> = frames.iter().map(|&s| rms(&d[s..s + flen])).collect();
    let loudest = energies.iter().cloned().fold(0.0, f32::max);
    let mut out = vec![];
    for (fi, &s) in frames.iter().enumerate() {
        if energies[fi] < loudest * 0.1 {
            continue;
        }
        // pitch track index of the frame centre
        let centre = (s + flen / 2) * decim;
        let ti = centre / pitch::HOP;
        if f0.get(ti).copied().flatten().is_none() {
            continue;
        }
        out.push(d[s..s + flen].to_vec());
    }
    (dsr, out)
}

/// Per-frame F1/F2/F3 (0 when not found) over voiced, loud frames (LPC
/// order 12 at 12 kHz).
pub fn formant_frames(sr: f32, x: &[f32]) -> Vec<[f32; 3]> {
    let (dsr, frames) = voiced_frames(sr, x);
    let mut out = vec![];
    for fr in &frames {
        let pk = lpc_peaks(dsr, fr, 12);
        let mut it = pk.into_iter().filter(|&f| f > 200.0);
        if let Some(f1) = it.next()
            && let Some(f2) = it.find(|&f| f > f1 + 150.0)
        {
            let f3 = it.find(|&f| f > f2 + 150.0).unwrap_or(0.0);
            out.push([f1, f2, f3]);
        }
    }
    out
}

/// Median F1/F2 over voiced, loud frames.
pub fn formants(sr: f32, x: &[f32]) -> Option<Formants> {
    let fr = formant_frames(sr, x);
    if fr.is_empty() {
        return None;
    }
    let mut f1s: Vec<f32> = fr.iter().map(|f| f[0]).collect();
    let mut f2s: Vec<f32> = fr.iter().map(|f| f[1]).collect();
    Some(Formants {
        f1: percentile(&mut f1s, 0.5),
        f2: percentile(&mut f2s, 0.5),
        frames: fr.len(),
    })
}

fn highpass8(sr: f32, cutoff: f32, x: &[f32]) -> Vec<f32> {
    // 8th order Butterworth as 4 biquads
    let qs = [0.5098, 0.6013, 0.9000, 2.5629];
    let mut f: Vec<Biquad> = qs
        .iter()
        .map(|&q| Biquad::highpass(sr, cutoff, q))
        .collect();
    x.iter()
        .map(|&s| f.iter_mut().fold(s, |acc, b| b.process(acc)))
        .collect()
}

const WARP_LO: f64 = 250.0;
const WARP_HI: f64 = 4500.0;
const WARP_N: usize = 400;

/// Average LPC envelope (dB, per-frame mean removed) of voiced frames on a
/// log-frequency grid from WARP_LO to WARP_HI.
fn mean_log_envelope(sr: f32, x: &[f32]) -> Option<Vec<f64>> {
    let (dsr, frames) = voiced_frames(sr, x);
    let step = (WARP_HI / WARP_LO).ln() / (WARP_N - 1) as f64;
    let mut acc = vec![0.0f64; WARP_N];
    let mut count = 0;
    for fr in &frames {
        let Some(a) = lpc(fr, 12) else { continue };
        let env: Vec<f64> = (0..WARP_N)
            .map(|k| 10.0 * lpc_power(&a, dsr, WARP_LO * (step * k as f64).exp()).log10())
            .collect();
        let m = env.iter().sum::<f64>() / WARP_N as f64;
        for (s, e) in acc.iter_mut().zip(&env) {
            *s += e - m;
        }
        count += 1;
    }
    if count == 0 {
        return None;
    }
    // remove the linear trend (spectral tilt) so peaks dominate alignment
    let n = WARP_N as f64;
    let mean_k = (n - 1.0) / 2.0;
    let avg: Vec<f64> = acc.into_iter().map(|v| v / count as f64).collect();
    let mean_v = avg.iter().sum::<f64>() / n;
    let (mut sxy, mut sxx) = (0.0, 0.0);
    for (k, v) in avg.iter().enumerate() {
        sxy += (k as f64 - mean_k) * (v - mean_v);
        sxx += (k as f64 - mean_k).powi(2);
    }
    let slope = sxy / sxx;
    Some(
        avg.iter()
            .enumerate()
            .map(|(k, v)| v - mean_v - slope * (k as f64 - mean_k))
            .collect(),
    )
}

/// Formant (spectral envelope) scale factor from `x` to `y`, found by
/// aligning their average LPC envelopes on a log-frequency axis.
pub fn envelope_warp(sr: f32, x: &[f32], y: &[f32]) -> Option<f32> {
    let a = mean_log_envelope(sr, x)?;
    let b = mean_log_envelope(sr, y)?;
    let step = (WARP_HI / WARP_LO).ln() / (WARP_N - 1) as f64;
    let max_shift = ((1.5f64).ln() / step) as i64;
    let score = |sh: i64| -> f64 {
        // b(k + sh) ~ a(k): y's envelope is x's moved up by sh bins
        let mut s = 0.0;
        let mut n = 0;
        for k in 0..WARP_N as i64 {
            let j = k + sh;
            if j < 0 || j >= WARP_N as i64 {
                continue;
            }
            s += a[k as usize] * b[j as usize];
            n += 1;
        }
        if n < WARP_N as i64 / 2 {
            f64::MIN
        } else {
            s / n as f64
        }
    };
    let mut best = 0i64;
    for sh in -max_shift..=max_shift {
        if score(sh) > score(best) {
            best = sh;
        }
    }
    let (l, c, r) = (score(best - 1), score(best), score(best + 1));
    let den = l - 2.0 * c + r;
    let d = if den.abs() > 1e-12 {
        0.5 * (l - r) / den
    } else {
        0.0
    };
    Some(((best as f64 + d.clamp(-1.0, 1.0)) * step).exp() as f32)
}

/// Energy above `cutoff` relative to total, in dB.
pub fn hf_ratio_db(sr: f32, x: &[f32], cutoff: f32) -> f32 {
    let h = highpass8(sr, cutoff, x);
    lin_to_db(rms(&h) / rms(x).max(1e-12))
}

/// Count of 1 ms frames whose energy above `cutoff` is more than 20 dB over
/// the median such frame and above -70 dBFS: isolated broadband ticks.
pub fn click_count(sr: f32, x: &[f32], cutoff: f32) -> usize {
    let h = highpass8(sr, cutoff, x);
    let n = (0.001 * sr) as usize;
    let mut e: Vec<f32> = h.chunks(n).map(rms).collect();
    let mut sorted = e.clone();
    let med = percentile(&mut sorted, 0.5).max(1e-7);
    e.retain(|&v| v > med * 10.0 && v > 10f32.powf(-70.0 / 20.0));
    e.len()
}

/// Delay (in samples) of the first point where |b| exceeds `thresh`, minus
/// the same for `a`.
pub fn onset_delay(a: &[f32], b: &[f32], thresh: f32) -> Option<i64> {
    let ia = a.iter().position(|v| v.abs() > thresh)? as i64;
    let ib = b.iter().position(|v| v.abs() > thresh)? as i64;
    Some(ib - ia)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth;

    const SR: f32 = 48000.0;

    #[test]
    fn formants_of_synthetic_vowels() {
        for (fm, f0) in [
            (synth::MALE_A, 110.0),
            (synth::MALE_I, 110.0),
            (synth::MALE_U, 120.0),
            (synth::MALE_AE, 100.0),
        ] {
            let x = synth::vowel(SR, f0, &fm, 1.0, 0.0);
            // absolute F1 is pulled towards nearby harmonics by LPC
            let f = formants(SR, &x).expect("formants");
            assert!((f.f1 / fm[0] - 1.0).abs() < 0.15, "{fm:?} F1 {}", f.f1);
            assert!((f.f2 / fm[1] - 1.0).abs() < 0.1, "{fm:?} F2 {}", f.f2);
        }
    }

    #[test]
    fn formant_ratio_is_measurable() {
        // LPC is biased towards harmonics at high F0, so this checks the
        // estimator at a male F0; shifter tests measure at the same F0 too.
        let base = synth::MALE_AE;
        let up: Vec<f32> = base.iter().map(|f| f * 1.15).collect();
        let a = formants(SR, &synth::vowel(SR, 110.0, &base, 1.0, 0.0)).unwrap();
        let b = formants(SR, &synth::vowel(SR, 110.0, &up, 1.0, 0.0)).unwrap();
        assert!((b.f1 / a.f1 - 1.15).abs() < 0.05, "{a:?} {b:?}");
        assert!((b.f2 / a.f2 - 1.15).abs() < 0.04, "{a:?} {b:?}");
    }

    #[test]
    fn envelope_warp_finds_the_scale() {
        // NB: across very different F0 (110 vs 190 Hz) LPC harmonic bias
        // makes this read low (1.085 for a true 1.15), so compare at equal F0.
        let mut x = vec![];
        let mut y = vec![];
        for fm in [synth::MALE_A, synth::MALE_I, synth::MALE_AE, synth::MALE_U] {
            let up: Vec<f32> = fm.iter().map(|f| f * 1.15).collect();
            x.extend(synth::vowel(SR, 110.0, &fm, 0.6, 1.0));
            y.extend(synth::vowel(SR, 110.0, &up, 0.6, 1.0));
        }
        let w = envelope_warp(SR, &x, &y).unwrap();
        assert!((w - 1.15).abs() < 0.04, "{w}");
        let same = envelope_warp(SR, &x, &x).unwrap();
        assert!((same - 1.0).abs() < 0.005, "{same}");
    }

    #[test]
    fn f0_stats_of_vowel() {
        let s = f0_stats(SR, &synth::vowel(SR, 110.0, &synth::MALE_A, 1.0, 0.0));
        assert!((s.median - 110.0).abs() < 1.0);
        assert!(s.voiced_fraction > 0.9);
    }

    #[test]
    fn clicks_are_detected() {
        let mut x = synth::vowel(SR, 110.0, &synth::MALE_A, 1.0, 0.0);
        assert_eq!(click_count(SR, &x, 12000.0), 0);
        assert!(hf_ratio_db(SR, &x, 12000.0) < -60.0);
        for k in 1..6 {
            let i = k * 8000;
            x[i] += 0.3; // a step discontinuity
        }
        assert!(click_count(SR, &x, 12000.0) >= 5);
    }

    #[test]
    fn levels() {
        let x = synth::sine(SR, 200.0, 1.0);
        assert!((active_level_db(SR, &x) - lin_to_db(0.5 / 2f32.sqrt())).abs() < 0.3);
        assert!(dc(&x).abs() < 1e-3);
    }
}
