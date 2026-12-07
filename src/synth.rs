//! Synthetic test voices: glottal pulse trains through formant resonators.

use crate::dsp::filters::Biquad;
use crate::dsp::noise::Noise;

/// Peterson & Barney average male formants (F1, F2, F3) in Hz.
pub const MALE_A: [f32; 3] = [730.0, 1090.0, 2440.0];
pub const MALE_I: [f32; 3] = [270.0, 2290.0, 3010.0];
pub const MALE_U: [f32; 3] = [300.0, 870.0, 2240.0];
pub const MALE_AE: [f32; 3] = [660.0, 1720.0, 2410.0];

/// Rosenberg glottal flow for phase `p` in [0, 1).
fn glottal_flow(p: f32) -> f32 {
    let tp = 0.40;
    let tn = 0.16;
    if p < tp {
        0.5 * (1.0 - (std::f32::consts::PI * p / tp).cos())
    } else if p < tp + tn {
        (std::f32::consts::PI * (p - tp) / (2.0 * tn)).cos()
    } else {
        0.0
    }
}

/// A sustained vowel: glottal pulses at `f0` (with optional slow vibrato in
/// semitones), lip radiation, formant resonators, 20 ms fades, peak 0.5.
pub fn vowel(sr: f32, f0: f32, formants: &[f32], seconds: f32, vibrato_st: f32) -> Vec<f32> {
    let n = (sr * seconds) as usize;
    let bws = [80.0, 100.0, 140.0, 180.0];
    let mut res: Vec<Biquad> = formants
        .iter()
        .zip(bws.iter())
        .map(|(&f, &bw)| Biquad::resonator(sr, f, bw))
        .collect();
    let mut lp = Biquad::lowpass(sr, 7000.0, 0.707);
    let mut noise = Noise::new(7);
    let mut phase = 0.0f32;
    let mut prev_flow = 0.0f32;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f32 / sr;
        let f = f0 * 2f32.powf(vibrato_st / 12.0 * (2.0 * std::f32::consts::PI * 5.0 * t).sin());
        phase += f / sr;
        if phase >= 1.0 {
            phase -= 1.0;
        }
        let flow = glottal_flow(phase) + 0.002 * noise.sample();
        // flow derivative (lip radiation)
        let mut y = (flow - prev_flow) * sr / f0 * 0.1;
        prev_flow = flow;
        for r in res.iter_mut() {
            y = r.process(y);
        }
        out.push(lp.process(y));
    }
    finish(&mut out, sr);
    out
}

/// A pure sine with fades, peak 0.5.
pub fn sine(sr: f32, f: f32, seconds: f32) -> Vec<f32> {
    let n = (sr * seconds) as usize;
    let mut out: Vec<f32> = (0..n)
        .map(|i| (2.0 * std::f32::consts::PI * f * i as f32 / sr).sin())
        .collect();
    finish(&mut out, sr);
    out
}

/// White noise with fades, peak ~0.5.
pub fn white(sr: f32, seconds: f32, seed: u32) -> Vec<f32> {
    let mut nz = Noise::new(seed);
    let mut out: Vec<f32> = (0..(sr * seconds) as usize).map(|_| nz.sample()).collect();
    finish(&mut out, sr);
    out
}

fn finish(x: &mut [f32], sr: f32) {
    let fade = ((0.02 * sr) as usize).min(x.len() / 2);
    for i in 0..fade {
        let g = i as f32 / fade as f32;
        x[i] *= g;
        let j = x.len() - 1 - i;
        x[j] *= g;
    }
    let peak = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    if peak > 0.0 {
        for v in x.iter_mut() {
            *v *= 0.5 / peak;
        }
    }
}
