//! WAV in/out (mono, 48 kHz internally) with a windowed-sinc resampler.

use std::path::Path;

pub fn read_mono(path: &Path, target_sr: u32) -> Result<Vec<f32>, String> {
    let mut r = hound::WavReader::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let spec = r.spec();
    let ch = spec.channels.max(1) as usize;
    let raw: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => r.samples::<f32>().map(|s| s.unwrap_or(0.0)).collect(),
        hound::SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            r.samples::<i32>()
                .map(|s| s.unwrap_or(0) as f32 * scale)
                .collect()
        }
    };
    let mono: Vec<f32> = raw
        .chunks(ch)
        .map(|c| c.iter().sum::<f32>() / ch as f32)
        .collect();
    Ok(resample(&mono, spec.sample_rate, target_sr))
}

pub fn write_mono(path: &Path, sr: u32, x: &[f32]) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: 1,
        sample_rate: sr,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut w = hound::WavWriter::create(path, spec).map_err(|e| e.to_string())?;
    for &s in x {
        w.write_sample(s).map_err(|e| e.to_string())?;
    }
    w.finalize().map_err(|e| e.to_string())
}

/// Windowed-sinc resampler (Blackman, 32 zero crossings each side).
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let cutoff = ratio.min(1.0) * 0.95;
    let half = 32.0 / cutoff;
    let n_out = (x.len() as f64 * ratio).round() as usize;
    let mut y = Vec::with_capacity(n_out);
    for j in 0..n_out {
        let t = j as f64 / ratio;
        let i0 = (t - half).ceil().max(0.0) as usize;
        let i1 = ((t + half).floor() as usize).min(x.len() - 1);
        let mut acc = 0.0f64;
        for (i, &xv) in x.iter().enumerate().take(i1 + 1).skip(i0) {
            let d = i as f64 - t;
            let s = if d.abs() < 1e-12 {
                1.0
            } else {
                let a = std::f64::consts::PI * d * cutoff;
                a.sin() / a
            };
            let u = (d / half + 1.0) * 0.5; // 0..1
            let w = 0.42 - 0.5 * (2.0 * std::f64::consts::PI * u).cos()
                + 0.08 * (4.0 * std::f64::consts::PI * u).cos();
            acc += xv as f64 * s * w * cutoff;
        }
        y.push(acc as f32);
    }
    y
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis;
    use crate::synth;

    #[test]
    fn resampling_keeps_pitch_and_level() {
        let x = synth::sine(22050.0, 220.0, 0.5);
        let y = resample(&x, 22050, 48000);
        assert_eq!(y.len(), 24000);
        assert!((analysis::f0_stats(48000.0, &y).median - 220.0).abs() < 1.0);
        assert!((analysis::rms(&y) - analysis::rms(&x)).abs() < 0.01);
    }

    #[test]
    fn wav_roundtrip() {
        let p = std::env::temp_dir().join(format!("sv-wav-{}.wav", std::process::id()));
        let x = synth::sine(48000.0, 300.0, 0.1);
        write_mono(&p, 48000, &x).unwrap();
        let y = read_mono(&p, 48000).unwrap();
        std::fs::remove_file(&p).unwrap();
        assert_eq!(x, y);
    }
}
