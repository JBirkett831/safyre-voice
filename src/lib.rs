//! Safyre Voice: live male-to-feminine voice changer.

pub mod analysis;
pub mod dsp;
pub mod params;
pub mod synth;
pub mod wav;

/// Engine sample rate.
pub const SR: f32 = 48000.0;
