//! Safyre Voice: live male-to-feminine voice changer.

pub mod analysis;
pub mod bt;
pub mod calib;
pub mod devices;
pub mod dsp;
pub mod eval;
pub mod gui;
pub mod neural;
pub mod params;
pub mod pw;
pub mod synth;
pub mod wav;

/// Engine sample rate.
pub const SR: f32 = 48000.0;
