//! Real-time DSP blocks.

pub mod chain;
pub mod fft;
pub mod filters;
pub mod intonation;
pub mod noise;
pub mod pitch;
pub mod shifter;

/// Flushes denormal floats to zero while alive (restores the previous mode
/// on drop). Decaying filter tails otherwise produce denormals, which are
/// very slow on some CPUs; the audio callback holds one of these.
pub struct DenormalGuard {
    #[allow(dead_code)]
    old: u64,
}

impl DenormalGuard {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            let old: u64;
            // SAFETY: reads/writes only the FP control register; FZ (bit 24)
            // changes rounding of subnormals, nothing memory related.
            unsafe {
                std::arch::asm!("mrs {}, fpcr", out(reg) old);
                std::arch::asm!("msr fpcr, {}", in(reg) old | (1 << 24));
            }
            DenormalGuard { old }
        }
        #[cfg(target_arch = "x86_64")]
        {
            let mut csr: u32 = 0;
            // SAFETY: stmxcsr/ldmxcsr on a local; FTZ (bit 15) + DAZ (bit 6).
            unsafe {
                std::arch::asm!("stmxcsr [{}]", in(reg) &mut csr);
                let new = csr | (1 << 15) | (1 << 6);
                std::arch::asm!("ldmxcsr [{}]", in(reg) &new);
            }
            DenormalGuard { old: csr as u64 }
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        DenormalGuard { old: 0 }
    }
}

impl Drop for DenormalGuard {
    fn drop(&mut self) {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: restores the value read in `new`.
        unsafe {
            std::arch::asm!("msr fpcr, {}", in(reg) self.old);
        }
        #[cfg(target_arch = "x86_64")]
        {
            let csr = self.old as u32;
            // SAFETY: restores the value read in `new`.
            unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &csr) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::DenormalGuard;
    use std::hint::black_box;

    #[test]
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    fn denormals_flush_inside_the_guard_only() {
        let tiny = black_box(f32::MIN_POSITIVE);
        assert!(black_box(tiny * 0.25) > 0.0);
        {
            let _g = DenormalGuard::new();
            assert_eq!(black_box(tiny * 0.25), 0.0);
        }
        assert!(black_box(tiny * 0.25) > 0.0);
    }
}
