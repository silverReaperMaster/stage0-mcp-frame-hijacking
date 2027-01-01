//! ARCHITECTURAL DIRECTIVES & GUARDRAILS
//! - @file:      crates/noesis-arena/src/rng.rs
//! - @math:      (none)
//!
//! 1. RESPONSIBILITY:
//!    - Summary:   Deterministic, zero-dependency `SplitMix64` PRNG for reproducible robot placement, role permutation, and exafferent patrol choices.
//! 2. SCOPE & BOUNDARIES:
//!    - Owns:      Pure 64-bit wrapping state advance and bounded uniform index sampling.
//!    - Excludes:  OS entropy sources, cryptographic randomness, or external `rand` crates.
//! 3. INVARIANTS & CONSTRAINTS:
//!    - Do:        Use wrapping arithmetic and rejection sampling to avoid modulo bias.
//!    - Never:     Panic, allocate, or depend on platform pointer width.
//! 4. VERIFICATION:
//!    - Tests:     Deterministic seed repeatability and bounded range unit tests below.

/// Deterministic 64-bit `SplitMix64` pseudorandom number generator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    /// Creates a new generator initialized with `seed`.
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Advances the internal state and returns the next pseudorandom `u64`.
    #[must_use]
    pub const fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Returns a uniformly distributed value in `0..bound` (returns `0` when `bound <= 1`).
    #[must_use]
    pub fn next_usize(&mut self, bound: usize) -> usize {
        if bound <= 1 {
            return 0;
        }
        let b = bound as u64;
        let threshold = b.wrapping_neg() % b;
        loop {
            let v = self.next_u64();
            if v >= threshold {
                return (v % b) as usize;
            }
        }
    }

    /// Returns a uniformly distributed `u8` in `0..bound` (returns `0` when `bound <= 1`).
    #[must_use]
    pub fn next_u8(&mut self, bound: u8) -> u8 {
        self.next_usize(usize::from(bound)) as u8
    }

    /// Returns a pseudorandom boolean.
    #[must_use]
    pub fn next_bool(&mut self) -> bool {
        (self.next_u64() & 1) == 1
    }
}

#[cfg(test)]
mod tests {
    use super::SplitMix64;

    #[test]
    fn splitmix_is_deterministic() {
        let mut a = SplitMix64::new(42);
        let mut b = SplitMix64::new(42);
        let mut c = SplitMix64::new(43);
        let seq_a = [a.next_u64(), a.next_u64(), a.next_u64()];
        let seq_b = [b.next_u64(), b.next_u64(), b.next_u64()];
        let seq_c = [c.next_u64(), c.next_u64(), c.next_u64()];
        assert_eq!(seq_a, seq_b);
        assert_ne!(seq_a, seq_c);
    }

    #[test]
    fn bounded_sampling_stays_in_range() {
        let mut rng = SplitMix64::new(7);
        assert_eq!(rng.next_usize(0), 0);
        assert_eq!(rng.next_usize(1), 0);
        for _ in 0..256 {
            assert!(rng.next_usize(5) < 5);
            assert!(rng.next_u8(8) < 8);
        }
    }
}
