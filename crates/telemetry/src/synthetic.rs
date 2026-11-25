//! Deterministic synthetic telemetry provider.
use crate::{ChannelDesc, ChannelKind, Reading, TelemetryProvider};

/// Local xorshift64* PRNG.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// Uniform in [0, 1).
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Synthetic provider producing deterministic clocks, temperature and power.
pub struct SyntheticProvider {
    rng: Rng,
    cores: u32,
    count: u64,
}

impl SyntheticProvider {
    /// Create a provider for `cores` cores, deterministic for `seed`.
    pub fn new(seed: u64, cores: u32) -> Self {
        Self { rng: Rng::new(seed), cores, count: 0 }
    }
}

impl TelemetryProvider for SyntheticProvider {
    fn name(&self) -> &str {
        "synthetic"
    }

    fn channels(&self) -> Vec<ChannelDesc> {
        let mut v = Vec::new();
        for i in 0..self.cores {
            v.push(ChannelDesc {
                id: format!("synthetic.core{i}_clock"),
                name: format!("Core {i} clock"),
                unit: "MHz".into(),
                kind: ChannelKind::ClockMhz,
            });
            v.push(ChannelDesc {
                id: format!("synthetic.core{i}_eff_clock"),
                name: format!("Core {i} effective clock"),
                unit: "MHz".into(),
                kind: ChannelKind::EffectiveClockMhz,
            });
        }
        v.push(ChannelDesc {
            id: "synthetic.package_temp".into(),
            name: "Package temperature".into(),
            unit: "C".into(),
            kind: ChannelKind::TemperatureC,
        });
        v.push(ChannelDesc {
            id: "synthetic.package_power".into(),
            name: "Package power".into(),
            unit: "W".into(),
            kind: ChannelKind::PowerW,
        });
        v
    }

    fn sample(&mut self) -> Vec<Reading> {
        let n = self.count as f64;
        self.count += 1;
        let mut out = Vec::with_capacity(self.cores as usize * 2 + 2);
        for i in 0..self.cores {
            let phase = f64::from(i) * 0.7;
            let clock = 5000.0 + 50.0 * (n * 0.1 + phase).sin();
            let mut factor = 0.97 + 0.03 * self.rng.next_f64();
            if self.rng.next_u64().is_multiple_of(25) {
                factor -= 0.05; // occasional dip
            }
            out.push(Reading { channel: format!("synthetic.core{i}_clock"), value: clock });
            out.push(Reading { channel: format!("synthetic.core{i}_eff_clock"), value: clock * factor });
        }
        let temp = 85.0 - 45.0 * (-n / 40.0).exp();
        let power = 150.0 + 20.0 * (2.0 * self.rng.next_f64() - 1.0);
        out.push(Reading { channel: "synthetic.package_temp".into(), value: temp });
        out.push(Reading { channel: "synthetic.package_power".into(), value: power });
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn same_seed_same_samples() {
        let mut a = SyntheticProvider::new(7, 4);
        let mut b = SyntheticProvider::new(7, 4);
        for _ in 0..100 {
            let (x, y) = (a.sample(), b.sample());
            assert_eq!(x.len(), y.len());
            for (p, q) in x.iter().zip(&y) {
                assert_eq!(p.channel, q.channel);
                assert_eq!(p.value.to_bits(), q.value.to_bits());
            }
        }
    }

    #[test]
    fn channel_ids_unique() {
        let p = SyntheticProvider::new(1, 8);
        let ch = p.channels();
        let set: HashSet<_> = ch.iter().map(|c| c.id.clone()).collect();
        assert_eq!(set.len(), ch.len());
    }

    #[test]
    fn reading_for_every_channel() {
        let mut p = SyntheticProvider::new(1, 3);
        let ids: HashSet<_> = p.channels().into_iter().map(|c| c.id).collect();
        let got: HashSet<_> = p.sample().into_iter().map(|r| r.channel).collect();
        assert_eq!(ids, got);
    }
}
