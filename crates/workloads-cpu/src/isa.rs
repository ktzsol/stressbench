//! Runtime ISA selection for the SIMD-dispatched workloads.
use workload_api::{ErrorKind, WlError};

/// Instruction-set tiers, ascending width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Isa {
    Sse2,
    Avx2,
    Avx512,
}

impl Isa {
    pub(crate) const ALL: [Isa; 3] = [Isa::Sse2, Isa::Avx2, Isa::Avx512];

    pub(crate) fn name(self) -> &'static str {
        match self {
            Isa::Sse2 => "sse2",
            Isa::Avx2 => "avx2",
            Isa::Avx512 => "avx512",
        }
    }

    pub(crate) fn width_bits(self) -> u32 {
        match self {
            Isa::Sse2 => 128,
            Isa::Avx2 => 256,
            Isa::Avx512 => 512,
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn detected(self) -> bool {
        let avx2 = || is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        match self {
            Isa::Sse2 => true,
            Isa::Avx2 => avx2(),
            Isa::Avx512 => {
                avx2()
                    && is_x86_feature_detected!("avx512f")
                    && is_x86_feature_detected!("avx512vl")
                    && is_x86_feature_detected!("avx512dq")
                    && is_x86_feature_detected!("avx512bw")
            }
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    fn detected(self) -> bool {
        self == Isa::Sse2
    }
}

/// Proof that this CPU supports the wrapped ISA. The field is private, so the only constructors are in this module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Supported(Isa);

impl Supported {
    pub(crate) fn isa(self) -> Isa {
        self.0
    }

    /// "auto" picks the widest detected ISA; a named ISA must be detected.
    pub(crate) fn select(requested: &str) -> Result<Supported, WlError> {
        if requested == "auto" {
            return Ok(Self::all_detected().pop().unwrap_or(Supported(Isa::Sse2)));
        }
        let isa = Isa::ALL
            .into_iter()
            .find(|i| i.name() == requested)
            .ok_or_else(|| WlError::new(ErrorKind::Config, format!("unknown isa {requested}")))?;
        if isa.detected() {
            Ok(Supported(isa))
        } else {
            Err(WlError::new(ErrorKind::Unsupported, format!("isa {requested} not supported by this CPU")))
        }
    }

    /// Every detected ISA, ascending width.
    pub(crate) fn all_detected() -> Vec<Supported> {
        Isa::ALL.into_iter().filter(|i| i.detected()).map(Supported).collect()
    }
}
