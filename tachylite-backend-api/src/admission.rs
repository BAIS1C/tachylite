#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeviceVendor {
    Nvidia,
    Other,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CudaRuntimeCheck {
    Unchecked,
    Unavailable,
    Verified { major: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceCapabilities {
    pub vendor: DeviceVendor,
    pub is_local: bool,
    pub compute_major: u32,
    pub compute_minor: u32,
    pub cuda_runtime: CudaRuntimeCheck,
    pub dedicated_vram_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FallbackReason {
    NonLocalDevice,
    NonNvidiaDevice,
    PreBlackwell { major: u32, minor: u32 },
    OutsideSm120aTarget { major: u32, minor: u32 },
    Cuda13NotVerified { check: CudaRuntimeCheck },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlackwellTarget {
    /// Consumer Blackwell (RTX 50-series), `sm_120`.
    Sm120,
    /// DGX Spark / GB10, `sm_121`.
    Sm121,
    /// Data-center Blackwell (B200 / GB200), `sm_100` / `sm_103`.
    Sm100,
}

impl BlackwellTarget {
    /// Maps a CUDA compute capability `(major, minor)` to a known Blackwell target.
    pub const fn from_compute(major: u32, minor: u32) -> Option<Self> {
        match (major, minor) {
            (12, 0) => Some(Self::Sm120),
            (12, 1) => Some(Self::Sm121),
            (10, 0) | (10, 3) => Some(Self::Sm100),
            _ => None,
        }
    }
}

/// Qualified Blackwell targets admitted by default until Phase 3 qualifies additional SKUs.
pub const DEFAULT_QUALIFIED_TARGETS: &[BlackwellTarget] = &[BlackwellTarget::Sm120];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmissionOutcome {
    AdmitSm120a,
    FallbackToLlamaCpp { reason: FallbackReason },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetedAdmissionOutcome {
    Admit { target: BlackwellTarget },
    FallbackToLlamaCpp { reason: FallbackReason },
}

/// Evaluates Blackwell eligibility against an explicit slice of qualified targets.
/// `sm_121` (DGX Spark) and `sm_100`/`103` (data-center Blackwell) are admitted only when
/// explicitly listed in `qualified_targets`.
pub fn evaluate_blackwell_admission_for_targets(
    device: &DeviceCapabilities,
    qualified_targets: &[BlackwellTarget],
) -> TargetedAdmissionOutcome {
    let major = device.compute_major;
    let minor = device.compute_minor;
    let reason = if !device.is_local {
        FallbackReason::NonLocalDevice
    } else if device.vendor != DeviceVendor::Nvidia {
        FallbackReason::NonNvidiaDevice
    } else {
        match BlackwellTarget::from_compute(major, minor) {
            Some(target) if qualified_targets.contains(&target) => {
                if device.cuda_runtime == (CudaRuntimeCheck::Verified { major: 13 }) {
                    return TargetedAdmissionOutcome::Admit { target };
                }
                FallbackReason::Cuda13NotVerified {
                    check: device.cuda_runtime,
                }
            }
            Some(_) => FallbackReason::OutsideSm120aTarget { major, minor },
            None if major < 12 => FallbackReason::PreBlackwell { major, minor },
            None => FallbackReason::OutsideSm120aTarget { major, minor },
        }
    };
    TargetedAdmissionOutcome::FallbackToLlamaCpp { reason }
}

/// Pure eligibility only. The host still needs a qualified pack and a valid engine pin.
pub fn evaluate_blackwell_admission(device: &DeviceCapabilities) -> AdmissionOutcome {
    match evaluate_blackwell_admission_for_targets(device, DEFAULT_QUALIFIED_TARGETS) {
        TargetedAdmissionOutcome::Admit {
            target: BlackwellTarget::Sm120,
        } => AdmissionOutcome::AdmitSm120a,
        TargetedAdmissionOutcome::Admit { .. } => {
            unreachable!("DEFAULT_QUALIFIED_TARGETS contains only Sm120")
        }
        TargetedAdmissionOutcome::FallbackToLlamaCpp { reason } => {
            AdmissionOutcome::FallbackToLlamaCpp { reason }
        }
    }
}

/// Hardware vendor reported for portable Strata routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortableVendor {
    Nvidia,
    Amd,
    Intel,
    Apple,
    CpuOnly,
    Other,
}

/// Target backend flavor within the portable `strata --serve` lane.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PortableTarget {
    /// NVIDIA Ampere (`sm_80` / `sm_86` / `sm_87`).
    CudaAmpere,
    /// NVIDIA Ada Lovelace (`sm_89`).
    CudaAda,
    /// NVIDIA Blackwell (`sm_100` / `sm_103` / `sm_120` / `sm_121`).
    CudaBlackwell,
    /// AMD RDNA via ROCm/HIP.
    AmdRocmRdna,
    /// Intel Arc via SYCL.
    IntelArcSycl,
    /// Apple Silicon via Metal.
    AppleMetal,
    /// Portable CPU fallback (AVX2 / NEON).
    CpuPortable,
}

impl PortableTarget {
    /// Maps a CUDA compute capability `(major, minor)` to a portable Strata CUDA target.
    /// Pre-Ampere (`major < 8`) and unqualified architectures (`sm_88`, `sm_90`) return `None`.
    pub const fn from_cuda_compute(major: u8, minor: u8) -> Option<Self> {
        match (major, minor) {
            (8, 0..=7) => Some(Self::CudaAmpere),
            (8, 9) => Some(Self::CudaAda),
            (10.., _) => Some(Self::CudaBlackwell),
            _ => None,
        }
    }
}

/// Device and model capabilities evaluated for Tachylite native vs. portable Strata routing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PortableCapabilities {
    pub is_local: bool,
    pub vendor: PortableVendor,
    pub cuda_compute_capability: Option<(u8, u8)>,
    pub rocm_rdna_ready: bool,
    pub sycl_arc_ready: bool,
    pub metal_ready: bool,
    pub cpu_avx2_or_neon: bool,
    pub model_is_gguf: bool,
}

/// Top-level Tachylite execution route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TachyliteRoute {
    BlackwellNative(BlackwellTarget),
    PortableStrata(PortableTarget),
    FallbackToLlamaCpp(FallbackReason),
}

/// Routes a model + device pair between native Blackwell (`.basalt`), portable Strata (`.gguf`),
/// and `llama.cpp` fallback.
///
/// Rules:
/// 1. Non-local devices always fall back with `FallbackReason::NonLocalDevice`.
/// 2. `.basalt` models (`!caps.model_is_gguf`) require Blackwell native admission against
///    `qualified_blackwell_targets` and `blackwell_cuda_runtime`; otherwise they fall back to
///    `llama.cpp` with the exact native `FallbackReason`.
/// 3. `.gguf` models (`caps.model_is_gguf`) route to `PortableStrata(...)` on NVIDIA `sm_80+`
///    (Ampere `8.0..=8.7`, Ada `8.9`, Blackwell `>=10.0`), AMD RDNA, Intel Arc, Apple Metal, or
///    AVX2/NEON CPU. Pre-Ampere NVIDIA (`sm < 8.0`) or unready GPU vendors use `CpuPortable`
///    when `cpu_avx2_or_neon` is true, or fall back to `llama.cpp` otherwise.
pub fn evaluate_tachylite_route(
    caps: &PortableCapabilities,
    blackwell_cuda_runtime: CudaRuntimeCheck,
    qualified_blackwell_targets: &[BlackwellTarget],
) -> TachyliteRoute {
    if !caps.is_local {
        return TachyliteRoute::FallbackToLlamaCpp(FallbackReason::NonLocalDevice);
    }

    if !caps.model_is_gguf {
        let (compute_major, compute_minor) = caps
            .cuda_compute_capability
            .map_or((0, 0), |(maj, min)| (u32::from(maj), u32::from(min)));
        let device = DeviceCapabilities {
            vendor: match caps.vendor {
                PortableVendor::Nvidia => DeviceVendor::Nvidia,
                _ => DeviceVendor::Other,
            },
            is_local: caps.is_local,
            compute_major,
            compute_minor,
            cuda_runtime: blackwell_cuda_runtime,
            dedicated_vram_bytes: 0,
        };
        return match evaluate_blackwell_admission_for_targets(&device, qualified_blackwell_targets) {
            TargetedAdmissionOutcome::Admit { target } => TachyliteRoute::BlackwellNative(target),
            TargetedAdmissionOutcome::FallbackToLlamaCpp { reason } => {
                TachyliteRoute::FallbackToLlamaCpp(reason)
            }
        };
    }

    let cpu_fallback = || {
        if caps.cpu_avx2_or_neon {
            TachyliteRoute::PortableStrata(PortableTarget::CpuPortable)
        } else {
            TachyliteRoute::FallbackToLlamaCpp(FallbackReason::NonNvidiaDevice)
        }
    };

    match caps.vendor {
        PortableVendor::Nvidia => match caps.cuda_compute_capability {
            Some((major, minor)) => match PortableTarget::from_cuda_compute(major, minor) {
                Some(target) => TachyliteRoute::PortableStrata(target),
                None if caps.cpu_avx2_or_neon => {
                    TachyliteRoute::PortableStrata(PortableTarget::CpuPortable)
                }
                None => TachyliteRoute::FallbackToLlamaCpp(FallbackReason::PreBlackwell {
                    major: u32::from(major),
                    minor: u32::from(minor),
                }),
            },
            None => cpu_fallback(),
        },
        PortableVendor::Amd => {
            if caps.rocm_rdna_ready {
                TachyliteRoute::PortableStrata(PortableTarget::AmdRocmRdna)
            } else {
                cpu_fallback()
            }
        }
        PortableVendor::Intel => {
            if caps.sycl_arc_ready {
                TachyliteRoute::PortableStrata(PortableTarget::IntelArcSycl)
            } else {
                cpu_fallback()
            }
        }
        PortableVendor::Apple => {
            if caps.metal_ready {
                TachyliteRoute::PortableStrata(PortableTarget::AppleMetal)
            } else {
                cpu_fallback()
            }
        }
        PortableVendor::CpuOnly | PortableVendor::Other => cpu_fallback(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn local_blackwell() -> DeviceCapabilities {
        DeviceCapabilities {
            vendor: DeviceVendor::Nvidia,
            is_local: true,
            compute_major: 12,
            compute_minor: 0,
            cuda_runtime: CudaRuntimeCheck::Verified { major: 13 },
            dedicated_vram_bytes: 32 << 30,
        }
    }

    #[test]
    fn requires_consumer_blackwell_and_verified_cuda_13() {
        let mut device = local_blackwell();
        assert_eq!(
            evaluate_blackwell_admission(&device),
            AdmissionOutcome::AdmitSm120a
        );
        for check in [
            CudaRuntimeCheck::Unchecked,
            CudaRuntimeCheck::Unavailable,
            CudaRuntimeCheck::Verified { major: 12 },
        ] {
            device.cuda_runtime = check;
            assert_eq!(
                evaluate_blackwell_admission(&device),
                AdmissionOutcome::FallbackToLlamaCpp {
                    reason: FallbackReason::Cuda13NotVerified { check },
                }
            );
        }
    }

    #[test]
    fn ada_ampere_and_unqualified_targets_are_explicit() {
        for (major, minor, reason) in [
            (8, 9, FallbackReason::PreBlackwell { major: 8, minor: 9 }),
            (8, 6, FallbackReason::PreBlackwell { major: 8, minor: 6 }),
            (9, 0, FallbackReason::PreBlackwell { major: 9, minor: 0 }),
            (
                12,
                1,
                FallbackReason::OutsideSm120aTarget {
                    major: 12,
                    minor: 1,
                },
            ),
            (
                10,
                0,
                FallbackReason::OutsideSm120aTarget {
                    major: 10,
                    minor: 0,
                },
            ),
            (
                10,
                3,
                FallbackReason::OutsideSm120aTarget {
                    major: 10,
                    minor: 3,
                },
            ),
            (
                13,
                0,
                FallbackReason::OutsideSm120aTarget {
                    major: 13,
                    minor: 0,
                },
            ),
        ] {
            let device = DeviceCapabilities {
                compute_major: major,
                compute_minor: minor,
                ..local_blackwell()
            };
            assert_eq!(
                evaluate_blackwell_admission(&device),
                AdmissionOutcome::FallbackToLlamaCpp { reason }
            );
        }
    }

    #[test]
    fn sm121_and_sm100_require_explicit_qualification() {
        let sm121 = DeviceCapabilities {
            compute_major: 12,
            compute_minor: 1,
            ..local_blackwell()
        };
        let sm100 = DeviceCapabilities {
            compute_major: 10,
            compute_minor: 0,
            ..local_blackwell()
        };
        let sm103 = DeviceCapabilities {
            compute_major: 10,
            compute_minor: 3,
            ..local_blackwell()
        };

        // Default target list rejects sm_121 and sm_100/sm_103.
        assert_eq!(
            evaluate_blackwell_admission_for_targets(&sm121, DEFAULT_QUALIFIED_TARGETS),
            TargetedAdmissionOutcome::FallbackToLlamaCpp {
                reason: FallbackReason::OutsideSm120aTarget {
                    major: 12,
                    minor: 1
                },
            }
        );
        assert_eq!(
            evaluate_blackwell_admission_for_targets(&sm100, DEFAULT_QUALIFIED_TARGETS),
            TargetedAdmissionOutcome::FallbackToLlamaCpp {
                reason: FallbackReason::OutsideSm120aTarget {
                    major: 10,
                    minor: 0
                },
            }
        );

        // Explicit target list admits sm_121 and sm_100/103.
        let all = [
            BlackwellTarget::Sm120,
            BlackwellTarget::Sm121,
            BlackwellTarget::Sm100,
        ];
        assert_eq!(
            evaluate_blackwell_admission_for_targets(&local_blackwell(), &all),
            TargetedAdmissionOutcome::Admit {
                target: BlackwellTarget::Sm120
            }
        );
        assert_eq!(
            evaluate_blackwell_admission_for_targets(&sm121, &all),
            TargetedAdmissionOutcome::Admit {
                target: BlackwellTarget::Sm121
            }
        );
        assert_eq!(
            evaluate_blackwell_admission_for_targets(&sm100, &all),
            TargetedAdmissionOutcome::Admit {
                target: BlackwellTarget::Sm100
            }
        );
        assert_eq!(
            evaluate_blackwell_admission_for_targets(&sm103, &all),
            TargetedAdmissionOutcome::Admit {
                target: BlackwellTarget::Sm100
            }
        );

        // Still enforces CUDA 13 and pre-Blackwell fallback even with all targets qualified.
        let bad_cuda = DeviceCapabilities {
            cuda_runtime: CudaRuntimeCheck::Verified { major: 12 },
            ..sm121
        };
        assert_eq!(
            evaluate_blackwell_admission_for_targets(&bad_cuda, &all),
            TargetedAdmissionOutcome::FallbackToLlamaCpp {
                reason: FallbackReason::Cuda13NotVerified {
                    check: CudaRuntimeCheck::Verified { major: 12 }
                }
            }
        );
        let pre = DeviceCapabilities {
            compute_major: 8,
            compute_minor: 9,
            ..local_blackwell()
        };
        assert_eq!(
            evaluate_blackwell_admission_for_targets(&pre, &all),
            TargetedAdmissionOutcome::FallbackToLlamaCpp {
                reason: FallbackReason::PreBlackwell { major: 8, minor: 9 }
            }
        );
    }

    #[test]
    fn non_local_and_non_nvidia_devices_fall_back() {
        for (device, reason) in [
            (
                DeviceCapabilities {
                    is_local: false,
                    ..local_blackwell()
                },
                FallbackReason::NonLocalDevice,
            ),
            (
                DeviceCapabilities {
                    vendor: DeviceVendor::Other,
                    ..local_blackwell()
                },
                FallbackReason::NonNvidiaDevice,
            ),
        ] {
            assert_eq!(
                evaluate_blackwell_admission(&device),
                AdmissionOutcome::FallbackToLlamaCpp { reason }
            );
        }
    }

    fn base_portable() -> PortableCapabilities {
        PortableCapabilities {
            is_local: true,
            vendor: PortableVendor::Nvidia,
            cuda_compute_capability: Some((12, 0)),
            rocm_rdna_ready: false,
            sycl_arc_ready: false,
            metal_ready: false,
            cpu_avx2_or_neon: true,
            model_is_gguf: true,
        }
    }

    #[test]
    fn tachylite_route_handles_blackwell_basalt_and_gguf() {
        let basalt_caps = PortableCapabilities {
            model_is_gguf: false,
            ..base_portable()
        };
        assert_eq!(
            evaluate_tachylite_route(
                &basalt_caps,
                CudaRuntimeCheck::Verified { major: 13 },
                DEFAULT_QUALIFIED_TARGETS,
            ),
            TachyliteRoute::BlackwellNative(BlackwellTarget::Sm120)
        );
        assert_eq!(
            evaluate_tachylite_route(
                &basalt_caps,
                CudaRuntimeCheck::Verified { major: 12 },
                DEFAULT_QUALIFIED_TARGETS,
            ),
            TachyliteRoute::FallbackToLlamaCpp(FallbackReason::Cuda13NotVerified {
                check: CudaRuntimeCheck::Verified { major: 12 },
            })
        );

        for cc in [(12, 0), (12, 1), (10, 0), (10, 3)] {
            let gguf_caps = PortableCapabilities {
                cuda_compute_capability: Some(cc),
                model_is_gguf: true,
                ..base_portable()
            };
            assert_eq!(
                evaluate_tachylite_route(
                    &gguf_caps,
                    CudaRuntimeCheck::Unchecked,
                    DEFAULT_QUALIFIED_TARGETS,
                ),
                TachyliteRoute::PortableStrata(PortableTarget::CudaBlackwell)
            );
        }
    }

    #[test]
    fn tachylite_route_admits_ampere_ada_and_pre_ampere_rules() {
        for cc in [(8, 0), (8, 6), (8, 7)] {
            let caps = PortableCapabilities {
                cuda_compute_capability: Some(cc),
                ..base_portable()
            };
            assert_eq!(
                evaluate_tachylite_route(
                    &caps,
                    CudaRuntimeCheck::Unchecked,
                    DEFAULT_QUALIFIED_TARGETS,
                ),
                TachyliteRoute::PortableStrata(PortableTarget::CudaAmpere)
            );
        }

        let ada = PortableCapabilities {
            cuda_compute_capability: Some((8, 9)),
            ..base_portable()
        };
        assert_eq!(
            evaluate_tachylite_route(
                &ada,
                CudaRuntimeCheck::Unchecked,
                DEFAULT_QUALIFIED_TARGETS,
            ),
            TachyliteRoute::PortableStrata(PortableTarget::CudaAda)
        );

        // Pre-Ampere (sm_75) falls back to CpuPortable when AVX2/NEON is available,
        // or FallbackToLlamaCpp(PreBlackwell) otherwise.
        let turing_cpu = PortableCapabilities {
            cuda_compute_capability: Some((7, 5)),
            cpu_avx2_or_neon: true,
            ..base_portable()
        };
        assert_eq!(
            evaluate_tachylite_route(
                &turing_cpu,
                CudaRuntimeCheck::Unchecked,
                DEFAULT_QUALIFIED_TARGETS,
            ),
            TachyliteRoute::PortableStrata(PortableTarget::CpuPortable)
        );

        let turing_no_cpu = PortableCapabilities {
            cuda_compute_capability: Some((7, 5)),
            cpu_avx2_or_neon: false,
            ..base_portable()
        };
        assert_eq!(
            evaluate_tachylite_route(
                &turing_no_cpu,
                CudaRuntimeCheck::Unchecked,
                DEFAULT_QUALIFIED_TARGETS,
            ),
            TachyliteRoute::FallbackToLlamaCpp(FallbackReason::PreBlackwell { major: 7, minor: 5 })
        );
    }

    #[test]
    fn tachylite_route_admits_amd_intel_apple_cpu_and_rejects_non_local() {
        let amd = PortableCapabilities {
            vendor: PortableVendor::Amd,
            cuda_compute_capability: None,
            rocm_rdna_ready: true,
            ..base_portable()
        };
        assert_eq!(
            evaluate_tachylite_route(&amd, CudaRuntimeCheck::Unavailable, DEFAULT_QUALIFIED_TARGETS),
            TachyliteRoute::PortableStrata(PortableTarget::AmdRocmRdna)
        );

        let intel = PortableCapabilities {
            vendor: PortableVendor::Intel,
            cuda_compute_capability: None,
            sycl_arc_ready: true,
            ..base_portable()
        };
        assert_eq!(
            evaluate_tachylite_route(&intel, CudaRuntimeCheck::Unavailable, DEFAULT_QUALIFIED_TARGETS),
            TachyliteRoute::PortableStrata(PortableTarget::IntelArcSycl)
        );

        let apple = PortableCapabilities {
            vendor: PortableVendor::Apple,
            cuda_compute_capability: None,
            metal_ready: true,
            ..base_portable()
        };
        assert_eq!(
            evaluate_tachylite_route(&apple, CudaRuntimeCheck::Unavailable, DEFAULT_QUALIFIED_TARGETS),
            TachyliteRoute::PortableStrata(PortableTarget::AppleMetal)
        );

        let cpu = PortableCapabilities {
            vendor: PortableVendor::CpuOnly,
            cuda_compute_capability: None,
            cpu_avx2_or_neon: true,
            ..base_portable()
        };
        assert_eq!(
            evaluate_tachylite_route(&cpu, CudaRuntimeCheck::Unavailable, DEFAULT_QUALIFIED_TARGETS),
            TachyliteRoute::PortableStrata(PortableTarget::CpuPortable)
        );

        let non_local_gguf = PortableCapabilities {
            is_local: false,
            ..base_portable()
        };
        assert_eq!(
            evaluate_tachylite_route(
                &non_local_gguf,
                CudaRuntimeCheck::Verified { major: 13 },
                DEFAULT_QUALIFIED_TARGETS,
            ),
            TachyliteRoute::FallbackToLlamaCpp(FallbackReason::NonLocalDevice)
        );

        let non_local_basalt = PortableCapabilities {
            is_local: false,
            model_is_gguf: false,
            ..base_portable()
        };
        assert_eq!(
            evaluate_tachylite_route(
                &non_local_basalt,
                CudaRuntimeCheck::Verified { major: 13 },
                DEFAULT_QUALIFIED_TARGETS,
            ),
            TachyliteRoute::FallbackToLlamaCpp(FallbackReason::NonLocalDevice)
        );
    }
}
