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
}
