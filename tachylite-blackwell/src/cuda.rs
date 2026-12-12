use std::fmt::Write;

use tachylite_backend_api::{
    AdmissionOutcome, CudaRuntimeCheck, DeviceCapabilities, DeviceVendor, FallbackReason,
    evaluate_blackwell_admission,
};
use thiserror::Error;

#[derive(Default)]
#[repr(C)]
struct RawProperties {
    dedicated_bytes: u64,
    compute_major: i32,
    compute_minor: i32,
    runtime_version: i32,
    uuid: [u8; 16],
}

unsafe extern "C" {
    fn tachylite_cuda_properties(ordinal: i32, out: *mut RawProperties) -> i32;
    fn tachylite_cuda_round_trip(ordinal: i32, input: u32, output: *mut u32) -> i32;
}

#[derive(Debug, Error)]
pub enum ProbeError {
    #[error("CUDA returned status {0}")]
    Cuda(i32),
    #[error("the current CUDA device does not match the requested GPU UUID (found {0})")]
    WrongDevice(String),
    #[error("Blackwell admission failed: {0:?}")]
    NotAdmitted(FallbackReason),
    #[error("the CUDA kernel returned an unexpected result")]
    InvalidResult,
}

/// Verify the current CUDA device against the caller's GPU UUID and run a small kernel.
pub fn verify_device(expected_uuid: &str) -> Result<DeviceCapabilities, ProbeError> {
    verify_device_at(expected_uuid, -1)
}

pub(crate) fn verify_device_at(
    expected_uuid: &str,
    ordinal: i32,
) -> Result<DeviceCapabilities, ProbeError> {
    let mut raw = RawProperties::default();
    // Both calls use initialized, writable memory of the exact C ABI type.
    let status = unsafe { tachylite_cuda_properties(ordinal, &mut raw) };
    if status != 0 {
        return Err(ProbeError::Cuda(status));
    }
    let mut uuid = String::from("GPU-");
    for (index, byte) in raw.uuid.iter().enumerate() {
        if matches!(index, 4 | 6 | 8 | 10) {
            uuid.push('-');
        }
        write!(uuid, "{byte:02x}").expect("writing to a String cannot fail");
    }
    if !uuid.eq_ignore_ascii_case(expected_uuid) {
        return Err(ProbeError::WrongDevice(uuid));
    }
    let device = DeviceCapabilities {
        vendor: DeviceVendor::Nvidia,
        is_local: true,
        compute_major: raw.compute_major as u32,
        compute_minor: raw.compute_minor as u32,
        cuda_runtime: CudaRuntimeCheck::Verified {
            major: (raw.runtime_version / 1000) as u32,
        },
        dedicated_vram_bytes: raw.dedicated_bytes,
    };
    if let AdmissionOutcome::FallbackToLlamaCpp { reason } = evaluate_blackwell_admission(&device) {
        return Err(ProbeError::NotAdmitted(reason));
    }
    let mut output = 0;
    let status = unsafe { tachylite_cuda_round_trip(ordinal, 41, &mut output) };
    if status != 0 {
        return Err(ProbeError::Cuda(status));
    }
    if output != 42 {
        return Err(ProbeError::InvalidResult);
    }
    Ok(device)
}
