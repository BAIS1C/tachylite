//! Windows commit headroom for DeepSeek 4.1 on the pinned Basalt 0.11 loader.
use std::num::NonZeroU32;

const MIB: u64 = 1 << 20;
const BASALT_DEFAULT_MIB: u64 = 2048;
const SETUP_MARGIN_MIB: u64 = 2048;

#[derive(Clone, Copy)]
struct Available {
    physical: u64,
    commit: u64,
}

// Basalt sizes discrete host expert tiers from min(free RAM, free commit).
// Windows may also charge device allocations made *after* that reading.
// Protect up to the verified cards' combined capacity plus setup headroom.
// A commit surplus over free RAM already provides some or all of that room.
// Basalt still applies its own file-cache and post-plan allowances.
fn reserve_mib(memory: Option<Available>, gpu_bytes: u64) -> u32 {
    let surplus_mib = memory.map_or(0, |m| m.commit.saturating_sub(m.physical) / MIB);
    let device_mib = gpu_bytes.div_ceil(MIB);
    let extra = (device_mib + SETUP_MARGIN_MIB).saturating_sub(surplus_mib);
    (BASALT_DEFAULT_MIB + extra).min(1_048_576) as u32
}

pub(super) fn select(
    requested: Option<NonZeroU32>,
    deepseek41: bool,
    gpu_bytes: u64,
) -> Option<u32> {
    if let Some(mib) = requested {
        eprintln!("tachylite native: explicit ram_reserve_mib={mib}");
        return Some(mib.get());
    }
    if !deepseek41 || !cfg!(windows) {
        return None;
    }
    let memory = available();
    let reserve = reserve_mib(memory, gpu_bytes);
    let gpu_mib = gpu_bytes.div_ceil(MIB);
    if let Some(m) = memory {
        eprintln!(
            "tachylite native: Windows automatic ram_reserve_mib={reserve} physical_free_mib={} commit_free_mib={} dedicated_vram_mib={gpu_mib}",
            m.physical / MIB,
            m.commit / MIB,
        );
    } else {
        eprintln!(
            "tachylite native: Windows automatic ram_reserve_mib={reserve} memory_status=unavailable dedicated_vram_mib={gpu_mib}"
        );
    }
    Some(reserve)
}

#[cfg(windows)]
fn available() -> Option<Available> {
    // MEMORYSTATUSEX from sysinfoapi.h. ullAvailPageFile is the process's
    // remaining commit allowance, including RAM backed commitments.
    #[repr(C)]
    #[derive(Default)]
    struct MemoryStatusEx {
        length: u32,
        load: u32,
        total_phys: u64,
        avail_phys: u64,
        total_page_file: u64,
        avail_page_file: u64,
        total_virtual: u64,
        avail_virtual: u64,
        avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
    }
    let mut status = MemoryStatusEx {
        length: size_of::<MemoryStatusEx>() as u32,
        ..Default::default()
    };
    // SAFETY: the writable structure has the Win32 layout and initialized length.
    (unsafe { GlobalMemoryStatusEx(&mut status) } != 0).then_some(Available {
        physical: status.avail_phys,
        commit: status.avail_page_file,
    })
}

#[cfg(not(windows))]
fn available() -> Option<Available> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    const GIB: u64 = 1024 * MIB;

    #[test]
    fn only_unspecified_deepseek_reserves_are_automatic() {
        for deepseek in [true, false] {
            for mib in [512, 2048, 40960, 1_048_576] {
                assert_eq!(select(NonZeroU32::new(mib), deepseek, 32 * GIB), Some(mib));
            }
        }
        assert_eq!(select(None, false, 32 * GIB), None);
    }

    #[test]
    fn protects_only_the_uncovered_commit_charge() {
        let plan = |commit: u64| {
            reserve_mib(
                Some(Available {
                    physical: 80 * GIB,
                    commit,
                }),
                32 * GIB,
            )
        };
        assert_eq!(plan(44 * GIB), 36 * 1024);
        assert_eq!(plan(80 * GIB), 36 * 1024);
        assert_eq!(plan(104 * GIB), 12 * 1024);
        assert_eq!(plan(114 * GIB - 1), 2049);
        assert_eq!(plan(114 * GIB), 2048);
        assert_eq!(plan(u64::MAX), 2048);
    }

    #[test]
    fn unreadable_status_keeps_full_headroom_and_rounds_up() {
        assert_eq!(reserve_mib(None, 24 * GIB + 1), 28 * 1024 + 1);
        assert_eq!(reserve_mib(None, 2 * 32 * GIB), 68 * 1024);
        assert_eq!(reserve_mib(None, u64::MAX), 1_048_576);
    }
}
