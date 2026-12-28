//! CLI argument parsing for `tachylite-server`.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::num::NonZeroU32;
use std::path::PathBuf;
use tachylite_blackwell::v2::{DraftModeV2, GpuModeV2, KvPrecisionV2};

pub const MAX_EXPERT_SLOTS: u32 = 65_536;
pub const MIN_VRAM_RESERVE_MIB: u32 = 512;
pub const MAX_VRAM_RESERVE_MIB: u32 = 262_144;
pub const MIN_RAM_RESERVE_MIB: u32 = 512;
pub const MAX_RAM_RESERVE_MIB: u32 = 1_048_576;
pub const MAX_SPEC_WINDOW: u32 = 32;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaunchConfig {
    pub port: u16,
    pub bearer: String,
    pub model: PathBuf,
    #[cfg(feature = "portable")]
    #[allow(dead_code)]
    pub strata_bin: Option<PathBuf>,
    #[cfg(feature = "portable")]
    #[allow(dead_code)]
    pub mmproj: Option<PathBuf>,
    pub context: i32,
    pub batch: NonZeroU32,
    pub prefill: NonZeroU32,
    pub direct_ple: bool,
    pub kv: KvPrecisionV2,
    pub draft_mode: DraftModeV2,
    pub spec: Option<u32>,
    pub expert_cache: Option<NonZeroU32>,
    pub vram_reserve_mib: Option<NonZeroU32>,
    pub ram_reserve_mib: Option<NonZeroU32>,
    pub gpu_mode: GpuModeV2,
}

impl LaunchConfig {
    pub fn parse(args: impl IntoIterator<Item = OsString>) -> Result<Self, &'static str> {
        let mut values = BTreeMap::new();
        let mut args = args.into_iter();
        while let Some(option) = args.next() {
            let option = option.into_string().map_err(|_| "invalid launch flag")?;
            let value = args.next().ok_or("missing launch flag value")?;
            if values.insert(option, value).is_some() {
                return Err("duplicate launch flag");
            }
        }
        #[cfg(not(feature = "portable"))]
        if values.remove("--mmproj").is_some() {
            return Err("external projectors are unavailable in native Tachylite text chat");
        }
        #[cfg(feature = "portable")]
        let mmproj = match values.remove("--mmproj") {
            None => None,
            Some(raw) => {
                let path = PathBuf::from(raw);
                if !path.is_absolute() || !path.is_file() {
                    return Err("a readable absolute --mmproj path is required");
                }
                Some(path)
            }
        };
        #[cfg(feature = "portable")]
        let strata_bin = match values.remove("--strata-bin") {
            None => None,
            Some(raw) => {
                let path = PathBuf::from(raw);
                if !path.is_absolute() || !path.is_file() {
                    return Err("a readable absolute --strata-bin path is required");
                }
                Some(path)
            }
        };
        let model = PathBuf::from(values.remove("--model").ok_or("missing model path")?);
        let valid_ext = if cfg!(feature = "portable") {
            matches!(
                model.extension().and_then(OsStr::to_str),
                Some("basalt" | "gguf")
            )
        } else {
            model.extension() == Some(OsStr::new("basalt"))
        };
        if !model.is_absolute() || !valid_ext || !model.is_file() {
            return Err(if cfg!(feature = "portable") {
                "a readable absolute .basalt or .gguf model path is required"
            } else {
                "a readable absolute .basalt model path is required"
            });
        }
        let mut take = |key: &str| {
            values
                .remove(key)
                .and_then(|value| value.into_string().ok())
        };
        if take("--host").as_deref() != Some("127.0.0.1") {
            return Err("only IPv4 loopback listening is supported");
        }
        let port = take("--port")
            .and_then(|value| value.parse().ok())
            .filter(|port| *port != 0)
            .ok_or("invalid port")?;
        let bearer = take("--api-key")
            .filter(|key| key.len() == 64 && key.bytes().all(|byte| byte.is_ascii_hexdigit()))
            .ok_or("a 64-digit per-launch bearer is required")?;
        let context = positive(take("--ctx-size"))
            .and_then(|size| i32::try_from(size.get()).ok())
            .filter(|size| *size > 1)
            .ok_or("invalid context size")?;
        let batch = positive(take("--batch-size")).ok_or("invalid batch size")?;
        let prefill = match take("--ubatch-size") {
            None => batch,
            Some(size) => positive(Some(size))
                .filter(|size| *size <= batch)
                .ok_or("invalid microbatch size")?,
        };
        let ple = take("--ple-io")
            .filter(|mode| matches!(mode.as_str(), "ram" | "direct"))
            .ok_or("PLE placement must be ram or direct")?;
        let kv = match take("--kv") {
            None => KvPrecisionV2::Fp16,
            Some(v) => KvPrecisionV2::parse(&v).ok_or("invalid --kv precision")?,
        };
        let draft_mode = match take("--draft-mode") {
            None => DraftModeV2::Off,
            Some(v) => DraftModeV2::parse(&v).ok_or("invalid --draft-mode")?,
        };
        let spec = match take("--spec") {
            None => None,
            Some(v) => {
                let n: u32 = v.parse().map_err(|_| "invalid --spec window")?;
                if n > MAX_SPEC_WINDOW {
                    return Err("invalid --spec window");
                }
                Some(n)
            }
        };
        let expert_cache = match take("--expert-cache") {
            None => None,
            Some(size) => Some(
                positive(Some(size))
                    .filter(|size| size.get() <= MAX_EXPERT_SLOTS)
                    .ok_or("invalid expert cache size")?,
            ),
        };
        let gpu_mode = match take("--gpu-mode") {
            None => GpuModeV2::Single,
            Some(v) => GpuModeV2::parse(&v).ok_or("invalid --gpu-mode")?,
        };
        let vram_reserve_mib = match values.remove("--vram-reserve-mib") {
            None => None,
            Some(value) => Some(
                positive(value.into_string().ok())
                    .filter(|reserve| {
                        (MIN_VRAM_RESERVE_MIB..=MAX_VRAM_RESERVE_MIB).contains(&reserve.get())
                    })
                    .ok_or("invalid VRAM reserve")?,
            ),
        };
        let ram_reserve_mib = match values.remove("--ram-reserve-mib") {
            None => None,
            Some(value) => Some(
                positive(value.into_string().ok())
                    .filter(|reserve| {
                        (MIN_RAM_RESERVE_MIB..=MAX_RAM_RESERVE_MIB).contains(&reserve.get())
                    })
                    .ok_or("invalid RAM reserve")?,
            ),
        };
        if !values.is_empty() {
            return Err("unknown launch flag");
        }
        Ok(Self {
            port,
            bearer,
            model,
            #[cfg(feature = "portable")]
            strata_bin,
            #[cfg(feature = "portable")]
            mmproj,
            context,
            batch,
            prefill,
            direct_ple: ple == "direct",
            kv,
            draft_mode,
            spec,
            expert_cache,
            vram_reserve_mib,
            ram_reserve_mib,
            gpu_mode,
        })
    }
}

fn positive(value: Option<String>) -> Option<NonZeroU32> {
    value?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn temp_basalt(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("tachylite_server_launch_tests");
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join(name);
        fs::write(&path, b"BASALTMF").unwrap();
        path
    }

    fn base_args(model: &PathBuf) -> Vec<OsString> {
        [
            "--model",
            model.to_str().unwrap(),
            "--host",
            "127.0.0.1",
            "--port",
            "18080",
            "--api-key",
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
            "--ctx-size",
            "32768",
            "--batch-size",
            "512",
            "--ple-io",
            "direct",
        ]
        .into_iter()
        .map(OsString::from)
        .collect()
    }

    #[test]
    fn accepts_all_v2_kv_draft_spec_ram_gpu_and_65536_expert_slots() {
        let model = temp_basalt("v2_flags.basalt");
        for kv in ["fp16", "int8", "fp8", "k8v5", "k8v4", "q4_0", "nvfp4"] {
            let mut args = base_args(&model);
            args.extend([OsString::from("--kv"), OsString::from(kv)]);
            let cfg = LaunchConfig::parse(args).unwrap();
            assert_eq!(cfg.kv.cli_name(), kv);
        }
        for mode in ["off", "auto", "mtp", "dspark", "dflash2"] {
            let mut args = base_args(&model);
            args.extend([OsString::from("--draft-mode"), OsString::from(mode)]);
            let cfg = LaunchConfig::parse(args).unwrap();
            assert_eq!(cfg.draft_mode.cli_name(), mode);
        }
        for gpu in ["single", "peer", "split"] {
            let mut args = base_args(&model);
            args.extend([OsString::from("--gpu-mode"), OsString::from(gpu)]);
            let cfg = LaunchConfig::parse(args).unwrap();
            assert_eq!(cfg.gpu_mode.cli_name(), gpu);
        }

        let mut full = base_args(&model);
        full.extend(
            [
                "--spec",
                "32",
                "--expert-cache",
                "65536",
                "--ram-reserve-mib",
                "1048576",
                "--vram-reserve-mib",
                "512",
                "--gpu-mode",
                "split",
            ]
            .into_iter()
            .map(OsString::from),
        );
        let cfg = LaunchConfig::parse(full).unwrap();
        assert_eq!(cfg.spec, Some(32));
        assert_eq!(cfg.expert_cache.map(NonZeroU32::get), Some(65_536));
        assert_eq!(cfg.ram_reserve_mib.map(NonZeroU32::get), Some(1_048_576));
        assert_eq!(cfg.gpu_mode, GpuModeV2::Split);
        let _ = fs::remove_file(&model);
    }

    #[test]
    fn rejects_out_of_range_and_non_loopback_flags() {
        let model = temp_basalt("v2_reject.basalt");
        for bad in [
            vec!["--kv", "bf16"],
            vec!["--draft-mode", "unknown"],
            vec!["--spec", "33"],
            vec!["--expert-cache", "65537"],
            vec!["--ram-reserve-mib", "256"],
            vec!["--ram-reserve-mib", "1048577"],
            vec!["--gpu-mode", "tensor"],
        ] {
            let mut args = base_args(&model);
            args.extend(bad.into_iter().map(OsString::from));
            assert!(LaunchConfig::parse(args).is_err());
        }

        let mut non_loopback = base_args(&model);
        let host_pos = non_loopback
            .iter()
            .position(|v| v == "--host")
            .unwrap();
        non_loopback[host_pos + 1] = OsString::from("0.0.0.0");
        assert!(LaunchConfig::parse(non_loopback).is_err());
        let _ = fs::remove_file(&model);
    }

    #[cfg(feature = "portable")]
    #[test]
    fn portable_accepts_gguf_strata_bin_and_mmproj() {
        let model = temp_basalt("portable_model.gguf");
        let strata_bin = temp_basalt("strata_placeholder.exe");
        let mmproj = temp_basalt("mmproj.gguf");

        let mut args = base_args(&model);
        args.extend([
            OsString::from("--strata-bin"),
            strata_bin.as_os_str().to_os_string(),
            OsString::from("--mmproj"),
            mmproj.as_os_str().to_os_string(),
        ]);

        let cfg = LaunchConfig::parse(args).expect("portable GGUF + strata-bin + mmproj");
        assert_eq!(cfg.model, model);
        assert_eq!(cfg.strata_bin.as_ref(), Some(&strata_bin));
        assert_eq!(cfg.mmproj.as_ref(), Some(&mmproj));

        // Basalt models without strata-bin/mmproj also remain valid under portable.
        let basalt = temp_basalt("portable_basalt.basalt");
        let cfg_basalt = LaunchConfig::parse(base_args(&basalt)).expect("basalt under portable");
        assert_eq!(cfg_basalt.strata_bin, None);
        assert_eq!(cfg_basalt.mmproj, None);

        // Relative paths and unsupported model extensions are still refused.
        let mut bad_strata = base_args(&model);
        bad_strata.extend([OsString::from("--strata-bin"), OsString::from("relative.exe")]);
        assert!(LaunchConfig::parse(bad_strata).is_err());

        let mut bad_mmproj = base_args(&model);
        bad_mmproj.extend([OsString::from("--mmproj"), OsString::from("relative.gguf")]);
        assert!(LaunchConfig::parse(bad_mmproj).is_err());

        let bad_ext = temp_basalt("not_a_model.bin");
        assert!(LaunchConfig::parse(base_args(&bad_ext)).is_err());

        let _ = fs::remove_file(&model);
        let _ = fs::remove_file(&strata_bin);
        let _ = fs::remove_file(&mmproj);
        let _ = fs::remove_file(&basalt);
        let _ = fs::remove_file(&bad_ext);
    }
}
