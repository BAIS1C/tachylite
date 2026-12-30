//! CLI argument parsing for `tachylite-server`.

use std::collections::BTreeMap;
use std::ffi::{OsStr, OsString};
use std::num::NonZeroU32;
use std::path::PathBuf;
#[cfg(feature = "portable")]
use std::{fs::File, io::Read, path::Path};
use tachylite_blackwell::v2::{DraftModeV2, GpuModeV2, KvPrecisionV2};
#[cfg(feature = "portable")]
use tachylite_portable::strata::StrataDialect;

pub const MAX_EXPERT_SLOTS: u32 = 65_536;
pub const MIN_VRAM_RESERVE_MIB: u32 = 512;
pub const MAX_VRAM_RESERVE_MIB: u32 = 262_144;
pub const MIN_RAM_RESERVE_MIB: u32 = 512;
pub const MAX_RAM_RESERVE_MIB: u32 = 1_048_576;
pub const MAX_SPEC_WINDOW: u32 = 32;

// Strata 64056e7, generate.cpp (q4_lite) and glimmer_main.cpp.
// Muse's --kv applies to global attention only. SWA retains its own default.
#[cfg(feature = "portable")]
pub(crate) fn strata_kv_formats(dialect: StrataDialect) -> &'static [&'static str] {
    match dialect {
        StrataDialect::V0242Main => &["fp16", "bf16", "int8", "fp8", "q4_0", "k8v4"],
        StrataDialect::V0242Muse => &["auto", "fp16", "q8_0", "q5_0", "q4_0", "q4_1", "nvfp4"],
        StrataDialect::Legacy => &[],
    }
}

#[cfg(feature = "portable")]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StrataMainFiles {
    pub(crate) pack: PathBuf,
    pub(crate) ple: Option<PathBuf>,
    pub(crate) mmap_experts: bool,
    pub(crate) expert_profile: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaunchConfig {
    pub port: u16,
    pub bearer: String,
    pub model: PathBuf,
    #[cfg(feature = "portable")]
    #[allow(dead_code)]
    pub strata_bin: Option<PathBuf>,
    #[cfg(feature = "portable")]
    pub strata_dialect: StrataDialect,
    #[cfg(feature = "portable")]
    pub(crate) strata_kv: Option<String>,
    #[cfg(feature = "portable")]
    pub(crate) strata_main_files: Option<StrataMainFiles>,
    #[cfg(feature = "portable")]
    pub(crate) strata_draft: Option<PathBuf>,
    #[cfg(feature = "portable")]
    pub(crate) strata_draft_vocab: Option<PathBuf>,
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
        #[cfg(feature = "portable")]
        let strata_dialect = match values.remove("--strata-dialect").as_deref() {
            None => StrataDialect::Legacy,
            Some(value) if value == "v0.2.42-main" => StrataDialect::V0242Main,
            Some(value) if value == "v0.2.42-muse" => StrataDialect::V0242Muse,
            Some(_) => return Err("invalid --strata-dialect"),
        };
        #[cfg(feature = "portable")]
        let strata_kv = match values.remove("--strata-kv") {
            Some(_) if values.contains_key("--kv") => {
                return Err("cannot combine native --kv with --strata-kv");
            }
            Some(raw) => Some(raw.into_string().map_err(|_| "invalid --strata-kv")?),
            None => None,
        };
        #[cfg(feature = "portable")]
        let strata_draft = values.remove("--strata-draft").map(PathBuf::from);
        #[cfg(feature = "portable")]
        let strata_draft_vocab = values.remove("--strata-draft-vocab").map(PathBuf::from);
        #[cfg(feature = "portable")]
        let strata_main_files = match (
            values.remove("--strata-pack"),
            values.remove("--strata-ple-gguf"),
        ) {
            (None, None) => None,
            (Some(pack), ple) => Some(StrataMainFiles {
                pack: PathBuf::from(pack),
                ple: ple.map(PathBuf::from),
                expert_profile: values.remove("--strata-expert-profile").map(PathBuf::from),
                mmap_experts: match values.remove("--strata-experts").as_deref() {
                    None => false,
                    Some(value) if value == "mmap" => true,
                    Some(_) => {
                        return Err("expected --strata-experts mmap for file-backed Strata Main");
                    }
                },
            }),
            (None, Some(_)) => return Err("--strata-ple-gguf requires --strata-pack"),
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
        let launch = Self {
            port,
            bearer,
            model,
            #[cfg(feature = "portable")]
            strata_bin,
            #[cfg(feature = "portable")]
            strata_dialect,
            #[cfg(feature = "portable")]
            strata_kv,
            #[cfg(feature = "portable")]
            strata_main_files,
            #[cfg(feature = "portable")]
            strata_draft,
            #[cfg(feature = "portable")]
            strata_draft_vocab,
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
        };
        #[cfg(feature = "portable")]
        if launch.strata_bin.is_some() {
            launch.validate_strata()?;
        } else if launch.strata_dialect != StrataDialect::Legacy
            || launch.strata_kv.is_some()
            || launch.strata_main_files.is_some()
            || launch.strata_draft.is_some()
            || launch.strata_draft_vocab.is_some()
        {
            return Err("Strata dialect and prepared pack options require --strata-bin");
        } else if launch.mmproj.is_some() || launch.model.extension() == Some(OsStr::new("gguf")) {
            return Err("portable GGUF and projectors require --strata-bin");
        }
        Ok(launch)
    }

    /// A portable child selects its own default if no format was requested.
    /// The native FP16 placeholder is not an observation of the child's KV.
    pub(crate) fn requested_kv(&self) -> Option<&str> {
        #[cfg(feature = "portable")]
        if self.strata_bin.is_some() {
            return self.strata_kv.as_deref();
        }
        Some(self.kv.cli_name())
    }

    #[cfg(feature = "portable")]
    pub(crate) fn draft_window(&self) -> Option<u32> {
        self.strata_draft.as_ref()?;
        match self.strata_dialect {
            StrataDialect::V0242Main => Some(self.spec.unwrap_or(6)),
            StrataDialect::V0242Muse => Some(self.spec.unwrap_or(15)),
            StrataDialect::Legacy => None,
        }
    }

    #[cfg(feature = "portable")]
    pub(crate) fn validate_strata(&self) -> Result<(), &'static str> {
        if self.model.extension() != Some(OsStr::new("gguf")) {
            return Err("portable strata backend requires a .gguf model");
        }
        if self.kv != KvPrecisionV2::Fp16 {
            return Err("use --strata-kv for portable KV precision");
        }
        if let Some(format) = self.strata_kv.as_deref()
            && !strata_kv_formats(self.strata_dialect).contains(&format)
        {
            return Err(match self.strata_dialect {
                StrataDialect::V0242Main => {
                    "Main --strata-kv requires fp16, bf16, int8, fp8, q4_0 or k8v4"
                }
                StrataDialect::V0242Muse => {
                    "Muse --strata-kv requires auto, fp16, q8_0, q5_0, q4_0, q4_1 or nvfp4"
                }
                StrataDialect::Legacy => "--strata-kv requires a stock Strata dialect",
            });
        }
        match self.draft_mode {
            DraftModeV2::Off
                if self.strata_draft.is_none()
                    && self.strata_draft_vocab.is_none()
                    && self.spec.is_none_or(|n| n == 0) => {}
            DraftModeV2::Dflash2 => {
                use std::io::Read;
                let path = self
                    .strata_draft
                    .as_ref()
                    .ok_or("DFlash-2 requires --strata-draft")?;
                let mut magic = [0; 4];
                if !path.is_absolute()
                    || !path.is_file()
                    || path == &self.model
                    || std::fs::File::open(path)
                        .and_then(|mut f| f.read_exact(&mut magic))
                        .is_err()
                {
                    return Err("expected an absolute readable companion drafter file");
                }
                match self.strata_dialect {
                    StrataDialect::V0242Main => {
                        if &magic != b"DF2P" || !matches!(self.spec, None | Some(2..=16)) {
                            return Err("Qwen4 requires a DF2P pack and a window of 2 through 16");
                        }
                        let vocab = self
                            .strata_draft_vocab
                            .as_ref()
                            .ok_or("Qwen4 requires --strata-draft-vocab")?;
                        if !vocab.is_absolute()
                            || !vocab.is_file()
                            || vocab == path
                            || vocab == &self.model
                            || std::fs::File::open(vocab)
                                .and_then(|mut f| f.read_exact(&mut magic))
                                .is_err()
                        {
                            return Err(
                                "expected an absolute readable Qwen4 draft vocabulary file",
                            );
                        }
                    }
                    StrataDialect::V0242Muse => {
                        if &magic != b"GGUF"
                            || self.strata_draft_vocab.is_some()
                            || !matches!(self.spec, None | Some(4 | 7 | 8 | 15))
                        {
                            return Err(
                                "Muse requires a GGUF drafter, no vocabulary file and depth 4, 7, 8 or 15",
                            );
                        }
                    }
                    StrataDialect::Legacy => return Err("legacy Strata does not support DFlash-2"),
                }
            }
            _ => {
                return Err(
                    "portable drafting requires --draft-mode dflash2 and a matching companion",
                );
            }
        }
        if self.prefill != self.batch {
            return Err("portable strata cannot apply a distinct microbatch size");
        }
        if self.gpu_mode != GpuModeV2::Single
            || self.ram_reserve_mib.is_some()
            || self.expert_cache.is_some()
        {
            return Err("portable strata does not expose the requested placement settings");
        }
        match (self.strata_dialect, &self.strata_main_files) {
            (StrataDialect::V0242Main, _) if self.mmproj.is_some() => {
                return Err("Strata v0.2.42 main does not accept an external projector");
            }
            (StrataDialect::V0242Main, Some(files)) => {
                validate_main_inputs(&self.model, &files.pack, files.ple.as_deref())?;
                if let Some(path) = &files.expert_profile
                    && (!path.is_absolute()
                        || !path.is_file()
                        || std::fs::File::open(path).is_err())
                {
                    return Err("a readable absolute --strata-expert-profile path is required");
                }
            }
            (StrataDialect::V0242Main, None) => {
                return Err("Strata v0.2.42 main requires --strata-pack");
            }
            (_, Some(_)) => {
                return Err("prepared Strata pack options require --strata-dialect v0.2.42-main");
            }
            (StrataDialect::V0242Muse, None) if self.vram_reserve_mib.is_some() => {
                return Err("Strata v0.2.42 Muse does not expose a startup VRAM reserve");
            }
            _ => {}
        }
        // Batch and PLE are required legacy CLI inputs. Their native settings do not configure Strata.
        Ok(())
    }
}

#[cfg(feature = "portable")]
fn validate_main_inputs(model: &Path, pack: &Path, ple: Option<&Path>) -> Result<(), &'static str> {
    if model.to_str().is_none()
        || pack.to_str().is_none()
        || ple.is_some_and(|path| path.to_str().is_none())
    {
        return Err("Strata main requires UTF-8 model, pack and PLE paths");
    }
    if !pack.is_absolute() || !pack.is_dir() {
        return Err("an absolute --strata-pack directory is required");
    }
    for (filename, error) in [
        (
            "index.txt",
            "the Strata pack requires a readable non-empty index.txt",
        ),
        (
            "dense.bin",
            "the Strata pack requires a readable non-empty dense.bin",
        ),
        (
            "native_experts.txt",
            "the Strata pack requires a readable non-empty native_experts.txt",
        ),
    ] {
        if !readable_nonempty_file(&pack.join(filename)) {
            return Err(error);
        }
    }
    if let Some(ple) = ple {
        if !ple.is_absolute()
            || ple.extension() != Some(OsStr::new("gguf"))
            || !readable_nonempty_file(ple)
        {
            return Err("a readable absolute --strata-ple-gguf file is required");
        }
        if ple == model {
            return Err("--strata-ple-gguf must be separate from the prepared --model file");
        }
    } else {
        const MAPPED_PACK_HEADER: &[u8] = b"strata pack map v1\n";
        let mut header = [0; MAPPED_PACK_HEADER.len()];
        if File::open(pack.join("dense.bin"))
            .and_then(|mut file| file.read_exact(&mut header))
            .is_err()
            || header.as_slice() != MAPPED_PACK_HEADER
        {
            return Err("Main without --strata-ple-gguf requires a mapped dense.bin");
        }
    }
    Ok(())
}

#[cfg(feature = "portable")]
fn readable_nonempty_file(path: &Path) -> bool {
    path.metadata()
        .is_ok_and(|metadata| metadata.is_file() && metadata.len() > 0)
        && File::open(path).is_ok()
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
        let host_pos = non_loopback.iter().position(|v| v == "--host").unwrap();
        non_loopback[host_pos + 1] = OsString::from("0.0.0.0");
        assert!(LaunchConfig::parse(non_loopback).is_err());
        let _ = fs::remove_file(&model);
    }

    #[cfg(feature = "portable")]
    #[test]
    fn portable_dialects_are_explicit_and_validate_dialect_specific_flags() {
        let model = temp_basalt("strata_dialects.gguf");
        let native = temp_basalt("strata_dialects.basalt");
        let executable = temp_basalt("strata_dialects.exe");
        let projector = temp_basalt("strata_dialects_mmproj.gguf");
        let ple = temp_basalt("original-00002-of-00002.gguf");
        let timestamp = std::time::SystemTime::now()
            .duration_since(std::time::SystemTime::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let pack = std::env::temp_dir().join(format!(
            "tachylite-launch-pack-{}-{timestamp}",
            std::process::id()
        ));
        fs::create_dir(&pack).unwrap();

        let portable_args = |dialect: Option<&str>| {
            let mut args = base_args(&model);
            args.extend([
                OsString::from("--strata-bin"),
                executable.as_os_str().to_os_string(),
            ]);
            if let Some(dialect) = dialect {
                args.extend(["--strata-dialect", dialect].map(OsString::from));
            }
            args
        };
        let with_files = |mut args: Vec<OsString>, pack: &Path, ple: &Path| {
            args.extend([
                OsString::from("--strata-pack"),
                pack.as_os_str().to_os_string(),
                OsString::from("--strata-ple-gguf"),
                ple.as_os_str().to_os_string(),
            ]);
            args
        };
        let main_args = || portable_args(Some("v0.2.42-main"));
        let prepared_main = || with_files(main_args(), &pack, &ple);
        let muse_args = || portable_args(Some("v0.2.42-muse"));

        assert!(LaunchConfig::parse(main_args()).is_err());
        let pack_only = |directory: &Path| {
            let mut args = main_args();
            args.extend([
                OsString::from("--strata-pack"),
                directory.as_os_str().to_owned(),
            ]);
            args
        };
        let mut ple_only = main_args();
        ple_only.extend([
            OsString::from("--strata-ple-gguf"),
            ple.as_os_str().to_owned(),
        ]);
        assert!(LaunchConfig::parse(ple_only).is_err());

        for filename in ["index.txt", "dense.bin", "native_experts.txt"] {
            let error = LaunchConfig::parse(prepared_main()).unwrap_err();
            assert!(error.contains(filename), "{error}");
            fs::write(pack.join(filename), b"test only").unwrap();
        }
        let main = LaunchConfig::parse(prepared_main()).expect("prepared Main dialect");
        assert_eq!(main.strata_dialect, StrataDialect::V0242Main);
        assert_eq!(
            main.strata_main_files.as_ref(),
            Some(&StrataMainFiles {
                pack: pack.clone(),
                ple: Some(ple.clone()),
                mmap_experts: false,
                expert_profile: None,
            })
        );

        let mut low_commit = prepared_main();
        low_commit.extend([
            OsString::from("--strata-experts"),
            OsString::from("mmap"),
            OsString::from("--strata-expert-profile"),
            OsString::from("relative.bin"),
        ]);
        assert!(LaunchConfig::parse(low_commit.clone()).is_err());
        let profile = pack.join("ranks.bin");
        *low_commit.last_mut().unwrap() = profile.clone().into_os_string();
        assert!(LaunchConfig::parse(low_commit.clone()).is_err());
        fs::write(&profile, b"test only").unwrap();
        let parsed = LaunchConfig::parse(low_commit.clone()).unwrap();
        let files = parsed.strata_main_files.unwrap();
        assert!(files.mmap_experts);
        assert_eq!(files.expert_profile.as_ref(), Some(&profile));
        let mode = low_commit.len() - 3;
        low_commit[mode] = "unknown".into();
        assert!(LaunchConfig::parse(low_commit).is_err());

        let invalid_direct = LaunchConfig::parse(pack_only(&pack)).unwrap_err();
        assert!(
            invalid_direct.contains("mapped dense.bin"),
            "{invalid_direct}"
        );
        let mapped = pack.join("direct");
        fs::create_dir(&mapped).unwrap();
        fs::write(mapped.join("index.txt"), b"test only").unwrap();
        fs::write(mapped.join("native_experts.txt"), b"test only").unwrap();
        fs::write(mapped.join("dense.bin"), b"strata pack map v1\n").unwrap();
        let direct = LaunchConfig::parse(pack_only(&mapped)).expect("mapped Main dialect");
        assert_eq!(
            direct.strata_main_files,
            Some(StrataMainFiles {
                pack: mapped,
                ple: None,
                mmap_experts: false,
                expert_profile: None,
            })
        );

        for (pack_dir, ple_file) in [
            (Path::new("relative"), ple.as_path()),
            (pack.as_path(), Path::new("relative.gguf")),
            (pack.as_path(), model.as_path()),
            (pack.as_path(), executable.as_path()),
        ] {
            assert!(LaunchConfig::parse(with_files(main_args(), pack_dir, ple_file)).is_err());
        }
        let muse = LaunchConfig::parse(muse_args()).expect("explicit Muse dialect");
        assert_eq!(muse.strata_dialect, StrataDialect::V0242Muse);
        assert!(muse.strata_main_files.is_none());
        assert!(LaunchConfig::parse(with_files(muse_args(), &pack, &ple)).is_err());
        assert!(LaunchConfig::parse(with_files(portable_args(None), &pack, &ple)).is_err());
        assert!(LaunchConfig::parse(portable_args(Some("auto"))).is_err());

        let mut no_child = base_args(&native);
        no_child.extend(["--strata-dialect", "v0.2.42-main"].map(OsString::from));
        assert!(LaunchConfig::parse(no_child).is_err());

        let mut with_main_reserve = prepared_main();
        with_main_reserve.extend(["--vram-reserve-mib", "2048"].map(OsString::from));
        assert!(LaunchConfig::parse(with_main_reserve).is_ok());
        let mut with_muse_reserve = muse_args();
        with_muse_reserve.extend(["--vram-reserve-mib", "2048"].map(OsString::from));
        assert!(LaunchConfig::parse(with_muse_reserve).is_err());

        let projector_arg = [OsString::from("--mmproj"), projector.into_os_string()];
        let mut with_main_projector = prepared_main();
        with_main_projector.extend(projector_arg.clone());
        assert!(LaunchConfig::parse(with_main_projector).is_err());
        let mut with_muse_projector = muse_args();
        with_muse_projector.extend(projector_arg);
        assert!(LaunchConfig::parse(with_muse_projector).is_ok());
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
        assert_eq!(cfg.strata_dialect, StrataDialect::Legacy);
        assert_eq!(cfg.mmproj.as_ref(), Some(&mmproj));

        // Basalt models without strata-bin/mmproj also remain valid under portable.
        let basalt = temp_basalt("portable_basalt.basalt");
        let cfg_basalt = LaunchConfig::parse(base_args(&basalt)).expect("basalt under portable");
        assert_eq!(cfg_basalt.strata_bin, None);
        assert_eq!(cfg_basalt.mmproj, None);

        // Relative paths and unsupported model extensions are still refused.
        let mut bad_strata = base_args(&model);
        bad_strata.extend([
            OsString::from("--strata-bin"),
            OsString::from("relative.exe"),
        ]);
        assert!(LaunchConfig::parse(bad_strata).is_err());

        let mut bad_mmproj = base_args(&model);
        bad_mmproj.extend([OsString::from("--mmproj"), OsString::from("relative.gguf")]);
        assert!(LaunchConfig::parse(bad_mmproj).is_err());

        assert!(LaunchConfig::parse(base_args(&model)).is_err());
        let mut wrong_backend = base_args(&basalt);
        wrong_backend.extend([
            OsString::from("--strata-bin"),
            strata_bin.as_os_str().to_os_string(),
        ]);
        assert!(LaunchConfig::parse(wrong_backend).is_err());

        for unsupported in [
            ["--kv", "fp8"],
            ["--draft-mode", "auto"],
            ["--spec", "4"],
            ["--gpu-mode", "split"],
            ["--ram-reserve-mib", "512"],
            ["--expert-cache", "4096"],
            ["--ubatch-size", "32"],
        ] {
            let mut args = base_args(&model);
            args.extend([
                OsString::from("--strata-bin"),
                strata_bin.as_os_str().to_os_string(),
            ]);
            args.extend(unsupported.map(OsString::from));
            assert!(LaunchConfig::parse(args).is_err(), "{unsupported:?}");
        }

        let bad_ext = temp_basalt("not_a_model.bin");
        assert!(LaunchConfig::parse(base_args(&bad_ext)).is_err());

        let _ = fs::remove_file(&model);
        let _ = fs::remove_file(&strata_bin);
        let _ = fs::remove_file(&mmproj);
        let _ = fs::remove_file(&basalt);
        let _ = fs::remove_file(&bad_ext);
    }
}
