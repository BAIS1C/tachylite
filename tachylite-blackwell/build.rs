use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-env-changed=TACHYLITE_CUDA_TOOLKIT");
    println!("cargo:rerun-if-env-changed=TACHYLITE_QWEN4_LIBRARY_DIR");
    println!("cargo:rerun-if-env-changed=TACHYLITE_NATIVE_LIBRARY_DIR");
    println!("cargo:rerun-if-changed=src/probe.cu");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    assert_eq!(
        std::env::var("TARGET").as_deref(),
        Ok("x86_64-pc-windows-msvc"),
        "the opt-in Blackwell CUDA build currently targets Windows x64 MSVC"
    );
    let toolkit = PathBuf::from(
        std::env::var_os("TACHYLITE_CUDA_TOOLKIT").expect("set TACHYLITE_CUDA_TOOLKIT to CUDA 13"),
    );
    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("Cargo build output path"));
    let built = Command::new(toolkit.join("bin/nvcc.exe"))
        .args([
            "--lib",
            "--std=c++17",
            "-arch=sm_120a",
            "--cudart=hybrid",
            "src/probe.cu",
            "-o",
        ])
        .arg(out.join("tachylite_cuda_probe.lib"))
        .status()
        .expect("launch CUDA compiler with MSVC available");
    assert!(built.success(), "compile Tachylite's CUDA device probe");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!(
        "cargo:rustc-link-search=native={}",
        toolkit.join("lib/x64").display()
    );
    println!("cargo:rustc-link-lib=static=tachylite_cuda_probe");
    println!("cargo:rustc-link-lib=dylib=cudart");
    if std::env::var_os("CARGO_FEATURE_QWEN4_NATIVE").is_some() {
        let library = PathBuf::from(
            std::env::var_os("TACHYLITE_QWEN4_LIBRARY_DIR")
                .expect("set TACHYLITE_QWEN4_LIBRARY_DIR to the native Qwen4 build output"),
        );
        println!(
            "cargo:rerun-if-changed={}",
            library.join("tachylite_qwen4.lib").display()
        );
        println!("cargo:rustc-link-search=native={}", library.display());
        println!("cargo:rustc-link-lib=dylib=tachylite_qwen4");
    }
    if std::env::var_os("CARGO_FEATURE_NATIVE_V2").is_some() {
        let library = PathBuf::from(
            std::env::var_os("TACHYLITE_NATIVE_LIBRARY_DIR")
                .or_else(|| std::env::var_os("TACHYLITE_QWEN4_LIBRARY_DIR"))
                .expect("set TACHYLITE_NATIVE_LIBRARY_DIR to the native Tachylite build output"),
        );
        println!(
            "cargo:rerun-if-changed={}",
            library.join("tachylite_native.lib").display()
        );
        println!("cargo:rustc-link-search=native={}", library.display());
        println!("cargo:rustc-link-lib=dylib=tachylite_native");
    }
}
