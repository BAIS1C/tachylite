#[cfg(all(windows, feature = "native-qwen4"))]
mod chat_format;
#[cfg_attr(
    not(any(
        feature = "portable",
        all(windows, any(feature = "native-v2", feature = "native-qwen4"))
    )),
    allow(dead_code)
)]
mod launch;
#[cfg_attr(
    not(all(windows, any(feature = "native-v2", feature = "native-qwen4"))),
    allow(dead_code)
)]
mod parsers;
#[cfg_attr(not(all(windows, feature = "native-v2")), allow(dead_code))]
mod muse_glimmer;
#[cfg(feature = "portable")]
mod portable_worker;
#[cfg(any(windows, feature = "portable"))]
#[cfg_attr(
    not(any(
        feature = "portable",
        all(windows, any(feature = "native-v2", feature = "native-qwen4"))
    )),
    allow(dead_code)
)]
mod server;

#[cfg(any(
    feature = "portable",
    all(windows, any(feature = "native-v2", feature = "native-qwen4"))
))]
#[tokio::main]
async fn main() -> std::process::ExitCode {
    if std::env::args_os().nth(1).as_deref() == Some(std::ffi::OsStr::new("--version")) {
        println!("tachylite-server {}", env!("CARGO_PKG_VERSION"));
        return std::process::ExitCode::SUCCESS;
    }
    match server::run().await {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("tachylite-server: {error}");
            std::process::ExitCode::FAILURE
        }
    }
}

#[cfg(not(any(
    feature = "portable",
    all(windows, any(feature = "native-v2", feature = "native-qwen4"))
)))]
fn main() -> std::process::ExitCode {
    eprintln!(
        "tachylite-server: build with portable feature, or for Windows with native-v2 or native-qwen4 feature"
    );
    std::process::ExitCode::FAILURE
}
