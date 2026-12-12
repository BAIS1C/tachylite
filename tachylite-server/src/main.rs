#[cfg(all(windows, feature = "native-qwen4"))]
mod chat_format;
#[cfg(all(windows, feature = "native-qwen4"))]
mod server;

#[cfg(all(windows, feature = "native-qwen4"))]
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

#[cfg(not(all(windows, feature = "native-qwen4")))]
fn main() -> std::process::ExitCode {
    eprintln!("tachylite-server: build for Windows with the native-qwen4 feature");
    std::process::ExitCode::FAILURE
}
