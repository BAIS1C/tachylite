fn main() -> Result<(), Box<dyn std::error::Error>> {
    let uuid = std::env::var("EVERYWEAR_GPU_UUID_PIN")?;
    let device = tachylite_blackwell::verify_device(&uuid)?;
    println!("Tachylite CUDA kernel round trip passed on {uuid}: {device:?}");
    Ok(())
}
