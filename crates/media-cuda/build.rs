// Compile src/kernels.cu to a cubin with nvcc and expose it to the crate via
// an env var + rerun trigger. nvcc is located from the CUDA_PATH env var, then
// common install roots; the compute capability targets the deployment GPU
// (RTX 3080 Ti = Ampere sm_86) with a PTX fallback for newer cards.

use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let src = manifest.join("src").join("kernels.cu");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let nvcc = find_nvcc().expect("nvcc not found; set CUDA_PATH or install CUDA toolkit");
    // Compile to native SASS cubin for sm_86 (RTX 3080 Ti). Native cubin avoids
    // driver PTX-JIT ISA-version mismatches (rc=218 INVALID_PTX on newer PTX).
    let cubin = out_dir.join("kernels.cubin");
    let status = Command::new(&nvcc)
        .args(["-arch", "sm_86", "-O3", "-cubin"])
        .arg("-o")
        .arg(&cubin)
        .arg(&src)
        .status()
        .expect("spawn nvcc");
    assert!(status.success(), "nvcc failed");

    println!("cargo:rerun-if-changed=src/kernels.cu");
    println!("cargo:rustc-env=RUSTMEDIA_PTX={}", cubin.display());
}

fn find_nvcc() -> Option<PathBuf> {
    let exe = if cfg!(windows) { "nvcc.exe" } else { "nvcc" };
    if let Ok(root) = env::var("CUDA_PATH") {
        let p = PathBuf::from(root).join("bin").join(exe);
        if p.exists() {
            return Some(p);
        }
    }
    for root in [
        "/usr/local/cuda",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8",
        r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0",
        r"C:\cuda\12.8",
        r"D:\cuda\12.8",
        r"D:\cuda128",
    ] {
        let p = PathBuf::from(root).join("bin").join(exe);
        if p.exists() {
            return Some(p);
        }
    }
    // Fall back to PATH.
    if Command::new("nvcc").arg("--version").output().is_ok() {
        return Some(PathBuf::from("nvcc"));
    }
    None
}
