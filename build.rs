use std::env;
fn main() {
    println!("cargo:rerun-if-changed=src/main.rs");
    println!("cargo:rerun-if-changed=src/kernels.cu");
    println!("cargo:rerun-if-changed=include/kernels.h");

    cxx_build::bridge("src/main.rs")
        .file("src/kernels.cu")
        .cuda(true)
        .ccbin(false)
        .flag("-Wno-deprecated-gpu-targets")
        .compile("stereodepth");

    println!("cargo:rustc-link-lib=cudart");

    if let Ok(cuda_path) = env::var("CUDA_PATH").or_else(|_| env::var("CUDA_HOME")) {
        println!("cargo:rustc-link-search=native={}/lib64", cuda_path);
        println!("cargo:rustc-link-search=native={}/lib/x64", cuda_path);
    } else {
        println!("cargo:rustc-link-search=native=/usr/local/cuda/lib64");
    }
}
