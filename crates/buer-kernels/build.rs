fn main() {
    println!("cargo:rerun-if-changed=csrc");
    cc::Build::new()
        .file("csrc/gemm.c")
        .flag("-O3")
        .flag("-mcpu=native")
        .flag("-ffp-contract=fast")
        .warnings(true)
        .compile("buer_gemm");
    cc::Build::new()
        .file("csrc/gemm_sme.c")
        .flag("-O3")
        .flag("-march=armv8.7-a+sme2")
        .warnings(true)
        .compile("buer_gemm_sme");
    // Streaming-mode entry/exit helpers (__arm_tpidr2_save, __arm_sme_state, ...) live in compiler-rt.
    if let Ok(out) = std::process::Command::new("clang").arg("-print-resource-dir").output() {
        let dir = std::path::PathBuf::from(String::from_utf8_lossy(&out.stdout).trim()).join("lib/darwin");
        if dir.join("libclang_rt.osx.a").exists() {
            println!("cargo:rustc-link-search=native={}", dir.display());
            println!("cargo:rustc-link-lib=static=clang_rt.osx");
        }
    }
    cc::Build::new()
        .cpp(true)
        .file("csrc/ops.cpp")
        .flag("-O3")
        .flag("-mcpu=native")
        .flag("-std=c++17")
        .flag("-fno-exceptions")
        .warnings(true)
        .compile("buer_ops");
}
