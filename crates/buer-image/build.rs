//! Compiles the Objective-C++ Metal runtime and every kernel in src/kernels into one metallib.
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/metal/rt.mm");
    println!("cargo:rerun-if-changed=src/kernels");
    cc::Build::new().file("src/metal/rt.mm").flag("-fobjc-arc").flag("-std=c++17").flag("-O2").compile("bim_rt");
    println!("cargo:rustc-link-lib=c++");
    println!("cargo:rustc-link-lib=objc");
    for f in ["Metal", "Foundation", "ImageIO", "CoreGraphics"] {
        println!("cargo:rustc-link-lib=framework={f}");
    }

    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let mut airs = vec![];
    let mut srcs: Vec<PathBuf> = std::fs::read_dir("src/kernels").unwrap().filter_map(|e| e.ok().map(|e| e.path())).filter(|p| p.extension().is_some_and(|e| e == "metal") && !p.file_name().unwrap().to_string_lossy().starts_with('.')).collect();
    srcs.sort();
    for src in &srcs {
        println!("cargo:rerun-if-changed={}", src.display());
        let air = out.join(src.file_stem().unwrap()).with_extension("air");
        let st = Command::new("xcrun")
            .args(["-sdk", "macosx", "metal", "-std=metal4.0", "-O3", "-ffast-math", "-Isrc/kernels", "-c"])
            .arg(src)
            .arg("-o")
            .arg(&air)
            .status()
            .expect("xcrun metal (install Xcode)");
        assert!(st.success(), "metal compile failed: {}", src.display());
        airs.push(air);
    }
    let lib = out.join("kernels.metallib");
    let st = Command::new("xcrun").args(["-sdk", "macosx", "metallib"]).args(&airs).arg("-o").arg(&lib).status().expect("xcrun metallib");
    assert!(st.success(), "metallib failed");
}
