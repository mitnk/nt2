//! Compiles `shaders/*.metal` into one library that is embedded in the binary.

use std::{env, fs, path::PathBuf, process::Command};

fn run(command: &mut Command) {
    let status = command.status().unwrap_or_else(|e| panic!("cannot run {command:?}: {e}"));
    assert!(status.success(), "{command:?} failed");
}

fn main() {
    println!("cargo:rerun-if-changed=shaders");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("cargo sets OUT_DIR"));
    let mut sources: Vec<PathBuf> = fs::read_dir("shaders")
        .expect("shaders directory")
        .map(|entry| entry.expect("readable entry").path())
        .filter(|path| path.extension().is_some_and(|e| e == "metal"))
        .collect();
    sources.sort();
    let objects: Vec<PathBuf> = sources
        .iter()
        .map(|source| {
            let object = out.join(source.file_stem().expect("file name")).with_extension("air");
            run(Command::new("xcrun")
                .args(["metal", "-std=metal4.0", "-O2", "-ffast-math", "-c"])
                .arg(source)
                .arg("-o")
                .arg(&object));
            object
        })
        .collect();
    run(Command::new("xcrun")
        .arg("metallib")
        .args(&objects)
        .arg("-o")
        .arg(out.join("nt2.metallib")));
}
