check:
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets -- -D warnings
    cargo test --workspace
    cargo test --doc --workspace

shaders:
    cargo gpu build --shader-crate crates/sand-shaders --output-dir assets/shaders/generated --spirv-builder-version 0.10.0-alpha.1 --target spirv-unknown-vulkan1.2 --deny-warnings
    spirv-val --target-env vulkan1.2 assets/shaders/generated/sand_shaders.spv

docs:
    cargo doc --workspace --no-deps

run:
    cargo run -p sand-app
