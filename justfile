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

phase8-dense:
    cargo run --release -p xtask -- phase8-benchmark --schedule dense --output target/benchmarks/phase8-dense.json

phase8-activity:
    cargo run --release -p xtask -- phase8-benchmark --schedule activity --output target/benchmarks/phase8-activity.json

phase8-validation:
    cargo run --release -p xtask -- phase8-benchmark --validation-smoke --output target/benchmarks/phase8-validation.json

phase8-compare:
    cargo run --release -p xtask -- phase8-compare --dense target/benchmarks/phase8-dense.json --activity target/benchmarks/phase8-activity.json --output target/benchmarks/phase8-comparison.json
