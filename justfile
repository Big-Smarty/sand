check:
    cargo fmt --all -- --check
    cargo clippy --workspace --all-targets -- -D warnings
    cargo test --workspace
    cargo test --doc --workspace

shaders:
    cargo gpu build --manifest-file crates/sand-shaders/Cargo.toml

docs:
    cargo doc --workspace --no-deps

run:
    cargo run -p sand-app
