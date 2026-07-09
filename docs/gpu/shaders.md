# Shaders and ABI

Rust-GPU entry points use fixed names, set/binding numbers, push-constant ranges, and workgroup sizes recorded in the generated manifest. SPIR-V is validated and reflected before loading. All boundary structs are `repr(C)` POD data with host and GPU layout tests. Fallback modules must preserve the manifest.
