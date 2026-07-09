//! Windowed application entry point.

fn main() {
    tracing_subscriber::fmt::init();
    tracing::info!(
        vulkan = sand_engine::gpu::vulkan_available(),
        "sand GPU foundation initialized"
    );
}
