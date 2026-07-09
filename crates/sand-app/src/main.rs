//! Windowed application entry point.

use std::sync::Arc;
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};

struct App {
    window: Option<Arc<Window>>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none() {
            let attributes = Window::default_attributes().with_title("Sand");
            self.window = Some(Arc::new(
                event_loop.create_window(attributes).expect("window"),
            ));
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        if matches!(event, WindowEvent::CloseRequested) {
            event_loop.exit();
        }
    }
}

fn main() {
    tracing_subscriber::fmt::init();
    tracing::info!(
        vulkan = sand_engine::gpu::vulkan_available(),
        "sand GPU foundation initialized"
    );
    let event_loop = EventLoop::new().expect("event loop");
    event_loop
        .run_app(&mut App { window: None })
        .expect("event loop run");
}
