//! Windowed application entry point.

use std::{error::Error, sync::Arc};

use sand_engine::gpu::{GpuContext, GpuContextConfig, Presentation};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};

struct App {
    gpu: GpuContext,
    window: Option<Arc<Window>>,
    presentation: Option<Presentation>,
}

impl App {
    fn new(event_loop: &EventLoop<()>) -> Result<Self, Box<dyn Error>> {
        let gpu = GpuContext::for_display(GpuContextConfig::default(), event_loop)?;
        Ok(Self {
            gpu,
            window: None,
            presentation: None,
        })
    }

    fn initialize_window(&mut self, event_loop: &ActiveEventLoop) -> Result<(), Box<dyn Error>> {
        let window = Arc::new(
            event_loop.create_window(
                Window::default_attributes()
                    .with_title("Sand")
                    .with_inner_size(LogicalSize::new(1280, 720)),
            )?,
        );
        let size = window.inner_size();
        let presentation =
            Presentation::from_window(&self.gpu, &window, [size.width.max(1), size.height.max(1)])?;
        self.window = Some(window);
        self.presentation = Some(presentation);
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.window.is_none()
            && let Err(error) = self.initialize_window(event_loop)
        {
            tracing::error!(%error, "failed to initialize presentation");
            event_loop.exit();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        let Some(window) = self.window.as_ref() else {
            return;
        };
        if window.id() != window_id {
            return;
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                if let Some(presentation) = self.presentation.as_mut() {
                    presentation.request_resize();
                }
            }
            WindowEvent::RedrawRequested => {
                let size = window.inner_size();
                let Some(presentation) = self.presentation.as_mut() else {
                    return;
                };
                if let Err(error) =
                    presentation.render([size.width, size.height], || window.pre_present_notify())
                {
                    tracing::error!(%error, "presentation failed");
                    event_loop.exit();
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(presentation) = &self.presentation
            && let Err(error) = presentation.wait_idle()
        {
            tracing::warn!(%error, "failed to wait for GPU during shutdown");
        }
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    tracing_subscriber::fmt::init();
    let event_loop = EventLoop::new()?;
    let mut app = App::new(&event_loop)?;
    event_loop.run_app(&mut app)?;
    Ok(())
}
