//! Windowed application entry point.

use std::{error::Error, sync::Arc};

use sand_engine::gpu::{GpuContext, GpuContextConfig, GpuSimulation, Presentation};
use sand_engine::{EditBatch, SimulationConfig};
use sand_shared::{EditCell, MaterialId};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowId},
};

struct App {
    gpu: GpuContext,
    simulation: GpuSimulation,
    window: Option<Arc<Window>>,
    presentation: Option<Presentation>,
}

impl App {
    fn new(event_loop: &EventLoop<()>) -> Result<Self, Box<dyn Error>> {
        let gpu = GpuContext::for_display(GpuContextConfig::default(), event_loop)?;
        let config = SimulationConfig {
            width: 320,
            height: 180,
            seed: 0x5eed_0004,
        };
        let mut simulation = GpuSimulation::new(&gpu, config)?;
        simulation.step(&demo_scene(config))?;
        Ok(Self {
            gpu,
            simulation,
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
        let presentation = Presentation::from_window(
            &self.gpu,
            &self.simulation,
            &window,
            [size.width.max(1), size.height.max(1)],
        )?;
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
                if let Err(error) = self.simulation.step(&EditBatch::default()) {
                    tracing::error!(%error, "simulation failed");
                    event_loop.exit();
                    return;
                }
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

fn demo_scene(config: SimulationConfig) -> EditBatch {
    let mut edits = Vec::new();
    let mut sequence = 0;
    let mut push = |x: u32, y: u32, material: MaterialId| {
        edits.push(EditCell {
            index: y * config.width + x,
            material_id: material as u32,
            sequence,
            ..Default::default()
        });
        sequence += 1;
    };
    for x in 0..config.width {
        push(x, config.height - 1, MaterialId::Wall);
    }
    for y in 70..config.height - 1 {
        push(0, y, MaterialId::Stone);
        push(config.width - 1, y, MaterialId::Stone);
    }
    for y in 10..55 {
        for x in 45..95 {
            push(x, y, MaterialId::Sand);
        }
    }
    for y in 105..150 {
        for x in 125..205 {
            push(x, y, MaterialId::Water);
        }
    }
    for y in 125..155 {
        for x in 150..215 {
            push(x, y, MaterialId::Oil);
        }
    }
    for y in 135..165 {
        for x in 235..285 {
            push(x, y, MaterialId::Smoke);
        }
    }
    EditBatch { edits }
}

fn main() -> Result<(), Box<dyn Error>> {
    tracing_subscriber::fmt::init();
    let event_loop = EventLoop::new()?;
    let mut app = App::new(&event_loop)?;
    event_loop.run_app(&mut app)?;
    Ok(())
}
