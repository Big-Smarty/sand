//! Windowed application entry point.

mod interaction;

use std::{error::Error, sync::Arc};

use sand_app::overlay_prepare::{
    OverlayLimits, OverlayPreparer, PreparedFilter, PreparedFrame, PreparedTextureId,
    PreparedWrapMode,
};
use sand_engine::gpu::{
    GpuContext, GpuContextConfig, GpuSimulation, InspectedState, OverlayDraw, OverlayFilter,
    OverlayFrame, OverlayInputVertex, OverlayTexture, OverlayTextureId, Presentation,
    PresentationCamera,
};
use sand_engine::persistence::{load_file, save_file_atomic};
use sand_engine::screenshot::write_png_collision_safe;
use sand_engine::{EditBatch, SimulationConfig};
use sand_shared::{
    EditCell, FAN_TARGET_MAX, FAN_TARGET_MIN, FIELD_MODE_AMBIENT_TEMPERATURE, FIELD_MODE_MATERIAL,
    FIELD_MODE_PRESSURE, FIELD_MODE_VELOCITY, MaterialId, THERMAL_BURNING, THERMAL_INITIALIZED,
    THERMAL_LIFETIME_MASK, cell_is_fan_wall, decode_fan_aux, encode_fan_aux,
    material_metadata_or_inert,
};
use winit::{
    application::ApplicationHandler,
    dpi::LogicalSize,
    event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

use interaction::{
    PointerOwner, SandboxState, Tool, physical_to_logical, pointer_press_owner,
    route_canvas_pointer, route_world_shortcut, wheel_zoom_steps,
};

const EGUI_MAX_TEXTURE_SIDE: usize = 2_048;

struct App {
    gpu: GpuContext,
    simulation: GpuSimulation,
    window: Option<Arc<Window>>,
    presentation: Option<Presentation>,
    egui_context: egui::Context,
    egui_state: Option<egui_winit::State>,
    interaction: SandboxState,
    grid: [u32; 2],
    cursor_physical: [f64; 2],
    stroke_last: Option<[i32; 2]>,
    stroke_paint: Option<(MaterialId, u32)>,
    pan_start: Option<([f64; 2], [f64; 2])>,
    inspected: Option<InspectedState>,
    field_mode: u32,
    persistence_status: Option<String>,
    overlay_preparer: OverlayPreparer,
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
            egui_context: egui::Context::default(),
            egui_state: None,
            interaction: SandboxState::new(config.width, config.height),
            grid: [config.width, config.height],
            cursor_physical: [0.0, 0.0],
            stroke_last: None,
            stroke_paint: None,
            pan_start: None,
            inspected: None,
            field_mode: FIELD_MODE_MATERIAL,
            persistence_status: None,
            overlay_preparer: OverlayPreparer::new(OverlayLimits::default()),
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
        let logical_extent = Self::logical_viewport(&window);
        self.interaction.camera.points_per_cell = (logical_extent[0] / self.grid[0] as f64)
            .min(logical_extent[1] / self.grid[1] as f64)
            .clamp(interaction::Camera::MIN_ZOOM, interaction::Camera::MAX_ZOOM);
        let max_texture = self
            .gpu
            .device()
            .physical_device()
            .properties()
            .max_image_dimension2_d as usize;
        let egui_state = egui_winit::State::new(
            self.egui_context.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            window.theme(),
            Some(max_texture.min(EGUI_MAX_TEXTURE_SIDE)),
        );
        let presentation = Presentation::from_window(
            &self.gpu,
            &self.simulation,
            &window,
            [size.width.max(1), size.height.max(1)],
        )?;
        self.window = Some(window);
        self.presentation = Some(presentation);
        self.egui_state = Some(egui_state);
        Ok(())
    }

    fn logical_cursor(&self, window: &Window) -> Option<[f64; 2]> {
        physical_to_logical(self.cursor_physical, window.scale_factor())
    }

    fn logical_viewport(window: &Window) -> [f64; 2] {
        let size = window.inner_size();
        [
            size.width as f64 / window.scale_factor(),
            size.height as f64 / window.scale_factor(),
        ]
    }

    fn cursor_cell(&self, window: &Window) -> Option<[u32; 2]> {
        self.interaction.camera.cell_at(
            self.logical_cursor(window)?,
            Self::logical_viewport(window),
            self.grid,
        )
    }

    fn begin_canvas_pointer(&mut self, window: &Window, button: MouseButton) {
        self.interaction.pointer_owner = Some(PointerOwner::Canvas);
        let logical = self.logical_cursor(window).unwrap_or([0.0, 0.0]);
        let temporary_erase = button == MouseButton::Right;
        let tool = if button == MouseButton::Middle {
            Tool::Pan
        } else if temporary_erase {
            Tool::Erase
        } else {
            self.interaction.tool
        };
        match tool {
            Tool::Brush | Tool::Erase | Tool::Fan => {
                if let Some(cell) = self.cursor_cell(window) {
                    let paint = match tool {
                        Tool::Erase => (MaterialId::Empty, 0),
                        Tool::Fan => (
                            MaterialId::Wall,
                            encode_fan_aux(
                                self.interaction.fan_target[0],
                                self.interaction.fan_target[1],
                            ),
                        ),
                        Tool::Brush => (self.interaction.selected_material, 0),
                        Tool::Inspect | Tool::Pan => unreachable!("matched paint tool"),
                    };
                    self.interaction.stamp(
                        [cell[0] as i32, cell[1] as i32],
                        self.grid,
                        paint.0,
                        paint.1,
                    );
                    self.stroke_last = Some([cell[0] as i32, cell[1] as i32]);
                    self.stroke_paint = Some(paint);
                }
            }
            Tool::Inspect => {
                if let Some(cell) = self.cursor_cell(window) {
                    let index = cell[1] * self.grid[0] + cell[0];
                    match self.simulation.inspect_state(index) {
                        Ok(Some(value)) => self.inspected = Some(value),
                        Ok(None) => self.inspected = None,
                        Err(error) => tracing::warn!(%error, "inspection failed"),
                    }
                }
            }
            Tool::Pan => {
                self.pan_start = Some((logical, self.interaction.camera.center));
            }
        }
    }

    fn continue_canvas_pointer(&mut self, window: &Window) {
        if self.interaction.pointer_owner != Some(PointerOwner::Canvas) {
            return;
        }
        let Some(logical) = self.logical_cursor(window) else {
            return;
        };
        if let Some((anchor, center)) = self.pan_start {
            self.interaction.camera.pan_from(center, anchor, logical);
            return;
        }
        let Some(last) = self.stroke_last else {
            return;
        };
        let Some(cell) = self.cursor_cell(window) else {
            return;
        };
        let current = [cell[0] as i32, cell[1] as i32];
        let paint = self
            .stroke_paint
            .unwrap_or((self.interaction.selected_material, 0));
        self.interaction
            .stroke(last, current, self.grid, paint.0, paint.1);
        self.stroke_last = Some(current);
    }

    fn end_pointer(&mut self) {
        self.interaction.pointer_owner = None;
        self.stroke_last = None;
        self.stroke_paint = None;
        self.pan_start = None;
    }

    fn handle_shortcut(&mut self, code: KeyCode) {
        match code {
            KeyCode::Space => self.interaction.toggle_pause(),
            KeyCode::Period => self.interaction.queue_step(),
            KeyCode::KeyB => self.interaction.tool = Tool::Brush,
            KeyCode::KeyE => self.interaction.tool = Tool::Erase,
            KeyCode::KeyF => self.interaction.tool = Tool::Fan,
            KeyCode::KeyI => self.interaction.tool = Tool::Inspect,
            KeyCode::KeyH => self.interaction.tool = Tool::Pan,
            KeyCode::BracketLeft => {
                self.interaction.brush_radius = self.interaction.brush_radius.saturating_sub(1)
            }
            KeyCode::BracketRight => {
                self.interaction.brush_radius =
                    self.interaction.brush_radius.saturating_add(1).min(64)
            }
            KeyCode::Digit1 => self.interaction.selected_material = MaterialId::Empty,
            KeyCode::Digit2 => self.interaction.selected_material = MaterialId::Wall,
            KeyCode::Digit3 => self.interaction.selected_material = MaterialId::Sand,
            KeyCode::Digit4 => self.interaction.selected_material = MaterialId::Stone,
            KeyCode::Digit5 => self.interaction.selected_material = MaterialId::Metal,
            KeyCode::Digit6 => self.interaction.selected_material = MaterialId::Water,
            KeyCode::Digit7 => self.interaction.selected_material = MaterialId::Oil,
            KeyCode::Digit8 => self.interaction.selected_material = MaterialId::Smoke,
            KeyCode::Digit9 => self.interaction.selected_material = MaterialId::Steam,
            KeyCode::Digit0 => self.interaction.selected_material = MaterialId::Fire,
            _ => {}
        }
    }

    fn run_ui(&mut self, event_loop: &ActiveEventLoop, window: &Window) {
        let Some(state) = self.egui_state.as_mut() else {
            return;
        };
        let raw_input = state.take_egui_input(window);
        let inspected = self.inspected;
        let mut save_requested = false;
        let mut load_requested = false;
        let mut screenshot_requested = false;
        let context = self.egui_context.clone();
        let output = context.run_ui(raw_input, |root_ui| {
            egui::Panel::left("sandbox_tools")
                .resizable(false)
                .show(root_ui, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        ui.heading("Sand");
                        ui.horizontal(|ui| {
                            if ui
                                .button(if self.interaction.paused {
                                    "Run"
                                } else {
                                    "Pause"
                                })
                                .clicked()
                            {
                                self.interaction.toggle_pause();
                            }
                            if ui.button("Step").clicked() {
                                self.interaction.queue_step();
                            }
                        });
                        ui.horizontal(|ui| {
                            save_requested = ui.button("Save").clicked();
                            load_requested = ui.button("Load").clicked();
                        });
                        screenshot_requested = ui.button("Screenshot").clicked();
                        ui.separator();
                        for tool in [
                            Tool::Brush,
                            Tool::Erase,
                            Tool::Fan,
                            Tool::Inspect,
                            Tool::Pan,
                        ] {
                            ui.selectable_value(
                                &mut self.interaction.tool,
                                tool,
                                format!("{tool:?}"),
                            );
                        }
                        ui.add(
                            egui::Slider::new(&mut self.interaction.brush_radius, 0..=64)
                                .text("radius"),
                        );
                        if self.interaction.tool == Tool::Fan {
                            ui.label("Fan target velocity (positive Y is down)");
                            ui.add(
                                egui::Slider::new(
                                    &mut self.interaction.fan_target[0],
                                    FAN_TARGET_MIN..=FAN_TARGET_MAX,
                                )
                                .step_by(1.0 / 32.0)
                                .text("velocity X"),
                            );
                            ui.add(
                                egui::Slider::new(
                                    &mut self.interaction.fan_target[1],
                                    FAN_TARGET_MIN..=FAN_TARGET_MAX,
                                )
                                .step_by(1.0 / 32.0)
                                .text("velocity Y"),
                            );
                        }
                        ui.separator();
                        ui.label("Display");
                        for (mode, label) in [
                            (FIELD_MODE_MATERIAL, "Materials"),
                            (FIELD_MODE_PRESSURE, "Pressure"),
                            (FIELD_MODE_VELOCITY, "Velocity"),
                            (FIELD_MODE_AMBIENT_TEMPERATURE, "Ambient heat"),
                        ] {
                            ui.selectable_value(&mut self.field_mode, mode, label);
                        }
                        ui.separator();
                        for material in [
                            MaterialId::Empty,
                            MaterialId::Wall,
                            MaterialId::Sand,
                            MaterialId::Stone,
                            MaterialId::Metal,
                            MaterialId::Water,
                            MaterialId::Oil,
                            MaterialId::Smoke,
                            MaterialId::Steam,
                            MaterialId::Fire,
                            MaterialId::Wood,
                            MaterialId::Ice,
                            MaterialId::Lava,
                        ] {
                            let rgba = material_metadata_or_inert(material as u32)
                                .color_rgba8
                                .to_le_bytes();
                            let label = format!("{material:?}");
                            let button = egui::Button::new(label).fill(
                                egui::Color32::from_rgba_unmultiplied(
                                    rgba[0], rgba[1], rgba[2], rgba[3],
                                ),
                            );
                            if ui.add(button).clicked() {
                                self.interaction.selected_material = material;
                                self.interaction.tool = Tool::Brush;
                            }
                        }
                        ui.separator();
                        ui.label(format!("tick {}", self.simulation.tick_count()));
                        if let Some(value) = inspected {
                            ui.label(format!(
                                "cell {},{} · air {},{}",
                                value.cell_coordinates[0],
                                value.cell_coordinates[1],
                                value.air_coordinates[0],
                                value.air_coordinates[1],
                            ));
                            ui.label(format!("material {}", value.cell.material_id));
                            ui.label(format!("flags {:#010x}", value.cell.flags_lifetime));
                            ui.label(format!(
                                "lifetime {} · burning {} · thermal init {}",
                                value.cell.flags_lifetime & THERMAL_LIFETIME_MASK,
                                value.cell.flags_lifetime & THERMAL_BURNING != 0,
                                value.cell.flags_lifetime & THERMAL_INITIALIZED != 0,
                            ));
                            ui.label(format!(
                                "temperature {} ({:#010x})",
                                value.cell.temperature,
                                value.cell.temperature.to_bits()
                            ));
                            ui.label(format!("aux {:#010x}", value.cell.aux));
                            ui.label(format!("pressure {:.5}", value.air.pressure));
                            ui.label(format!(
                                "velocity {:.5}, {:.5}",
                                value.air.velocity_x, value.air.velocity_y
                            ));
                            ui.label(format!(
                                "ambient temperature {:.5}",
                                value.air.ambient_temperature
                            ));
                            if cell_is_fan_wall(value.cell)
                                && let Some(target) = decode_fan_aux(value.cell.aux)
                            {
                                ui.label(format!(
                                    "fan target {:.5}, {:.5}",
                                    target.velocity_x, target.velocity_y
                                ));
                            }
                        }
                        if let Some(status) = &self.persistence_status {
                            ui.separator();
                            ui.label(status);
                        }
                    });
                });
        });
        let state = self
            .egui_state
            .as_mut()
            .expect("egui state remains initialized while drawing UI");
        state.handle_platform_output_with_event_loop(window, event_loop, output.platform_output);
        let primitives = self
            .egui_context
            .tessellate(output.shapes, output.pixels_per_point);
        let framebuffer_extent = window.inner_size().into();
        match self.overlay_preparer.prepare(
            &output.textures_delta,
            &primitives,
            output.pixels_per_point,
            framebuffer_extent,
        ) {
            Ok(frame) => match overlay_frame(frame) {
                Ok(frame) => {
                    tracing::debug!(
                        textures = frame.textures.len(),
                        vertices = frame.vertices.len(),
                        draws = frame.draws.len(),
                        ?frame.framebuffer_extent,
                        frame.pixels_per_point,
                        "prepared egui overlay"
                    );
                    if let Some(presentation) = self.presentation.as_mut()
                        && let Err(error) = presentation.set_overlay_frame(frame)
                    {
                        tracing::warn!(%error, "overlay renderer rejected frame");
                        presentation.clear_overlay();
                        self.persistence_status = Some(format!("Overlay failed: {error}"));
                    }
                }
                Err(error) => {
                    tracing::warn!(%error, "overlay conversion rejected frame");
                    if let Some(presentation) = self.presentation.as_mut() {
                        presentation.clear_overlay();
                    }
                    self.persistence_status = Some(format!("Overlay failed: {error}"));
                }
            },
            Err(error) => {
                tracing::warn!(%error, "egui overlay preparation failed");
                if let Some(presentation) = self.presentation.as_mut() {
                    presentation.clear_overlay();
                }
                self.persistence_status = Some(format!("Overlay failed: {error}"));
            }
        }
        if save_requested {
            self.save_default();
        }
        if load_requested {
            self.load_default();
        }
        if screenshot_requested {
            self.screenshot_default();
        }
        window.request_redraw();
    }

    fn save_default(&mut self) {
        let result = self
            .simulation
            .snapshot()
            .map_err(|error| error.to_string())
            .and_then(|snapshot| {
                save_file_atomic("sand.sandsave", &snapshot).map_err(|error| error.to_string())
            });
        self.persistence_status = Some(match result {
            Ok(()) => "Saved sand.sandsave".to_owned(),
            Err(error) => format!("Save failed: {error}"),
        });
    }

    fn load_default(&mut self) {
        let result = load_file("sand.sandsave")
            .map_err(|error| error.to_string())
            .and_then(|snapshot| {
                self.simulation
                    .restore_snapshot(&snapshot)
                    .map_err(|error| error.to_string())
            });
        self.persistence_status = Some(match result {
            Ok(()) => "Loaded sand.sandsave".to_owned(),
            Err(error) => format!("Load failed: {error}"),
        });
    }

    fn screenshot_default(&mut self) {
        let result = self
            .simulation
            .snapshot()
            .map_err(|error| error.to_string())
            .and_then(|snapshot| {
                write_png_collision_safe(".", "sand-screenshot", &snapshot)
                    .map_err(|error| error.to_string())
            });
        self.persistence_status = Some(match result {
            Ok(path) => format!("Wrote {}", path.display()),
            Err(error) => format!("Screenshot failed: {error}"),
        });
    }

    fn advance_simulation(&mut self) -> Result<(), sand_engine::gpu::SimulationError> {
        let actions = self.interaction.take_frame_actions();
        if actions.edit_only {
            return self.simulation.apply_edits(&actions.edits);
        }
        if actions.ticks == 0 {
            return Ok(());
        }
        self.simulation.step(&actions.edits)?;
        for _ in 1..actions.ticks {
            self.simulation.step(&EditBatch::default())?;
        }
        Ok(())
    }
}

fn overlay_frame(frame: PreparedFrame) -> Result<OverlayFrame, &'static str> {
    let textures = frame
        .textures
        .into_iter()
        .map(|texture| {
            if texture.options.wrap_mode != PreparedWrapMode::ClampToEdge {
                return Err("repeating egui textures are unsupported");
            }
            let filter = if texture.options.magnification == PreparedFilter::Linear
                || texture.options.minification == PreparedFilter::Linear
            {
                OverlayFilter::Linear
            } else {
                OverlayFilter::Nearest
            };
            Ok(OverlayTexture {
                id: overlay_texture_id(texture.id),
                size: texture.size,
                rgba8: texture.rgba8,
                filter,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let vertices = frame
        .vertices
        .into_iter()
        .map(|vertex| OverlayInputVertex {
            position_points: vertex.position_points,
            uv: vertex.uv,
            color_srgba_premultiplied: vertex.color_srgba_premultiplied,
        })
        .collect();
    let draws = frame
        .draws
        .into_iter()
        .map(|draw| OverlayDraw {
            texture_id: overlay_texture_id(draw.texture_id),
            vertices: draw.vertices,
            scissor_offset: draw.scissor.offset,
            scissor_extent: draw.scissor.extent,
        })
        .collect();
    Ok(OverlayFrame {
        pixels_per_point: frame.pixels_per_point,
        framebuffer_extent: frame.framebuffer_extent,
        textures,
        vertices,
        draws,
    })
}

fn overlay_texture_id(id: PreparedTextureId) -> OverlayTextureId {
    match id {
        PreparedTextureId::Managed(id) => OverlayTextureId::Managed(id),
        PreparedTextureId::User(id) => OverlayTextureId::User(id),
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
        let Some(window) = self.window.clone() else {
            return;
        };
        if window.id() != window_id {
            return;
        }

        let response = self
            .egui_state
            .as_mut()
            .map(|state| state.on_window_event(&window, &event))
            .unwrap_or_default();

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(_) | WindowEvent::ScaleFactorChanged { .. } => {
                if let Some(presentation) = self.presentation.as_mut() {
                    presentation.request_resize();
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor_physical = [position.x, position.y];
                if route_canvas_pointer(self.interaction.pointer_owner, response.consumed) {
                    self.continue_canvas_pointer(&window);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => match state {
                ElementState::Pressed => {
                    let owner = pointer_press_owner(
                        response.consumed,
                        self.egui_context.egui_wants_pointer_input(),
                    );
                    if owner == PointerOwner::Canvas {
                        self.begin_canvas_pointer(&window, button);
                    } else {
                        self.interaction.pointer_owner = Some(owner);
                    }
                }
                ElementState::Released => self.end_pointer(),
            },
            WindowEvent::MouseWheel { delta, .. } if !response.consumed => {
                let (value, pixels) = match delta {
                    MouseScrollDelta::LineDelta(_, y) => (y as f64, false),
                    MouseScrollDelta::PixelDelta(position) => (position.y, true),
                };
                if let (Some(factor), Some(cursor)) = (
                    wheel_zoom_steps(value, pixels),
                    self.logical_cursor(&window),
                ) {
                    self.interaction.camera.zoom_about(
                        cursor,
                        Self::logical_viewport(&window),
                        factor,
                    );
                }
            }
            WindowEvent::KeyboardInput {
                event,
                is_synthetic,
                ..
            } if route_world_shortcut(
                response.consumed,
                self.egui_context.egui_wants_keyboard_input(),
                is_synthetic,
            ) && event.state == ElementState::Pressed
                && !event.repeat =>
            {
                if let PhysicalKey::Code(code) = event.physical_key {
                    self.handle_shortcut(code);
                }
            }
            WindowEvent::Focused(false) => self.end_pointer(),
            WindowEvent::RedrawRequested => {
                let size = window.inner_size();
                self.run_ui(event_loop, &window);
                if let Err(error) = self.advance_simulation() {
                    tracing::error!(%error, "simulation failed");
                    event_loop.exit();
                    return;
                }
                let Some(presentation) = self.presentation.as_mut() else {
                    return;
                };
                if let Err(error) = presentation.set_camera(PresentationCamera {
                    center: self.interaction.camera.center.map(|value| value as f32),
                    physical_pixels_per_cell: (self.interaction.camera.points_per_cell
                        * window.scale_factor())
                        as f32,
                }) {
                    tracing::error!(%error, "invalid presentation camera");
                    event_loop.exit();
                    return;
                }
                presentation.set_field_mode(self.field_mode);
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
        // egui-winit's Wayland clipboard worker borrows winit's foreign
        // `wl_display`. `run_app` consumes the event loop, so the worker must
        // stop during `LoopExiting`, while that display is still alive, rather
        // than later when `App` is dropped after `run_app` returns.
        drop(self.egui_state.take());

        if let Some(presentation) = self.presentation.take()
            && let Err(error) = presentation.wait_idle()
        {
            tracing::warn!(%error, "failed to wait for GPU during shutdown");
        }
        self.window.take();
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
    for y in 115..145 {
        for x in 225..255 {
            push(x, y, MaterialId::Wood);
        }
    }
    for y in 145..165 {
        for x in 95..115 {
            push(x, y, MaterialId::Lava);
        }
        for x in 115..130 {
            push(x, y, MaterialId::Ice);
        }
    }
    for y in 105..112 {
        for x in 235..245 {
            push(x, y, MaterialId::Fire);
        }
    }
    for y in 75..95 {
        for x in 180..200 {
            push(x, y, MaterialId::Steam);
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
