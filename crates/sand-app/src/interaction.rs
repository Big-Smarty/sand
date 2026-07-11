//! Pure sandbox interaction state and coordinate transforms.

use std::collections::BTreeMap;

use sand_engine::EditBatch;
use sand_shared::{EditCell, MaterialId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tool {
    Brush,
    Erase,
    Fan,
    Inspect,
    Pan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PointerOwner {
    Ui,
    Canvas,
}

pub fn pointer_press_owner(consumed: bool, wants_pointer_input: bool) -> PointerOwner {
    if consumed || wants_pointer_input {
        PointerOwner::Ui
    } else {
        PointerOwner::Canvas
    }
}

pub fn route_canvas_pointer(owner: Option<PointerOwner>, consumed: bool) -> bool {
    owner == Some(PointerOwner::Canvas) || (owner.is_none() && !consumed)
}

pub fn route_world_shortcut(
    consumed: bool,
    wants_keyboard_input: bool,
    is_synthetic: bool,
) -> bool {
    !consumed && !wants_keyboard_input && !is_synthetic
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub center: [f64; 2],
    pub points_per_cell: f64,
}

impl Camera {
    pub const MIN_ZOOM: f64 = 0.25;
    pub const MAX_ZOOM: f64 = 128.0;

    pub fn new(width: u32, height: u32) -> Self {
        Self {
            center: [width as f64 * 0.5, height as f64 * 0.5],
            points_per_cell: 1.0,
        }
    }

    pub fn screen_to_world(self, point: [f64; 2], viewport: [f64; 2]) -> [f64; 2] {
        [
            self.center[0] + (point[0] - viewport[0] * 0.5) / self.points_per_cell,
            self.center[1] + (point[1] - viewport[1] * 0.5) / self.points_per_cell,
        ]
    }

    #[cfg(test)]
    pub fn world_to_screen(self, world: [f64; 2], viewport: [f64; 2]) -> [f64; 2] {
        [
            viewport[0] * 0.5 + (world[0] - self.center[0]) * self.points_per_cell,
            viewport[1] * 0.5 + (world[1] - self.center[1]) * self.points_per_cell,
        ]
    }

    pub fn cell_at(self, point: [f64; 2], viewport: [f64; 2], grid: [u32; 2]) -> Option<[u32; 2]> {
        let world = self.screen_to_world(point, viewport);
        if !world[0].is_finite()
            || !world[1].is_finite()
            || world[0] < 0.0
            || world[1] < 0.0
            || world[0] >= grid[0] as f64
            || world[1] >= grid[1] as f64
        {
            return None;
        }
        Some([world[0].floor() as u32, world[1].floor() as u32])
    }

    pub fn zoom_about(&mut self, point: [f64; 2], viewport: [f64; 2], factor: f64) {
        if !factor.is_finite() || factor <= 0.0 {
            return;
        }
        let anchor = self.screen_to_world(point, viewport);
        self.points_per_cell =
            (self.points_per_cell * factor).clamp(Self::MIN_ZOOM, Self::MAX_ZOOM);
        self.center = [
            anchor[0] - (point[0] - viewport[0] * 0.5) / self.points_per_cell,
            anchor[1] - (point[1] - viewport[1] * 0.5) / self.points_per_cell,
        ];
    }

    pub fn pan_from(&mut self, start_center: [f64; 2], anchor: [f64; 2], current: [f64; 2]) {
        self.center = [
            start_center[0] - (current[0] - anchor[0]) / self.points_per_cell,
            start_center[1] - (current[1] - anchor[1]) / self.points_per_cell,
        ];
    }
}

#[derive(Debug)]
pub struct FrameActions {
    pub edits: EditBatch,
    pub ticks: u32,
    pub edit_only: bool,
}

#[derive(Debug)]
pub struct SandboxState {
    pub selected_material: MaterialId,
    pub tool: Tool,
    pub brush_radius: u32,
    /// Quantized target velocity painted by the Fan tool; positive Y is down.
    pub fan_target: [f32; 2],
    pub camera: Camera,
    pub paused: bool,
    pub queued_steps: u32,
    pub pointer_owner: Option<PointerOwner>,
    pending: BTreeMap<u32, (u64, MaterialId, u32)>,
    command_ordinal: u64,
}

impl SandboxState {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            selected_material: MaterialId::Sand,
            tool: Tool::Brush,
            brush_radius: 2,
            fan_target: [1.0, 0.0],
            camera: Camera::new(width, height),
            paused: false,
            queued_steps: 0,
            pointer_owner: None,
            pending: BTreeMap::new(),
            command_ordinal: 0,
        }
    }

    pub fn toggle_pause(&mut self) {
        self.paused = !self.paused;
        if !self.paused {
            self.queued_steps = 0;
        }
    }

    pub fn queue_step(&mut self) {
        if self.paused {
            self.queued_steps = self.queued_steps.saturating_add(1);
        }
    }

    pub fn stamp(&mut self, center: [i32; 2], grid: [u32; 2], material: MaterialId, aux: u32) {
        let radius = self.brush_radius as i32;
        for dy in -radius..=radius {
            for dx in -radius..=radius {
                if dx * dx + dy * dy > radius * radius {
                    continue;
                }
                let x = center[0] + dx;
                let y = center[1] + dy;
                if x < 0 || y < 0 || x >= grid[0] as i32 || y >= grid[1] as i32 {
                    continue;
                }
                self.command_ordinal = self.command_ordinal.saturating_add(1);
                self.pending.insert(
                    y as u32 * grid[0] + x as u32,
                    (self.command_ordinal, material, aux),
                );
            }
        }
    }

    pub fn stroke(
        &mut self,
        from: [i32; 2],
        to: [i32; 2],
        grid: [u32; 2],
        material: MaterialId,
        aux: u32,
    ) {
        for point in supercover_line(from, to) {
            self.stamp(point, grid, material, aux);
        }
    }

    pub fn take_frame_actions(&mut self) -> FrameActions {
        let mut edits = Vec::with_capacity(self.pending.len());
        for (sequence, (index, (_, material, aux))) in self.pending.iter().enumerate() {
            edits.push(EditCell {
                index: *index,
                material_id: *material as u32,
                sequence: sequence as u32,
                parameter: *aux,
            });
        }
        self.pending.clear();
        let ticks = if self.paused {
            let queued = self.queued_steps;
            self.queued_steps = 0;
            queued
        } else {
            1
        };
        FrameActions {
            edit_only: self.paused && ticks == 0 && !edits.is_empty(),
            edits: EditBatch { edits },
            ticks,
        }
    }
}

pub fn physical_to_logical(point: [f64; 2], scale_factor: f64) -> Option<[f64; 2]> {
    if !scale_factor.is_finite() || scale_factor <= 0.0 {
        return None;
    }
    Some([point[0] / scale_factor, point[1] / scale_factor])
}

pub fn wheel_zoom_steps(lines_or_pixels: f64, pixels: bool) -> Option<f64> {
    if !lines_or_pixels.is_finite() {
        return None;
    }
    let steps = if pixels {
        lines_or_pixels / 120.0
    } else {
        lines_or_pixels
    };
    Some(2.0_f64.powf(steps / 4.0))
}

fn supercover_line(from: [i32; 2], to: [i32; 2]) -> Vec<[i32; 2]> {
    let [mut x, mut y] = from;
    let dx = (to[0] - x).abs();
    let dy = (to[1] - y).abs();
    let sx = if to[0] >= x { 1 } else { -1 };
    let sy = if to[1] >= y { 1 } else { -1 };
    let mut error = dx - dy;
    let mut points = Vec::new();
    loop {
        points.push([x, y]);
        if x == to[0] && y == to[1] {
            break;
        }
        let twice = error * 2;
        if twice > -dy {
            error -= dy;
            x += sx;
        }
        if twice < dx {
            error += dx;
            y += sy;
        }
    }
    points
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn camera_round_trips_and_preserves_zoom_anchor() {
        let mut camera = Camera::new(320, 180);
        camera.points_per_cell = 4.0;
        let viewport = [800.0, 600.0];
        let point = [173.5, 412.25];
        let world = camera.screen_to_world(point, viewport);
        assert_eq!(camera.world_to_screen(world, viewport), point);
        camera.zoom_about(point, viewport, 2.0);
        let after = camera.screen_to_world(point, viewport);
        assert!((world[0] - after[0]).abs() < 1e-10);
        assert!((world[1] - after[1]).abs() < 1e-10);
        camera.zoom_about(point, viewport, f64::NAN);
        assert_eq!(camera.screen_to_world(point, viewport), after);
    }

    #[test]
    fn dpi_conversion_selects_the_same_cell() {
        let camera = Camera {
            center: [50.0, 50.0],
            points_per_cell: 2.0,
        };
        let logical = [100.0, 100.0];
        let viewport = [200.0, 200.0];
        let at_one = camera.cell_at(logical, viewport, [100, 100]);
        let at_two = camera.cell_at(
            physical_to_logical([200.0, 200.0], 2.0).unwrap(),
            viewport,
            [100, 100],
        );
        assert_eq!(at_one, at_two);
        assert_eq!(camera.cell_at([-1.0, -1.0], viewport, [100, 100]), None);
    }

    #[test]
    fn brush_is_clipped_unique_sorted_and_last_command_wins() {
        let mut state = SandboxState::new(8, 8);
        state.brush_radius = 1;
        state.stroke([0, 0], [4, 4], [8, 8], MaterialId::Water, 0x1234);
        state.stamp([2, 2], [8, 8], MaterialId::Empty, 0);
        state.paused = true;
        let actions = state.take_frame_actions();
        assert!(actions.edit_only);
        assert_eq!(actions.ticks, 0);
        assert!(
            actions
                .edits
                .edits
                .windows(2)
                .all(|pair| pair[0].index < pair[1].index)
        );
        let center = actions
            .edits
            .edits
            .iter()
            .find(|edit| edit.index == 18)
            .unwrap();
        assert_eq!(center.material_id, MaterialId::Empty as u32);
        assert_eq!(center.parameter, 0);
    }

    #[test]
    fn fan_paint_preserves_the_exact_quantized_aux_payload() {
        let mut state = SandboxState::new(8, 8);
        state.brush_radius = 0;
        let aux = sand_shared::encode_fan_aux(1.0, -0.5);
        state.stroke([2, 3], [4, 3], [8, 8], MaterialId::Wall, aux);
        state.paused = true;
        let actions = state.take_frame_actions();
        assert_eq!(actions.edits.edits.len(), 3);
        assert!(
            actions.edits.edits.iter().all(|edit| {
                edit.material_id == MaterialId::Wall as u32 && edit.parameter == aux
            })
        );
        assert_eq!(
            sand_shared::decode_fan_aux(aux),
            Some(sand_shared::FanTarget {
                velocity_x: 1.0,
                velocity_y: -0.5,
            })
        );
    }

    #[test]
    fn paused_steps_are_exact_and_running_clears_stale_steps() {
        let mut state = SandboxState::new(4, 4);
        state.toggle_pause();
        state.queue_step();
        state.queue_step();
        assert_eq!(state.take_frame_actions().ticks, 2);
        assert_eq!(state.take_frame_actions().ticks, 0);
        state.queue_step();
        state.toggle_pause();
        assert_eq!(state.take_frame_actions().ticks, 1);
    }

    #[test]
    fn wheel_normalization_and_zoom_bounds_are_finite() {
        assert_eq!(wheel_zoom_steps(120.0, true), wheel_zoom_steps(1.0, false));
        assert_eq!(wheel_zoom_steps(f64::INFINITY, false), None);
        let mut camera = Camera::new(1, 1);
        camera.zoom_about([0.0, 0.0], [1.0, 1.0], 1e100);
        assert_eq!(camera.points_per_cell, Camera::MAX_ZOOM);
    }

    #[test]
    fn ui_capture_never_routes_world_input() {
        assert_eq!(pointer_press_owner(true, false), PointerOwner::Ui);
        assert_eq!(pointer_press_owner(false, true), PointerOwner::Ui);
        assert!(!route_canvas_pointer(Some(PointerOwner::Ui), false));
        assert!(!route_world_shortcut(true, false, false));
        assert!(!route_world_shortcut(false, true, false));
        assert!(!route_world_shortcut(false, false, true));
    }

    #[test]
    fn canvas_drag_keeps_ownership_across_consumed_regions() {
        assert_eq!(pointer_press_owner(false, false), PointerOwner::Canvas);
        assert!(route_canvas_pointer(Some(PointerOwner::Canvas), true));
        assert!(route_world_shortcut(false, false, false));
    }
}
