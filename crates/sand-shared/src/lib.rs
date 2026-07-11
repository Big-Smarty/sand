#![no_std]
#![warn(missing_docs)]

//! Host/shader ABI and pure simulation vocabulary.

use bytemuck::{Pod, Zeroable};

/// Stable material identifiers. `Empty` is reserved for an unoccupied cell.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaterialId {
    /// No material.
    Empty = 0,
    /// Immovable boundary or user wall.
    Wall = 1,
    /// Dense granular material.
    Sand = 2,
    /// Solid rock.
    Stone = 3,
    /// Heat-conducting solid.
    Metal = 4,
    /// Liquid water.
    Water = 5,
    /// Flammable liquid.
    Oil = 6,
    /// Rising gas.
    Smoke = 7,
    /// Hot water vapor.
    Steam = 8,
    /// Short-lived combustion material.
    Fire = 9,
    /// Flammable solid.
    Wood = 10,
    /// Frozen water.
    Ice = 11,
    /// Hot molten rock.
    Lava = 12,
    /// Electrical energy marker.
    Spark = 13,
}

impl MaterialId {
    /// Decodes a stable numeric material identifier.
    pub const fn from_u32(value: u32) -> Option<Self> {
        match value {
            0 => Some(Self::Empty),
            1 => Some(Self::Wall),
            2 => Some(Self::Sand),
            3 => Some(Self::Stone),
            4 => Some(Self::Metal),
            5 => Some(Self::Water),
            6 => Some(Self::Oil),
            7 => Some(Self::Smoke),
            8 => Some(Self::Steam),
            9 => Some(Self::Fire),
            10 => Some(Self::Wood),
            11 => Some(Self::Ice),
            12 => Some(Self::Lava),
            13 => Some(Self::Spark),
            _ => None,
        }
    }
}

/// Number of stable identifiers reserved by [`MaterialId`].
pub const MATERIAL_ID_COUNT: usize = 14;

/// Stable material behavior categories used by the generic matter rule.
#[repr(u32)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MaterialBehavior {
    /// Vacant space.
    Empty = 0,
    /// Immovable condensed matter.
    Solid = 1,
    /// Granular matter that falls and can displace liquids.
    Powder = 2,
    /// Dense fluid that falls and spreads laterally.
    Liquid = 3,
    /// Buoyant fluid that rises and spreads laterally.
    Gas = 4,
}

/// Phase 4 material properties shared by host and shader code.
///
/// Colors use `r | g << 8 | b << 16 | a << 24`. `dispersion` is a
/// lateral-movement probability over 256, so 256 means always.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable)]
pub struct MaterialMetadata {
    /// One of the stable [`MaterialBehavior`] numeric values.
    pub behavior: u32,
    /// Relative density used to order mobile matter vertically.
    pub density: u32,
    /// Lateral movement threshold in the inclusive range 0 through 256.
    pub dispersion: u32,
    /// Packed RGBA8 presentation color.
    pub color_rgba8: u32,
}

/// Returns the Phase 4 properties for a material.
///
/// Materials reserved for later phases deliberately return `None`; the matter
/// rule treats them as inert barriers and presentation can render a diagnostic
/// fallback color.
pub const fn material_metadata(material: MaterialId) -> Option<MaterialMetadata> {
    let metadata = match material {
        MaterialId::Empty => MaterialMetadata::new(MaterialBehavior::Empty, 0, 0, 0xFF14_0F0C),
        MaterialId::Wall => MaterialMetadata::new(MaterialBehavior::Solid, 255, 0, 0xFF5C_524C),
        MaterialId::Sand => MaterialMetadata::new(MaterialBehavior::Powder, 180, 0, 0xFF5A_B1D2),
        MaterialId::Stone => MaterialMetadata::new(MaterialBehavior::Solid, 220, 0, 0xFF70_6A64),
        MaterialId::Metal => MaterialMetadata::new(MaterialBehavior::Solid, 240, 0, 0xFFB4_A591),
        MaterialId::Water => MaterialMetadata::new(MaterialBehavior::Liquid, 100, 256, 0xFFDC_732D),
        MaterialId::Oil => MaterialMetadata::new(MaterialBehavior::Liquid, 80, 96, 0xFF23_7DB9),
        MaterialId::Smoke => MaterialMetadata::new(MaterialBehavior::Gas, 10, 160, 0xBE8C_827D),
        MaterialId::Steam
        | MaterialId::Fire
        | MaterialId::Wood
        | MaterialId::Ice
        | MaterialId::Lava
        | MaterialId::Spark => return None,
    };
    Some(metadata)
}

/// Returns Phase 4 metadata or an inert diagnostic fallback.
///
/// This numeric-ID form avoids lowering `Option<MaterialMetadata>` in the
/// pinned rust-gpu alpha. Future and corrupt IDs are solid barriers colored
/// magenta, and therefore cannot accidentally participate in generic motion.
pub const fn material_metadata_or_inert(material_id: u32) -> MaterialMetadata {
    match material_id {
        0 => MaterialMetadata::new(MaterialBehavior::Empty, 0, 0, 0xFF14_0F0C),
        1 => MaterialMetadata::new(MaterialBehavior::Solid, 255, 0, 0xFF5C_524C),
        2 => MaterialMetadata::new(MaterialBehavior::Powder, 180, 0, 0xFF5A_B1D2),
        3 => MaterialMetadata::new(MaterialBehavior::Solid, 220, 0, 0xFF70_6A64),
        4 => MaterialMetadata::new(MaterialBehavior::Solid, 240, 0, 0xFFB4_A591),
        5 => MaterialMetadata::new(MaterialBehavior::Liquid, 100, 256, 0xFFDC_732D),
        6 => MaterialMetadata::new(MaterialBehavior::Liquid, 80, 96, 0xFF23_7DB9),
        7 => MaterialMetadata::new(MaterialBehavior::Gas, 10, 160, 0xBE8C_827D),
        _ => MaterialMetadata {
            behavior: u32::MAX,
            density: u32::MAX,
            dispersion: 0,
            color_rgba8: 0xFFFF_00FF,
        },
    }
}

impl MaterialMetadata {
    const fn new(
        behavior: MaterialBehavior,
        density: u32,
        dispersion: u32,
        color_rgba8: u32,
    ) -> Self {
        Self {
            behavior: behavior as u32,
            density,
            dispersion,
            color_rgba8,
        }
    }
}

/// One authoritative simulation cell.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct Cell {
    /// Material identifier.
    pub material_id: u32,
    /// Packed flags and lifetime counter.
    pub flags_lifetime: u32,
    /// Visual thermal state.
    pub temperature: f32,
    /// Material-specific auxiliary state.
    pub aux: u32,
}

impl Cell {
    /// Creates a zero-initialized cell containing `material`.
    pub const fn with_material(material: MaterialId) -> Self {
        Self {
            material_id: material as u32,
            flags_lifetime: 0,
            temperature: 0.0,
            aux: 0,
        }
    }

    /// Returns the decoded material, or `None` for corrupt/future identifiers.
    pub const fn material(self) -> Option<MaterialId> {
        MaterialId::from_u32(self.material_id)
    }
}

/// Coarse atmospheric field cell.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct AirCell {
    /// Pressure-like scalar.
    pub pressure: f32,
    /// Horizontal velocity.
    pub velocity_x: f32,
    /// Vertical velocity.
    pub velocity_y: f32,
    /// Ambient temperature.
    pub ambient_temperature: f32,
}

/// Push constants shared by compute phases.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct SimPushConstants {
    /// Grid width.
    pub width: u32,
    /// Grid height.
    pub height: u32,
    /// Simulation tick.
    pub tick: u32,
    /// Margolus partition index.
    pub partition: u32,
    /// Global random seed.
    pub seed: u32,
    /// Number of queued edits.
    pub edit_count: u32,
    /// Reserved ABI field.
    pub reserved0: u32,
    /// Reserved ABI field.
    pub reserved1: u32,
}

/// Push constants used by direct camera-aware cell presentation.
///
/// Camera coordinates are expressed in grid-cell units: `[0, 0]` is the
/// top-left grid corner and the center of cell `(x, y)` is
/// `(x + 0.5, y + 0.5)`. Framebuffer dimensions and zoom are physical pixels,
/// deliberately keeping operating-system and egui logical scaling out of the
/// shader ABI.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct PresentationPushConstants {
    /// Authoritative grid width in cells.
    pub grid_width: u32,
    /// Authoritative grid height in cells.
    pub grid_height: u32,
    /// Current color-target width in physical pixels.
    pub framebuffer_width: u32,
    /// Current color-target height in physical pixels.
    pub framebuffer_height: u32,
    /// Camera center x coordinate in cell units.
    pub center_x: f32,
    /// Camera center y coordinate in cell units.
    pub center_y: f32,
    /// Uniform camera scale in physical pixels per cell.
    pub physical_pixels_per_cell: f32,
    /// Reserved ABI field; must be zero.
    pub reserved: f32,
}

/// One expanded egui overlay vertex consumed from storage binding 0.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct OverlayVertex {
    /// Position in egui logical points.
    pub position_points: [f32; 2],
    /// Normalized coordinates in the packed overlay atlas.
    pub atlas_uv: [f32; 2],
    /// Premultiplied sRGBA8 as `r | g << 8 | b << 16 | a << 24`.
    pub color_rgba8: u32,
}

/// Push constants shared by overlay vertex and fragment entry points.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct OverlayPushConstants {
    /// Physical framebuffer width.
    pub framebuffer_width: u32,
    /// Physical framebuffer height.
    pub framebuffer_height: u32,
    /// Packed atlas width.
    pub atlas_width: u32,
    /// Packed atlas height.
    pub atlas_height: u32,
    /// Physical pixels per egui logical point.
    pub pixels_per_point: f32,
    /// Zero for nearest sampling and one for bilinear sampling.
    pub linear_filter: u32,
    /// Reserved ABI field.
    pub reserved0: u32,
    /// Reserved ABI field.
    pub reserved1: u32,
}

/// Packed RGBA8 color used for pixels whose camera sample lies outside the grid.
pub const PRESENTATION_BACKGROUND_RGBA8: u32 = 0xFF0F_0A08;

/// Sentinel returned by [`presentation_cell_index`] for a sample outside the grid.
pub const PRESENTATION_OUTSIDE_GRID: u32 = u32::MAX;

/// Maps a physical framebuffer position to a row-major cell index.
///
/// `physical_position` is measured from the top-left target corner. Fragment
/// shaders pass the interpolated position of the pixel sample; host tests and
/// picking code should normally pass physical pixel centers `(x + 0.5, y + 0.5)`.
/// Invalid camera values and positions outside the grid return
/// [`PRESENTATION_OUTSIDE_GRID`]. Valid simulation grids contain at most
/// `u32::MAX` cells, so their greatest index is strictly below the sentinel.
pub fn presentation_cell_index(
    constants: &PresentationPushConstants,
    physical_position: [f32; 2],
) -> u32 {
    let scale = constants.physical_pixels_per_cell;
    if constants.grid_width == 0
        || constants.grid_height == 0
        || constants.framebuffer_width == 0
        || constants.framebuffer_height == 0
        || scale <= 0.0
        || scale > f32::MAX
        || scale.is_nan()
    {
        return PRESENTATION_OUTSIDE_GRID;
    }
    let world_x = constants.center_x
        + (physical_position[0] - constants.framebuffer_width as f32 * 0.5) / scale;
    let world_y = constants.center_y
        + (physical_position[1] - constants.framebuffer_height as f32 * 0.5) / scale;
    if world_x.is_nan()
        || world_y.is_nan()
        || world_x < 0.0
        || world_y < 0.0
        || world_x >= constants.grid_width as f32
        || world_y >= constants.grid_height as f32
    {
        return PRESENTATION_OUTSIDE_GRID;
    }
    world_y as u32 * constants.grid_width + world_x as u32
}

/// A host-generated cell edit.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct EditCell {
    /// Linear cell index.
    pub index: u32,
    /// New material identifier.
    pub material_id: u32,
    /// User parameter.
    pub parameter: u32,
    /// Monotonic command sequence.
    pub sequence: u32,
}

/// Compact material counts produced by the GPU statistics pass.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable)]
pub struct DebugCounters {
    /// Count for each stable [`MaterialId`], indexed by its numeric value.
    pub material_counts: [u32; MATERIAL_ID_COUNT],
    /// Count of cells whose material identifier is not stable.
    pub invalid_count: u32,
}

impl DebugCounters {
    /// Returns the count for `material`.
    pub const fn material_count(&self, material: MaterialId) -> u32 {
        self.material_counts[material as usize]
    }

    /// Returns the total number of classified and invalid cells.
    pub fn total_cells(&self) -> u32 {
        self.material_counts
            .iter()
            .copied()
            .fold(self.invalid_count, u32::saturating_add)
    }

    /// Returns all non-empty cells, including invalid identifiers.
    ///
    /// This is the value exposed by the existing telemetry `active_cells`
    /// field; activity scheduling is not introduced until Phase 8.
    pub fn occupied_cells(&self) -> u32 {
        self.total_cells()
            .saturating_sub(self.material_count(MaterialId::Empty))
    }
}

/// Deterministic integer hash used as a lightweight counter-based random stream.
pub const fn counter_hash(mut value: u32) -> u32 {
    value ^= value >> 16;
    value = value.wrapping_mul(0x7feb_352d);
    value ^= value >> 15;
    value = value.wrapping_mul(0x846c_a68b);
    value ^ (value >> 16)
}

/// Produces a scheduling-independent Philox-style random word from counters.
///
/// The stream uses repeated keyed multiplication/xor rounds and a Weyl key
/// schedule in the style of Philox. It deliberately stays in 32 bits instead
/// of reproducing Random123's wide multiply, which would require optional
/// shader-int64 support on the Phase 3 target.
pub const fn counter_random(index: u32, tick: u32, partition: u32, seed: u32) -> u32 {
    let mut word = index ^ tick.wrapping_mul(0x9e37_79b9) ^ partition.wrapping_mul(0x85eb_ca6b);
    let mut key = seed ^ tick.rotate_left(13) ^ partition.rotate_right(7);
    word = philox_style_round(word, key);
    key = key.wrapping_add(0x9e37_79b9);
    word = philox_style_round(word, key);
    key = key.wrapping_add(0x9e37_79b9);
    word = philox_style_round(word, key);
    key = key.wrapping_add(0x9e37_79b9);
    word = philox_style_round(word, key);
    key = key.wrapping_add(0x9e37_79b9);
    word = philox_style_round(word, key);
    key = key.wrapping_add(0x9e37_79b9);
    philox_style_round(word, key)
}

const fn philox_style_round(word: u32, key: u32) -> u32 {
    let product = word.wrapping_mul(0xd256_d193);
    product ^ product.rotate_right(15) ^ key
}

/// Applies the generic Phase 4 rule to one row-major 2×2 block.
///
/// Indices are top-left, top-right, bottom-left, and bottom-right. Every
/// operation swaps complete cells, and a moved-position mask limits each cell
/// to one swap in this invocation.
pub fn update_matter_block(mut cells: [Cell; 4], random: u32) -> [Cell; 4] {
    let mut moved = 0_u32;
    let first_column = (random & 1) as usize;
    try_vertical(&mut cells, &mut moved, first_column);
    try_vertical(&mut cells, &mut moved, 1 - first_column);

    let first_diagonal = ((random >> 1) & 1) as usize;
    try_fall_diagonal(&mut cells, &mut moved, first_diagonal);
    try_fall_diagonal(&mut cells, &mut moved, 1 - first_diagonal);
    try_rise_diagonal(&mut cells, &mut moved, first_diagonal);
    try_rise_diagonal(&mut cells, &mut moved, 1 - first_diagonal);

    let lateral_random = counter_hash(random ^ 0xA511_E9B3);
    if random & 4 == 0 {
        try_lateral(&mut cells, &mut moved, 2, 3, lateral_random);
        try_lateral(&mut cells, &mut moved, 0, 1, lateral_random.rotate_left(11));
    } else {
        try_lateral(&mut cells, &mut moved, 0, 1, lateral_random);
        try_lateral(&mut cells, &mut moved, 2, 3, lateral_random.rotate_left(11));
    }
    cells
}

/// Compatibility name for the Phase 3 Empty/Wall/Sand callers.
pub fn update_sand_block(cells: [Cell; 4], random: u32) -> [Cell; 4] {
    update_matter_block(cells, random)
}

fn try_vertical(cells: &mut [Cell; 4], moved: &mut u32, column: usize) {
    let below = column + 2;
    if can_fall(cells[column], cells[below]) {
        try_swap_cells(cells, moved, column, below);
    } else if can_rise(cells[below], cells[column]) {
        try_swap_cells(cells, moved, below, column);
    }
}

fn try_fall_diagonal(cells: &mut [Cell; 4], moved: &mut u32, column: usize) {
    let below = column + 2;
    let diagonal = (1 - column) + 2;
    if !can_fall(cells[column], cells[below]) && can_fall(cells[column], cells[diagonal]) {
        try_swap_cells(cells, moved, column, diagonal);
    }
}

fn try_rise_diagonal(cells: &mut [Cell; 4], moved: &mut u32, column: usize) {
    let bottom = column + 2;
    let diagonal = 1 - column;
    if !can_rise(cells[bottom], cells[column]) && can_rise(cells[bottom], cells[diagonal]) {
        try_swap_cells(cells, moved, bottom, diagonal);
    }
}

fn try_lateral(cells: &mut [Cell; 4], moved: &mut u32, left: usize, right: usize, random: u32) {
    if can_spread(cells[left], cells[right], random) {
        try_swap_cells(cells, moved, left, right);
    } else if can_spread(cells[right], cells[left], random) {
        try_swap_cells(cells, moved, right, left);
    }
}

fn can_fall(source: Cell, destination: Cell) -> bool {
    let source = metadata_for_cell(source);
    let destination = metadata_for_cell(destination);
    if source.behavior != MaterialBehavior::Powder as u32
        && source.behavior != MaterialBehavior::Liquid as u32
    {
        return false;
    }
    destination.behavior == MaterialBehavior::Empty as u32
        || destination.behavior == MaterialBehavior::Gas as u32
        || (destination.behavior == MaterialBehavior::Liquid as u32
            && source.density > destination.density)
}

fn can_rise(source: Cell, destination: Cell) -> bool {
    let source = metadata_for_cell(source);
    let destination = metadata_for_cell(destination);
    source.behavior == MaterialBehavior::Gas as u32
        && (destination.behavior == MaterialBehavior::Empty as u32
            || ((destination.behavior == MaterialBehavior::Powder as u32
                || destination.behavior == MaterialBehavior::Liquid as u32)
                && destination.density > source.density))
}

fn can_spread(source: Cell, destination: Cell, random: u32) -> bool {
    let source = metadata_for_cell(source);
    let destination = metadata_for_cell(destination);
    let legal_destination = destination.behavior == MaterialBehavior::Empty as u32
        || (source.behavior == MaterialBehavior::Liquid as u32
            && destination.behavior == MaterialBehavior::Gas as u32);
    (source.behavior == MaterialBehavior::Liquid as u32
        || source.behavior == MaterialBehavior::Gas as u32)
        && legal_destination
        && (random & 255) < source.dispersion
}

fn metadata_for_cell(cell: Cell) -> MaterialMetadata {
    material_metadata_or_inert(cell.material_id)
}

#[allow(clippy::manual_swap)] // Array::swap is not lowerable by the pinned rust-gpu alpha.
fn swap_cells(cells: &mut [Cell; 4], left: usize, right: usize) {
    let temporary = cells[left];
    cells[left] = cells[right];
    cells[right] = temporary;
}

fn try_swap_cells(cells: &mut [Cell; 4], moved: &mut u32, left: usize, right: usize) {
    let positions = (1_u32 << left) | (1_u32 << right);
    if *moved & positions == 0 {
        swap_cells(cells, left, right);
        *moved |= positions;
    }
}

/// Compile-time Cell ABI size.
pub const CELL_BYTES: usize = core::mem::size_of::<Cell>();
/// Compile-time AirCell ABI size.
pub const AIR_CELL_BYTES: usize = core::mem::size_of::<AirCell>();
/// Compile-time material metadata ABI size.
pub const MATERIAL_METADATA_BYTES: usize = core::mem::size_of::<MaterialMetadata>();
/// Compile-time debug-counter ABI size.
pub const DEBUG_COUNTERS_BYTES: usize = core::mem::size_of::<DebugCounters>();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_sizes_are_stable() {
        assert_eq!(CELL_BYTES, 16);
        assert_eq!(AIR_CELL_BYTES, 16);
        assert_eq!(MATERIAL_METADATA_BYTES, 16);
        assert_eq!(DEBUG_COUNTERS_BYTES, 60);
        assert_eq!(core::mem::size_of::<SimPushConstants>(), 32);
        assert_eq!(core::mem::size_of::<PresentationPushConstants>(), 32);
        assert_eq!(core::mem::size_of::<OverlayVertex>(), 20);
        assert_eq!(core::mem::size_of::<OverlayPushConstants>(), 32);
        assert_eq!(core::mem::size_of::<EditCell>(), 16);
        assert_eq!(core::mem::align_of::<MaterialMetadata>(), 4);
        assert_eq!(core::mem::offset_of!(MaterialMetadata, behavior), 0);
        assert_eq!(core::mem::offset_of!(MaterialMetadata, density), 4);
        assert_eq!(core::mem::offset_of!(MaterialMetadata, dispersion), 8);
        assert_eq!(core::mem::offset_of!(MaterialMetadata, color_rgba8), 12);
        assert_eq!(
            core::mem::offset_of!(PresentationPushConstants, grid_width),
            0
        );
        assert_eq!(
            core::mem::offset_of!(PresentationPushConstants, framebuffer_width),
            8
        );
        assert_eq!(
            core::mem::offset_of!(PresentationPushConstants, center_x),
            16
        );
        assert_eq!(
            core::mem::offset_of!(PresentationPushConstants, physical_pixels_per_cell),
            24
        );
        assert_eq!(core::mem::offset_of!(OverlayVertex, atlas_uv), 8);
        assert_eq!(core::mem::offset_of!(OverlayVertex, color_rgba8), 16);
        assert_eq!(
            core::mem::offset_of!(OverlayPushConstants, pixels_per_point),
            16
        );
    }

    #[test]
    fn presentation_camera_maps_pixel_centers_and_background_exactly() {
        let constants = PresentationPushConstants {
            grid_width: 4,
            grid_height: 3,
            framebuffer_width: 8,
            framebuffer_height: 6,
            center_x: 2.0,
            center_y: 1.5,
            physical_pixels_per_cell: 2.0,
            reserved: 0.0,
        };
        assert_eq!(presentation_cell_index(&constants, [0.5, 0.5]), 0);
        assert_eq!(presentation_cell_index(&constants, [2.5, 0.5]), 1);
        assert_eq!(presentation_cell_index(&constants, [6.5, 4.5]), 11);
        assert_eq!(
            presentation_cell_index(&constants, [-0.5, 0.5]),
            PRESENTATION_OUTSIDE_GRID
        );

        let panned = PresentationPushConstants {
            center_x: 0.5,
            center_y: 0.5,
            ..constants
        };
        assert_eq!(presentation_cell_index(&panned, [3.5, 2.5]), 0);
        assert_eq!(
            presentation_cell_index(&panned, [0.5, 0.5]),
            PRESENTATION_OUTSIDE_GRID
        );
    }

    #[test]
    fn presentation_camera_rejects_invalid_scale() {
        let mut constants = PresentationPushConstants {
            grid_width: 1,
            grid_height: 1,
            framebuffer_width: 1,
            framebuffer_height: 1,
            center_x: 0.5,
            center_y: 0.5,
            physical_pixels_per_cell: 1.0,
            reserved: 0.0,
        };
        for invalid in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            constants.physical_pixels_per_cell = invalid;
            assert_eq!(
                presentation_cell_index(&constants, [0.5, 0.5]),
                PRESENTATION_OUTSIDE_GRID
            );
        }
    }

    #[test]
    fn counter_hash_is_repeatable_and_nontrivial() {
        assert_eq!(counter_hash(7), counter_hash(7));
        assert_ne!(counter_hash(7), counter_hash(8));
    }

    #[test]
    fn material_ids_decode_without_transmute() {
        assert_eq!(MaterialId::from_u32(2), Some(MaterialId::Sand));
        assert_eq!(MaterialId::from_u32(99), None);
    }

    #[test]
    fn phase_four_metadata_is_exact_and_future_materials_are_inert() {
        let expected = [
            (MaterialBehavior::Empty, 0, 0, 0xFF14_0F0C),
            (MaterialBehavior::Solid, 255, 0, 0xFF5C_524C),
            (MaterialBehavior::Powder, 180, 0, 0xFF5A_B1D2),
            (MaterialBehavior::Solid, 220, 0, 0xFF70_6A64),
            (MaterialBehavior::Solid, 240, 0, 0xFFB4_A591),
            (MaterialBehavior::Liquid, 100, 256, 0xFFDC_732D),
            (MaterialBehavior::Liquid, 80, 96, 0xFF23_7DB9),
            (MaterialBehavior::Gas, 10, 160, 0xBE8C_827D),
        ];
        for (id, &(behavior, density, dispersion, color_rgba8)) in expected.iter().enumerate() {
            let metadata = material_metadata(MaterialId::from_u32(id as u32).unwrap()).unwrap();
            assert_eq!(
                metadata,
                MaterialMetadata {
                    behavior: behavior as u32,
                    density,
                    dispersion,
                    color_rgba8,
                }
            );
        }
        for id in 8..MATERIAL_ID_COUNT as u32 {
            assert!(material_metadata(MaterialId::from_u32(id).unwrap()).is_none());
        }
    }

    #[test]
    fn debug_counters_report_total_and_occupied_cells() {
        let mut counters = DebugCounters::default();
        assert_eq!(counters.total_cells(), 0);
        assert_eq!(counters.occupied_cells(), 0);
        counters.material_counts[MaterialId::Empty as usize] = 7;
        counters.material_counts[MaterialId::Water as usize] = 3;
        counters.material_counts[MaterialId::Smoke as usize] = 2;
        counters.invalid_count = 1;
        assert_eq!(counters.material_count(MaterialId::Water), 3);
        assert_eq!(counters.total_cells(), 13);
        assert_eq!(counters.occupied_cells(), 6);
    }

    #[test]
    fn counter_random_is_partitioned() {
        assert_eq!(counter_random(7, 3, 1, 11), counter_random(7, 3, 1, 11));
        assert_ne!(counter_random(7, 3, 1, 11), counter_random(7, 3, 2, 11));
    }

    #[test]
    fn sand_block_rule_conserves_a_fall() {
        let block = [
            Cell::with_material(MaterialId::Sand),
            Cell::with_material(MaterialId::Wall),
            Cell::with_material(MaterialId::Empty),
            Cell::with_material(MaterialId::Wall),
        ];
        let updated = update_sand_block(block, 0);
        assert_eq!(updated[0].material(), Some(MaterialId::Empty));
        assert_eq!(updated[2].material(), Some(MaterialId::Sand));
    }

    #[test]
    fn generic_density_and_direction_examples_are_hard_coded() {
        let wall = Cell::with_material(MaterialId::Wall);
        for (upper, lower) in [
            (MaterialId::Sand, MaterialId::Water),
            (MaterialId::Water, MaterialId::Oil),
        ] {
            let updated = update_matter_block(
                [
                    Cell::with_material(upper),
                    wall,
                    Cell::with_material(lower),
                    wall,
                ],
                0,
            );
            assert_eq!(updated[0].material(), Some(lower));
            assert_eq!(updated[2].material(), Some(upper));
        }

        let oil_over_water = update_matter_block(
            [
                Cell::with_material(MaterialId::Oil),
                wall,
                Cell::with_material(MaterialId::Water),
                wall,
            ],
            0,
        );
        assert_eq!(oil_over_water[0].material(), Some(MaterialId::Oil));
        assert_eq!(oil_over_water[2].material(), Some(MaterialId::Water));

        let smoke = update_matter_block(
            [
                Cell::with_material(MaterialId::Empty),
                wall,
                Cell::with_material(MaterialId::Smoke),
                wall,
            ],
            0,
        );
        assert_eq!(smoke[0].material(), Some(MaterialId::Smoke));
        assert_eq!(smoke[2].material(), Some(MaterialId::Empty));

        let water = update_matter_block(
            [
                wall,
                wall,
                Cell::with_material(MaterialId::Water),
                Cell::with_material(MaterialId::Empty),
            ],
            0,
        );
        assert_eq!(water[2].material(), Some(MaterialId::Empty));
        assert_eq!(water[3].material(), Some(MaterialId::Water));
    }

    #[test]
    fn every_phase_four_block_conserves_cells_and_solids() {
        let random_words = [0, 1, 2, 4, 0x1234_5678, u32::MAX];
        for encoded in 0_u32..4096 {
            let mut value = encoded;
            let mut block = [Cell::default(); 4];
            for (position, cell) in block.iter_mut().enumerate() {
                let id = value & 7;
                value >>= 3;
                *cell = Cell {
                    material_id: id,
                    flags_lifetime: position as u32 + 10,
                    temperature: position as f32 + 0.25,
                    aux: position as u32 + 20,
                };
            }
            for &random in &random_words {
                let updated = update_matter_block(block, random);
                for original in block {
                    assert!(updated.contains(&original));
                }
                for position in 0..4 {
                    if matches!(
                        block[position].material(),
                        Some(MaterialId::Wall | MaterialId::Stone | MaterialId::Metal)
                    ) {
                        assert_eq!(updated[position], block[position]);
                    }
                }
            }
        }
    }
}
