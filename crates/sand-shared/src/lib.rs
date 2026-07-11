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

/// Material motion and presentation properties shared by host and shader code.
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

/// Returns the currently active motion and presentation properties for a material.
///
/// [`MaterialId::Spark`] remains reserved for Phase 9 and returns `None`; the
/// matter rule treats it as an inert barrier and presentation renders the
/// diagnostic fallback color.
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
        MaterialId::Steam => MaterialMetadata::new(MaterialBehavior::Gas, 4, 224, 0xBEE9_E1D7),
        MaterialId::Fire => MaterialMetadata::new(MaterialBehavior::Gas, 1, 224, 0xFF14_5AFF),
        MaterialId::Wood => MaterialMetadata::new(MaterialBehavior::Solid, 180, 0, 0xFF2D_5C91),
        MaterialId::Ice => MaterialMetadata::new(MaterialBehavior::Solid, 115, 0, 0xFFF5_CDA0),
        MaterialId::Lava => MaterialMetadata::new(MaterialBehavior::Liquid, 210, 24, 0xFF0C_41EB),
        MaterialId::Spark => return None,
    };
    Some(metadata)
}

/// Returns active metadata or an inert diagnostic fallback.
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
        8 => MaterialMetadata::new(MaterialBehavior::Gas, 4, 224, 0xBEE9_E1D7),
        9 => MaterialMetadata::new(MaterialBehavior::Gas, 1, 224, 0xFF14_5AFF),
        10 => MaterialMetadata::new(MaterialBehavior::Solid, 180, 0, 0xFF2D_5C91),
        11 => MaterialMetadata::new(MaterialBehavior::Solid, 115, 0, 0xFFF5_CDA0),
        12 => MaterialMetadata::new(MaterialBehavior::Liquid, 210, 24, 0xFF0C_41EB),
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

/// Minimum finite temperature accepted by the thermal rules.
pub const THERMAL_MIN_TEMPERATURE: f32 = -200.0;
/// Maximum finite temperature accepted by the thermal rules.
pub const THERMAL_MAX_TEMPERATURE: f32 = 2000.0;
/// Binary-exact relaxation factor toward the room-temperature baseline.
pub const THERMAL_BATH_FACTOR: f32 = 1023.0 / 1024.0;
/// Temperature at or above which the diagnostic scan classifies a cell as hot.
pub const THERMAL_HOT_TEMPERATURE: f32 = 100.0;
/// Temperature at or below which the diagnostic scan classifies a cell as cold.
pub const THERMAL_COLD_TEMPERATURE: f32 = -20.0;

/// Mask selecting the low sixteen lifecycle-counter bits in `flags_lifetime`.
pub const THERMAL_LIFETIME_MASK: u32 = 0x0000_FFFF;
/// Mask selecting application-owned flag bits that thermal rules must preserve.
pub const THERMAL_GENERIC_FLAGS_MASK: u32 = 0x1FFF_0000;
/// Transient marker consumed by evaluation after a temperature repair or clamp.
pub const THERMAL_REPAIRED_OR_CLAMPED: u32 = 1 << 29;
/// Flag marking a Wood cell whose bounded fuel lifetime is active.
pub const THERMAL_BURNING: u32 = 1 << 30;
/// Flag marking a Phase 6 material whose fresh defaults have been installed.
pub const THERMAL_INITIALIZED: u32 = 1 << 31;

/// Fresh or post-combustion Smoke lifetime in ticks.
pub const SMOKE_LIFETIME: u32 = 120;
/// Fresh directly painted Fire lifetime in ticks.
pub const FIRE_LIFETIME: u32 = 48;
/// Fire lifetime produced by Oil ignition.
pub const OIL_FIRE_LIFETIME: u32 = 80;
/// Fire lifetime produced by hot Smoke ignition.
pub const SMOKE_FIRE_LIFETIME: u32 = 32;
/// Fuel lifetime assigned when Wood begins burning.
pub const WOOD_BURN_LIFETIME: u32 = 160;
/// Fire lifetime produced when burning Wood exhausts its fuel.
pub const WOOD_FIRE_LIFETIME: u32 = 24;

/// Evaluation event bit for a repaired or clamped input temperature.
pub const THERMAL_EVENT_REPAIRED_OR_CLAMPED: u32 = 1 << 0;
/// Evaluation event bit for a reversible material phase transition.
pub const THERMAL_EVENT_PHASE_TRANSITION: u32 = 1 << 1;
/// Evaluation event bit for newly ignited fuel.
pub const THERMAL_EVENT_IGNITION: u32 = 1 << 2;
/// Evaluation event bit for Fire or Wood quenched by its environment.
pub const THERMAL_EVENT_EXTINGUISHMENT: u32 = 1 << 3;
/// Evaluation event bit for exhausted Fire, Wood, or Smoke lifetime.
pub const THERMAL_EVENT_BURNOUT: u32 = 1 << 4;

/// Bit selecting the north entry in a cardinal-neighbor array.
pub const THERMAL_NEIGHBOR_NORTH: u32 = 1 << 0;
/// Bit selecting the east entry in a cardinal-neighbor array.
pub const THERMAL_NEIGHBOR_EAST: u32 = 1 << 1;
/// Bit selecting the south entry in a cardinal-neighbor array.
pub const THERMAL_NEIGHBOR_SOUTH: u32 = 1 << 2;
/// Bit selecting the west entry in a cardinal-neighbor array.
pub const THERMAL_NEIGHBOR_WEST: u32 = 1 << 3;
/// Mask selecting every cardinal-neighbor entry.
pub const THERMAL_NEIGHBOR_ALL: u32 = 0xF;

/// Heat transport properties for one active material.
///
/// Temperature uses a Celsius-like offset from the 20 °C room baseline.
/// `default_lifetime` occupies only the low sixteen lifecycle bits.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ThermalProperties {
    /// Relative heat capacity used for pair energy weighting.
    pub heat_capacity: f32,
    /// Fraction of the pair-equilibrium delta transferred by one edge pass.
    pub conductivity: f32,
    /// Fresh material temperature relative to the room baseline.
    pub default_temperature: f32,
    /// Fresh low-sixteen-bit lifecycle counter.
    pub default_lifetime: u32,
}

impl ThermalProperties {
    const fn new(
        heat_capacity: f32,
        conductivity: f32,
        default_temperature: f32,
        default_lifetime: u32,
    ) -> Self {
        Self {
            heat_capacity,
            conductivity,
            default_temperature,
            default_lifetime,
        }
    }
}

/// Returns Phase 6 thermal properties or an inert zero-valued fallback.
///
/// Empty, Spark, and corrupt identifiers have zero heat capacity and
/// conductivity, so they cannot exchange heat.
pub const fn thermal_properties_or_inert(material_id: u32) -> ThermalProperties {
    match material_id {
        1 => ThermalProperties::new(4.0, 0.05, 0.0, 0),
        2 => ThermalProperties::new(0.8, 0.10, 0.0, 0),
        3 => ThermalProperties::new(1.0, 0.20, 0.0, 0),
        4 => ThermalProperties::new(0.5, 0.50, 0.0, 0),
        5 => ThermalProperties::new(4.0, 0.30, 0.0, 0),
        6 => ThermalProperties::new(2.0, 0.10, 0.0, 0),
        7 => ThermalProperties::new(1.0, 0.08, 200.0, SMOKE_LIFETIME),
        8 => ThermalProperties::new(2.0, 0.12, 100.0, 0),
        9 => ThermalProperties::new(1.5, 0.35, 780.0, FIRE_LIFETIME),
        10 => ThermalProperties::new(1.5, 0.25, 0.0, 0),
        11 => ThermalProperties::new(2.0, 0.25, -40.0, 0),
        12 => ThermalProperties::new(2.0, 0.30, 1180.0, 0),
        _ => ThermalProperties::new(0.0, 0.0, 0.0, 0),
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
    /// Finite thermal state relative to the 20 °C room baseline.
    pub temperature: f32,
    /// Material-specific auxiliary state.
    pub aux: u32,
}

impl Cell {
    /// Creates a fresh cell containing `material` and its thermal defaults.
    pub const fn with_material(material: MaterialId) -> Self {
        default_cell_for_material_id(material as u32)
    }

    /// Returns the decoded material, or `None` for corrupt/future identifiers.
    pub const fn material(self) -> Option<MaterialId> {
        MaterialId::from_u32(self.material_id)
    }
}

/// Creates a fresh cell for a numeric material identifier.
///
/// Phase 6 materials receive [`THERMAL_INITIALIZED`], their documented fresh
/// temperature, and any fresh lifetime. Spark and corrupt identifiers remain
/// inert, retain the requested numeric identifier, and receive zero payload.
pub const fn default_cell_for_material_id(material_id: u32) -> Cell {
    let properties = thermal_properties_or_inert(material_id);
    let initialized =
        if material_id >= MaterialId::Smoke as u32 && material_id <= MaterialId::Lava as u32 {
            THERMAL_INITIALIZED
        } else {
            0
        };
    Cell {
        material_id,
        flags_lifetime: initialized | (properties.default_lifetime & THERMAL_LIFETIME_MASK),
        temperature: properties.default_temperature,
        aux: 0,
    }
}

/// Compact counters produced by Phase 6 evaluation and diagnostic scans.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable)]
pub struct ThermalDiagnostics {
    /// Cells whose temperature required non-finite repair or range clamping.
    pub repaired_or_clamped: u32,
    /// Reversible Water/Ice/Steam or Stone/Lava transitions.
    pub phase_transitions: u32,
    /// Oil, Smoke, or Wood ignition events.
    pub ignitions: u32,
    /// Fire or burning Wood extinguishment events.
    pub extinguishments: u32,
    /// Fire, Wood, or Smoke lifetime-exhaustion events.
    pub burnouts: u32,
    /// Current Fire and burning-Wood cell count.
    pub burning_cells: u32,
    /// Current occupied cells at or above [`THERMAL_HOT_TEMPERATURE`].
    pub hot_cells: u32,
    /// Current occupied cells at or below [`THERMAL_COLD_TEMPERATURE`].
    pub cold_cells: u32,
}

/// Complete result of one disjoint thermal edge update.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ThermalPairResult {
    /// Updated first endpoint.
    pub first: Cell,
    /// Updated second endpoint.
    pub second: Cell,
}

/// Complete proposal and event mask for one synchronous thermal evaluation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct ThermalEvaluation {
    /// Proposed complete cell written to the proposal buffer.
    pub cell: Cell,
    /// Bitwise combination of `THERMAL_EVENT_*` constants.
    pub events: u32,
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

/// Exchanges heat across one race-free cardinal edge.
///
/// Both temperatures are first repaired to the finite Phase 6 range. A repair
/// sets [`THERMAL_REPAIRED_OR_CLAMPED`] on that endpoint for the later
/// synchronous evaluation to consume. Empty, Spark, corrupt, or otherwise
/// insulating endpoints are returned after repair without exchanging heat.
pub fn update_thermal_pair(first: Cell, second: Cell) -> ThermalPairResult {
    let mut first = repair_thermal_temperature(first);
    let mut second = repair_thermal_temperature(second);
    let first_properties = thermal_properties_or_inert(first.material_id);
    let second_properties = thermal_properties_or_inert(second.material_id);
    if first_properties.heat_capacity <= 0.0
        || second_properties.heat_capacity <= 0.0
        || first_properties.conductivity <= 0.0
        || second_properties.conductivity <= 0.0
    {
        return ThermalPairResult { first, second };
    }

    let total_capacity = first_properties.heat_capacity + second_properties.heat_capacity;
    let equilibrium = (first_properties.heat_capacity * first.temperature
        + second_properties.heat_capacity * second.temperature)
        / total_capacity;
    let alpha = if first_properties.conductivity < second_properties.conductivity {
        first_properties.conductivity
    } else {
        second_properties.conductivity
    };
    first.temperature += alpha * (equilibrium - first.temperature);
    second.temperature += alpha * (equilibrium - second.temperature);
    first = repair_thermal_temperature(first);
    second = repair_thermal_temperature(second);
    ThermalPairResult { first, second }
}

/// Evaluates one cell from a stable post-conduction neighborhood snapshot.
///
/// `neighbors` are ordered north, east, south, and west. The corresponding low
/// four bits of `neighbor_mask` identify entries that are in bounds. The
/// returned proposal depends only on the supplied snapshot and never mutates a
/// neighbor, preventing same-tick reaction cascades when all cells are
/// evaluated in parallel.
pub fn evaluate_thermal_cell(
    cell: Cell,
    neighbors: [Cell; 4],
    neighbor_mask: u32,
) -> ThermalEvaluation {
    let mut cell = repair_thermal_temperature(cell);
    let mut events = 0_u32;
    if cell.flags_lifetime & THERMAL_REPAIRED_OR_CLAMPED != 0 {
        events |= THERMAL_EVENT_REPAIRED_OR_CLAMPED;
        cell.flags_lifetime &= !THERMAL_REPAIRED_OR_CLAMPED;
    }

    let generic_flags = cell.flags_lifetime & THERMAL_GENERIC_FLAGS_MASK;
    let phase_six_material =
        cell.material_id >= MaterialId::Smoke as u32 && cell.material_id <= MaterialId::Lava as u32;
    if phase_six_material && cell.flags_lifetime & THERMAL_INITIALIZED == 0 {
        let fresh = default_cell_for_material_id(cell.material_id);
        cell.flags_lifetime = generic_flags
            | (fresh.flags_lifetime
                & (THERMAL_LIFETIME_MASK | THERMAL_BURNING | THERMAL_INITIALIZED));
        cell.temperature = fresh.temperature;
        return ThermalEvaluation { cell, events };
    }

    cell.flags_lifetime = normalized_thermal_flags(cell, generic_flags);
    let mut neighbor_facts = 0_u32;
    let mut coolant_count = 0_u32;
    if neighbor_mask & THERMAL_NEIGHBOR_NORTH != 0 {
        neighbor_facts |= facts_for_neighbor(neighbors[0]);
        coolant_count += coolant_for_neighbor(neighbors[0]);
    }
    if neighbor_mask & THERMAL_NEIGHBOR_EAST != 0 {
        neighbor_facts |= facts_for_neighbor(neighbors[1]);
        coolant_count += coolant_for_neighbor(neighbors[1]);
    }
    if neighbor_mask & THERMAL_NEIGHBOR_SOUTH != 0 {
        neighbor_facts |= facts_for_neighbor(neighbors[2]);
        coolant_count += coolant_for_neighbor(neighbors[2]);
    }
    if neighbor_mask & THERMAL_NEIGHBOR_WEST != 0 {
        neighbor_facts |= facts_for_neighbor(neighbors[3]);
        coolant_count += coolant_for_neighbor(neighbors[3]);
    }
    let has_igniter = neighbor_facts & NEIGHBOR_IGNITER != 0;
    let has_lava = neighbor_facts & NEIGHBOR_LAVA != 0;

    match cell.material_id {
        5 => {
            if has_lava {
                cell = transition_cell(cell, MaterialId::Steam, at_least(cell.temperature, 100.0));
                events |= THERMAL_EVENT_PHASE_TRANSITION;
            } else if cell.temperature <= -20.0 {
                cell = transition_cell(cell, MaterialId::Ice, cell.temperature);
                events |= THERMAL_EVENT_PHASE_TRANSITION;
            } else if cell.temperature >= 80.0 {
                cell = transition_cell(cell, MaterialId::Steam, cell.temperature);
                events |= THERMAL_EVENT_PHASE_TRANSITION;
            }
        }
        11 => {
            if has_lava {
                cell = transition_cell(cell, MaterialId::Steam, at_least(cell.temperature, 100.0));
                events |= THERMAL_EVENT_PHASE_TRANSITION;
            } else if cell.temperature >= -18.0 {
                cell = transition_cell(cell, MaterialId::Water, cell.temperature);
                events |= THERMAL_EVENT_PHASE_TRANSITION;
            }
        }
        8 => {
            if cell.temperature <= 78.0 {
                cell = transition_cell(cell, MaterialId::Water, cell.temperature);
                events |= THERMAL_EVENT_PHASE_TRANSITION;
            }
        }
        3 => {
            if cell.temperature >= 1080.0 {
                cell = transition_cell(cell, MaterialId::Lava, cell.temperature);
                events |= THERMAL_EVENT_PHASE_TRANSITION;
            }
        }
        12 => {
            if coolant_count >= 3 || cell.temperature <= 880.0 {
                cell = transition_cell(cell, MaterialId::Stone, cell.temperature);
                events |= THERMAL_EVENT_PHASE_TRANSITION;
            }
        }
        6 => {
            if cell.temperature >= 180.0 || (has_igniter && cell.temperature >= 60.0) {
                cell = fire_cell(cell, OIL_FIRE_LIFETIME);
                events |= THERMAL_EVENT_IGNITION;
            }
        }
        7 => {
            if cell.temperature >= 430.0 {
                cell = fire_cell(cell, SMOKE_FIRE_LIFETIME);
                events |= THERMAL_EVENT_IGNITION;
            } else {
                let lifetime = thermal_lifetime(cell);
                if lifetime <= 1 {
                    cell = Cell::default();
                    events |= THERMAL_EVENT_BURNOUT;
                } else {
                    cell.flags_lifetime = generic_flags
                        | THERMAL_INITIALIZED
                        | ((lifetime - 1) & THERMAL_LIFETIME_MASK);
                }
            }
        }
        9 => {
            if coolant_count != 0 || cell.temperature < 620.0 {
                cell = smoke_cell(cell);
                events |= THERMAL_EVENT_EXTINGUISHMENT;
            } else {
                let lifetime = thermal_lifetime(cell);
                if lifetime <= 1 {
                    cell = smoke_cell(cell);
                    events |= THERMAL_EVENT_BURNOUT;
                } else {
                    cell.flags_lifetime = generic_flags
                        | THERMAL_INITIALIZED
                        | ((lifetime - 1) & THERMAL_LIFETIME_MASK);
                    cell.temperature = at_least(cell.temperature, 780.0);
                }
            }
        }
        10 => {
            if cell.flags_lifetime & THERMAL_BURNING != 0 {
                if coolant_count != 0 {
                    cell.flags_lifetime = generic_flags | THERMAL_INITIALIZED;
                    events |= THERMAL_EVENT_EXTINGUISHMENT;
                } else {
                    let lifetime = thermal_lifetime(cell);
                    if lifetime <= 1 {
                        cell = fire_cell(cell, WOOD_FIRE_LIFETIME);
                        events |= THERMAL_EVENT_BURNOUT;
                    } else {
                        cell.flags_lifetime = generic_flags
                            | THERMAL_INITIALIZED
                            | THERMAL_BURNING
                            | ((lifetime - 1) & THERMAL_LIFETIME_MASK);
                        cell.temperature = at_least(cell.temperature, 700.0);
                    }
                }
            } else if cell.temperature >= 280.0 || (has_igniter && cell.temperature >= 100.0) {
                cell.flags_lifetime =
                    generic_flags | THERMAL_INITIALIZED | THERMAL_BURNING | WOOD_BURN_LIFETIME;
                cell.temperature = at_least(cell.temperature, 700.0);
                events |= THERMAL_EVENT_IGNITION;
            }
        }
        _ => {}
    }

    if receives_fixed_thermal_bath(cell) {
        cell.temperature *= THERMAL_BATH_FACTOR;
    }
    cell = repair_thermal_temperature(cell);
    if cell.flags_lifetime & THERMAL_REPAIRED_OR_CLAMPED != 0 {
        events |= THERMAL_EVENT_REPAIRED_OR_CLAMPED;
        cell.flags_lifetime &= !THERMAL_REPAIRED_OR_CLAMPED;
    }
    ThermalEvaluation { cell, events }
}

/// Reports whether a committed cell contributes to `burning_cells`.
pub const fn thermal_cell_is_burning(cell: Cell) -> bool {
    cell.material_id == MaterialId::Fire as u32
        || (cell.material_id == MaterialId::Wood as u32
            && cell.flags_lifetime & THERMAL_BURNING != 0)
}

/// Reports whether a stable occupied cell contributes to `hot_cells`.
pub fn thermal_cell_is_hot(cell: Cell) -> bool {
    cell.material_id > MaterialId::Empty as u32
        && cell.material_id <= MaterialId::Spark as u32
        && !cell.temperature.is_nan()
        && cell.temperature >= THERMAL_HOT_TEMPERATURE
}

/// Reports whether a stable occupied cell contributes to `cold_cells`.
pub fn thermal_cell_is_cold(cell: Cell) -> bool {
    cell.material_id > MaterialId::Empty as u32
        && cell.material_id <= MaterialId::Spark as u32
        && !cell.temperature.is_nan()
        && cell.temperature <= THERMAL_COLD_TEMPERATURE
}

const NEIGHBOR_IGNITER: u32 = 1 << 0;
const NEIGHBOR_LAVA: u32 = 1 << 1;

fn facts_for_neighbor(cell: Cell) -> u32 {
    if cell.material_id == MaterialId::Lava as u32 {
        NEIGHBOR_IGNITER | NEIGHBOR_LAVA
    } else if cell.material_id == MaterialId::Fire as u32 {
        NEIGHBOR_IGNITER
    } else {
        0
    }
}

fn coolant_for_neighbor(cell: Cell) -> u32 {
    if cell.material_id == MaterialId::Water as u32 || cell.material_id == MaterialId::Ice as u32 {
        1
    } else {
        0
    }
}

fn repair_thermal_temperature(mut cell: Cell) -> Cell {
    let repaired = if cell.temperature.is_nan() {
        cell.temperature = 0.0;
        true
    } else if cell.temperature < THERMAL_MIN_TEMPERATURE {
        cell.temperature = THERMAL_MIN_TEMPERATURE;
        true
    } else if cell.temperature > THERMAL_MAX_TEMPERATURE {
        cell.temperature = THERMAL_MAX_TEMPERATURE;
        true
    } else {
        false
    };
    if repaired {
        cell.flags_lifetime |= THERMAL_REPAIRED_OR_CLAMPED;
    }
    cell
}

fn normalized_thermal_flags(cell: Cell, generic_flags: u32) -> u32 {
    if cell.material_id == MaterialId::Smoke as u32 || cell.material_id == MaterialId::Fire as u32 {
        generic_flags | THERMAL_INITIALIZED | thermal_lifetime(cell)
    } else if cell.material_id == MaterialId::Wood as u32 {
        let burning = cell.flags_lifetime & THERMAL_BURNING;
        let lifetime = if burning != 0 {
            thermal_lifetime(cell)
        } else {
            0
        };
        generic_flags | THERMAL_INITIALIZED | burning | lifetime
    } else if cell.material_id == MaterialId::Steam as u32
        || cell.material_id == MaterialId::Ice as u32
        || cell.material_id == MaterialId::Lava as u32
    {
        generic_flags | THERMAL_INITIALIZED
    } else if cell.material_id <= MaterialId::Oil as u32 {
        generic_flags
    } else {
        cell.flags_lifetime & !THERMAL_REPAIRED_OR_CLAMPED
    }
}

const fn thermal_lifetime(cell: Cell) -> u32 {
    cell.flags_lifetime & THERMAL_LIFETIME_MASK
}

fn transition_cell(mut cell: Cell, material: MaterialId, temperature: f32) -> Cell {
    let generic_flags = cell.flags_lifetime & THERMAL_GENERIC_FLAGS_MASK;
    cell.material_id = material as u32;
    cell.temperature = temperature;
    cell.flags_lifetime = generic_flags;
    if material as u32 >= MaterialId::Smoke as u32 && material as u32 <= MaterialId::Lava as u32 {
        cell.flags_lifetime |= THERMAL_INITIALIZED;
    }
    cell
}

fn fire_cell(mut cell: Cell, lifetime: u32) -> Cell {
    let generic_flags = cell.flags_lifetime & THERMAL_GENERIC_FLAGS_MASK;
    cell.material_id = MaterialId::Fire as u32;
    cell.flags_lifetime = generic_flags | THERMAL_INITIALIZED | (lifetime & THERMAL_LIFETIME_MASK);
    cell.temperature = at_least(cell.temperature, 780.0);
    cell
}

fn smoke_cell(mut cell: Cell) -> Cell {
    let generic_flags = cell.flags_lifetime & THERMAL_GENERIC_FLAGS_MASK;
    cell.material_id = MaterialId::Smoke as u32;
    cell.flags_lifetime = generic_flags | THERMAL_INITIALIZED | SMOKE_LIFETIME;
    cell.temperature = 200.0;
    cell
}

fn receives_fixed_thermal_bath(cell: Cell) -> bool {
    if cell.material_id == MaterialId::Empty as u32
        || cell.material_id == MaterialId::Spark as u32
        || cell.material_id > MaterialId::Spark as u32
        || cell.material_id == MaterialId::Fire as u32
        || cell.material_id == MaterialId::Lava as u32
    {
        return false;
    }
    cell.material_id != MaterialId::Wood as u32 || cell.flags_lifetime & THERMAL_BURNING == 0
}

const fn at_least(value: f32, floor: f32) -> f32 {
    if value < floor { floor } else { value }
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
/// operation permutes complete cells, and a moved-position mask limits each
/// cell to one destination in this invocation. Liquid density inversions use
/// lateral circulation or one packed diagonal exchange rather than a direct
/// vertical transposition.
pub fn update_matter_block(mut cells: [Cell; 4], random: u32) -> [Cell; 4] {
    let mut moved = 0_u32;
    let first_column = (random & 1) as usize;
    try_liquid_circulation(&mut cells, &mut moved, first_column);
    try_liquid_circulation(&mut cells, &mut moved, 1 - first_column);

    try_vertical(&mut cells, &mut moved, first_column);
    try_vertical(&mut cells, &mut moved, 1 - first_column);

    let first_diagonal = ((random >> 1) & 1) as usize;
    try_packed_liquid_diagonal_exchange(&mut cells, &mut moved, first_diagonal);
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

fn try_liquid_circulation(cells: &mut [Cell; 4], moved: &mut u32, column: usize) {
    let opposite = 1 - column;
    let below = column + 2;
    let diagonal = opposite + 2;
    let positions = 0b1111_u32;
    if *moved & positions != 0
        || !can_liquid_displace(cells[column], cells[below])
        || !is_empty_or_gas(cells[opposite])
        || !can_liquid_displace(cells[column], cells[diagonal])
        || cells[below].material_id != cells[diagonal].material_id
    {
        return;
    }

    let dense = cells[column];
    let surface = cells[opposite];
    let direct_light = cells[below];
    let reservoir_light = cells[diagonal];
    // Rotate the complete block so the dense Cell descends vertically while
    // the directly displaced liquid moves sideways and the reservoir Cell
    // rises into the adjacent surface vacancy.
    cells[column] = surface;
    cells[opposite] = reservoir_light;
    cells[below] = dense;
    cells[diagonal] = direct_light;
    *moved |= positions;
}

fn try_vertical(cells: &mut [Cell; 4], moved: &mut u32, column: usize) {
    let below = column + 2;
    if can_fall(cells[column], cells[below]) {
        try_swap_cells(cells, moved, column, below);
    } else if can_rise(cells[below], cells[column]) {
        try_swap_cells(cells, moved, below, column);
    }
}

fn try_packed_liquid_diagonal_exchange(
    cells: &mut [Cell; 4],
    moved: &mut u32,
    first_column: usize,
) {
    // A full liquid block has no vacancy through which to circulate. Select
    // the first legal crossed inversion in the existing randomized diagonal
    // order, then stop so a flat 2×2 interface cannot transpose wholesale.
    if !is_liquid(cells[0]) || !is_liquid(cells[1]) || !is_liquid(cells[2]) || !is_liquid(cells[3])
    {
        return;
    }

    let first_diagonal = (1 - first_column) + 2;
    if can_liquid_displace(cells[first_column], cells[first_diagonal])
        && try_swap_cells(cells, moved, first_column, first_diagonal)
    {
        return;
    }

    let second_column = 1 - first_column;
    let second_diagonal = first_column + 2;
    if can_liquid_displace(cells[second_column], cells[second_diagonal]) {
        try_swap_cells(cells, moved, second_column, second_diagonal);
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
        || (source.behavior == MaterialBehavior::Powder as u32
            && destination.behavior == MaterialBehavior::Liquid as u32
            && source.density > destination.density)
}

fn can_liquid_displace(source: Cell, destination: Cell) -> bool {
    let source = metadata_for_cell(source);
    let destination = metadata_for_cell(destination);
    source.behavior == MaterialBehavior::Liquid as u32
        && destination.behavior == MaterialBehavior::Liquid as u32
        && source.density > destination.density
}

fn is_liquid(cell: Cell) -> bool {
    metadata_for_cell(cell).behavior == MaterialBehavior::Liquid as u32
}

fn is_empty_or_gas(cell: Cell) -> bool {
    let behavior = metadata_for_cell(cell).behavior;
    behavior == MaterialBehavior::Empty as u32 || behavior == MaterialBehavior::Gas as u32
}

fn can_rise(source: Cell, destination: Cell) -> bool {
    let source = metadata_for_cell(source);
    let destination = metadata_for_cell(destination);
    source.behavior == MaterialBehavior::Gas as u32
        && (destination.behavior == MaterialBehavior::Empty as u32
            || ((destination.behavior == MaterialBehavior::Powder as u32
                || destination.behavior == MaterialBehavior::Liquid as u32
                || destination.behavior == MaterialBehavior::Gas as u32)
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

fn try_swap_cells(cells: &mut [Cell; 4], moved: &mut u32, left: usize, right: usize) -> bool {
    let positions = (1_u32 << left) | (1_u32 << right);
    if *moved & positions == 0 {
        swap_cells(cells, left, right);
        *moved |= positions;
        true
    } else {
        false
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
/// Compile-time thermal-properties ABI size.
pub const THERMAL_PROPERTIES_BYTES: usize = core::mem::size_of::<ThermalProperties>();
/// Compile-time thermal-diagnostics ABI size.
pub const THERMAL_DIAGNOSTICS_BYTES: usize = core::mem::size_of::<ThermalDiagnostics>();
/// Compile-time thermal-pair-result ABI size.
pub const THERMAL_PAIR_RESULT_BYTES: usize = core::mem::size_of::<ThermalPairResult>();
/// Compile-time thermal-evaluation ABI size.
pub const THERMAL_EVALUATION_BYTES: usize = core::mem::size_of::<ThermalEvaluation>();

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_sizes_are_stable() {
        assert_eq!(CELL_BYTES, 16);
        assert_eq!(AIR_CELL_BYTES, 16);
        assert_eq!(MATERIAL_METADATA_BYTES, 16);
        assert_eq!(DEBUG_COUNTERS_BYTES, 60);
        assert_eq!(THERMAL_PROPERTIES_BYTES, 16);
        assert_eq!(THERMAL_DIAGNOSTICS_BYTES, 32);
        assert_eq!(THERMAL_PAIR_RESULT_BYTES, 32);
        assert_eq!(THERMAL_EVALUATION_BYTES, 20);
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
        assert_eq!(core::mem::offset_of!(ThermalProperties, heat_capacity), 0);
        assert_eq!(core::mem::offset_of!(ThermalProperties, conductivity), 4);
        assert_eq!(
            core::mem::offset_of!(ThermalProperties, default_temperature),
            8
        );
        assert_eq!(
            core::mem::offset_of!(ThermalProperties, default_lifetime),
            12
        );
        assert_eq!(
            core::mem::offset_of!(ThermalDiagnostics, repaired_or_clamped),
            0
        );
        assert_eq!(
            core::mem::offset_of!(ThermalDiagnostics, phase_transitions),
            4
        );
        assert_eq!(core::mem::offset_of!(ThermalDiagnostics, ignitions), 8);
        assert_eq!(
            core::mem::offset_of!(ThermalDiagnostics, extinguishments),
            12
        );
        assert_eq!(core::mem::offset_of!(ThermalDiagnostics, burnouts), 16);
        assert_eq!(core::mem::offset_of!(ThermalDiagnostics, burning_cells), 20);
        assert_eq!(core::mem::offset_of!(ThermalDiagnostics, hot_cells), 24);
        assert_eq!(core::mem::offset_of!(ThermalDiagnostics, cold_cells), 28);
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
    fn phase_six_metadata_palette_and_spark_fallback_are_exact() {
        let expected = [
            (MaterialBehavior::Empty, 0, 0, 0xFF14_0F0C),
            (MaterialBehavior::Solid, 255, 0, 0xFF5C_524C),
            (MaterialBehavior::Powder, 180, 0, 0xFF5A_B1D2),
            (MaterialBehavior::Solid, 220, 0, 0xFF70_6A64),
            (MaterialBehavior::Solid, 240, 0, 0xFFB4_A591),
            (MaterialBehavior::Liquid, 100, 256, 0xFFDC_732D),
            (MaterialBehavior::Liquid, 80, 96, 0xFF23_7DB9),
            (MaterialBehavior::Gas, 10, 160, 0xBE8C_827D),
            (MaterialBehavior::Gas, 4, 224, 0xBEE9_E1D7),
            (MaterialBehavior::Gas, 1, 224, 0xFF14_5AFF),
            (MaterialBehavior::Solid, 180, 0, 0xFF2D_5C91),
            (MaterialBehavior::Solid, 115, 0, 0xFFF5_CDA0),
            (MaterialBehavior::Liquid, 210, 24, 0xFF0C_41EB),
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
        assert!(material_metadata(MaterialId::Spark).is_none());
        assert_eq!(
            material_metadata_or_inert(MaterialId::Spark as u32).color_rgba8,
            0xFFFF_00FF
        );
        assert_eq!(material_metadata_or_inert(u32::MAX).behavior, u32::MAX);
    }

    #[test]
    fn thermal_properties_and_fresh_cells_are_exact() {
        let expected = [
            (0.0, 0.0, 0.0, 0),
            (4.0, 0.05, 0.0, 0),
            (0.8, 0.10, 0.0, 0),
            (1.0, 0.20, 0.0, 0),
            (0.5, 0.50, 0.0, 0),
            (4.0, 0.30, 0.0, 0),
            (2.0, 0.10, 0.0, 0),
            (1.0, 0.08, 200.0, SMOKE_LIFETIME),
            (2.0, 0.12, 100.0, 0),
            (1.5, 0.35, 780.0, FIRE_LIFETIME),
            (1.5, 0.25, 0.0, 0),
            (2.0, 0.25, -40.0, 0),
            (2.0, 0.30, 1180.0, 0),
            (0.0, 0.0, 0.0, 0),
        ];
        for material_id in 0..MATERIAL_ID_COUNT as u32 {
            let properties = thermal_properties_or_inert(material_id);
            let (capacity, conductivity, temperature, lifetime) = expected[material_id as usize];
            assert_eq!(properties.heat_capacity, capacity);
            assert_eq!(properties.conductivity, conductivity);
            assert_eq!(properties.default_temperature, temperature);
            assert_eq!(properties.default_lifetime, lifetime);

            let cell = default_cell_for_material_id(material_id);
            assert_eq!(cell.material_id, material_id);
            assert_eq!(cell.temperature, temperature);
            assert_eq!(cell.flags_lifetime & THERMAL_LIFETIME_MASK, lifetime);
            assert_eq!(cell.aux, 0);
            let should_initialize =
                (MaterialId::Smoke as u32..=MaterialId::Lava as u32).contains(&material_id);
            assert_eq!(
                cell.flags_lifetime & THERMAL_INITIALIZED != 0,
                should_initialize
            );
        }
        assert_eq!(
            default_cell_for_material_id(99),
            Cell {
                material_id: 99,
                ..Cell::default()
            }
        );
    }

    #[test]
    fn density_ordering_moves_lighter_gases_upward() {
        let wall = Cell::with_material(MaterialId::Wall);
        for (upper, lower) in [
            (MaterialId::Smoke, MaterialId::Steam),
            (MaterialId::Smoke, MaterialId::Fire),
            (MaterialId::Steam, MaterialId::Fire),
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
        let ordered = [
            Cell::with_material(MaterialId::Fire),
            wall,
            Cell::with_material(MaterialId::Steam),
            wall,
        ];
        assert_eq!(update_matter_block(ordered, 0), ordered);
    }

    #[test]
    fn thermal_pair_known_answers_reversal_and_uniformity_are_exact() {
        let metal_hot = temperature_cell(MaterialId::Metal, 100.0);
        let metal_cold = temperature_cell(MaterialId::Metal, 0.0);
        let metal = update_thermal_pair(metal_hot, metal_cold);
        assert_eq!(metal.first.temperature, 75.0);
        assert_eq!(metal.second.temperature, 25.0);

        let water = temperature_cell(MaterialId::Water, 0.0);
        let lava = temperature_cell(MaterialId::Lava, 1180.0);
        let quenched = update_thermal_pair(water, lava);
        assert_close(quenched.first.temperature, 118.0, 0.000_1);
        assert_close(quenched.second.temperature, 944.0, 0.000_1);
        let reversed = update_thermal_pair(lava, water);
        assert_eq!(
            quenched.first.temperature.to_bits(),
            reversed.second.temperature.to_bits()
        );
        assert_eq!(
            quenched.second.temperature.to_bits(),
            reversed.first.temperature.to_bits()
        );

        let uniform = update_thermal_pair(
            temperature_cell(MaterialId::Metal, 123.5),
            temperature_cell(MaterialId::Wood, 123.5),
        );
        assert_eq!(uniform.first.temperature, 123.5);
        assert_eq!(uniform.second.temperature, 123.5);

        let stone = update_thermal_pair(
            temperature_cell(MaterialId::Stone, 100.0),
            temperature_cell(MaterialId::Stone, 0.0),
        );
        let wood = update_thermal_pair(
            temperature_cell(MaterialId::Wood, 100.0),
            temperature_cell(MaterialId::Wood, 0.0),
        );
        assert_eq!(stone.second.temperature, 10.0);
        assert_eq!(wood.second.temperature, 12.5);
        assert!(metal.second.temperature > wood.second.temperature);
        assert!(wood.second.temperature > stone.second.temperature);
    }

    #[test]
    fn thermal_pair_properties_preserve_payload_bounds_and_weighted_energy() {
        let temperatures = [-200.0, -40.0, 0.0, 80.0, 700.0, 2000.0];
        for first_id in 1..=MaterialId::Lava as u32 {
            for second_id in 1..=MaterialId::Lava as u32 {
                let first_properties = thermal_properties_or_inert(first_id);
                let second_properties = thermal_properties_or_inert(second_id);
                for &first_temperature in &temperatures {
                    for &second_temperature in &temperatures {
                        let first = Cell {
                            material_id: first_id,
                            flags_lifetime: 0x1555_002A,
                            temperature: first_temperature,
                            aux: 0xA5A5_0001,
                        };
                        let second = Cell {
                            material_id: second_id,
                            flags_lifetime: 0x0AAA_0011,
                            temperature: second_temperature,
                            aux: 0x5A5A_0002,
                        };
                        let updated = update_thermal_pair(first, second);
                        assert_eq!(updated.first.material_id, first.material_id);
                        assert_eq!(updated.first.flags_lifetime, first.flags_lifetime);
                        assert_eq!(updated.first.aux, first.aux);
                        assert_eq!(updated.second.material_id, second.material_id);
                        assert_eq!(updated.second.flags_lifetime, second.flags_lifetime);
                        assert_eq!(updated.second.aux, second.aux);
                        assert!(updated.first.temperature.is_finite());
                        assert!(updated.second.temperature.is_finite());
                        assert!(
                            (THERMAL_MIN_TEMPERATURE..=THERMAL_MAX_TEMPERATURE)
                                .contains(&updated.first.temperature)
                        );
                        assert!(
                            (THERMAL_MIN_TEMPERATURE..=THERMAL_MAX_TEMPERATURE)
                                .contains(&updated.second.temperature)
                        );
                        let reversed = update_thermal_pair(second, first);
                        assert_eq!(
                            updated.first.temperature.to_bits(),
                            reversed.second.temperature.to_bits()
                        );
                        assert_eq!(
                            updated.second.temperature.to_bits(),
                            reversed.first.temperature.to_bits()
                        );

                        let before = first_properties.heat_capacity as f64
                            * first_temperature as f64
                            + second_properties.heat_capacity as f64 * second_temperature as f64;
                        let after = first_properties.heat_capacity as f64
                            * updated.first.temperature as f64
                            + second_properties.heat_capacity as f64
                                * updated.second.temperature as f64;
                        let scale = (first_properties.heat_capacity as f64
                            * (first_temperature as f64).abs()
                            + second_properties.heat_capacity as f64
                                * (second_temperature as f64).abs())
                        .max(1.0);
                        let bound = 16.0 * f32::EPSILON as f64 * scale;
                        assert!(
                            (after - before).abs() <= bound,
                            "ids {first_id}/{second_id}, temperatures {first_temperature}/{second_temperature}: before {before}, after {after}, bound {bound}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn thermal_repair_is_finite_bounded_diagnostic_and_payload_safe() {
        let generic = 0x1555_0000 & THERMAL_GENERIC_FLAGS_MASK;
        let first = Cell {
            material_id: MaterialId::Water as u32,
            flags_lifetime: generic | 17,
            temperature: f32::NAN,
            aux: 0xCAFE_BABE,
        };
        let second = Cell {
            material_id: MaterialId::Empty as u32,
            temperature: f32::INFINITY,
            ..Cell::default()
        };
        let repaired = update_thermal_pair(first, second);
        assert_eq!(repaired.first.temperature, 0.0);
        assert_eq!(repaired.second.temperature, THERMAL_MAX_TEMPERATURE);
        assert_ne!(
            repaired.first.flags_lifetime & THERMAL_REPAIRED_OR_CLAMPED,
            0
        );
        assert_ne!(
            repaired.second.flags_lifetime & THERMAL_REPAIRED_OR_CLAMPED,
            0
        );
        assert_eq!(repaired.first.aux, first.aux);

        let evaluated = evaluate_thermal_cell(repaired.first, [Cell::default(); 4], 0);
        assert_ne!(evaluated.events & THERMAL_EVENT_REPAIRED_OR_CLAMPED, 0);
        assert_eq!(
            evaluated.cell.flags_lifetime & THERMAL_GENERIC_FLAGS_MASK,
            generic
        );
        assert_eq!(
            evaluated.cell.flags_lifetime & THERMAL_REPAIRED_OR_CLAMPED,
            0
        );
        assert_eq!(evaluated.cell.aux, first.aux);
    }

    #[test]
    fn inclusive_phase_and_ignition_thresholds_are_hard_coded() {
        let vectors = [
            (
                MaterialId::Water,
                -20.0,
                MaterialId::Ice,
                THERMAL_EVENT_PHASE_TRANSITION,
            ),
            (
                MaterialId::Ice,
                -18.0,
                MaterialId::Water,
                THERMAL_EVENT_PHASE_TRANSITION,
            ),
            (
                MaterialId::Water,
                80.0,
                MaterialId::Steam,
                THERMAL_EVENT_PHASE_TRANSITION,
            ),
            (
                MaterialId::Steam,
                78.0,
                MaterialId::Water,
                THERMAL_EVENT_PHASE_TRANSITION,
            ),
            (
                MaterialId::Stone,
                1080.0,
                MaterialId::Lava,
                THERMAL_EVENT_PHASE_TRANSITION,
            ),
            (
                MaterialId::Lava,
                880.0,
                MaterialId::Stone,
                THERMAL_EVENT_PHASE_TRANSITION,
            ),
            (
                MaterialId::Oil,
                180.0,
                MaterialId::Fire,
                THERMAL_EVENT_IGNITION,
            ),
            (
                MaterialId::Smoke,
                430.0,
                MaterialId::Fire,
                THERMAL_EVENT_IGNITION,
            ),
        ];
        for (source, temperature, target, event) in vectors {
            let result = evaluate_thermal_cell(
                temperature_cell(source, temperature),
                [Cell::default(); 4],
                0,
            );
            assert_eq!(result.cell.material(), Some(target), "{source:?}");
            assert_ne!(result.events & event, 0, "{source:?}");
        }
        let wood = evaluate_thermal_cell(
            temperature_cell(MaterialId::Wood, 280.0),
            [Cell::default(); 4],
            0,
        );
        assert_eq!(wood.cell.material(), Some(MaterialId::Wood));
        assert_ne!(wood.cell.flags_lifetime & THERMAL_BURNING, 0);
        assert_eq!(thermal_lifetime(wood.cell), WOOD_BURN_LIFETIME);
        assert_ne!(wood.events & THERMAL_EVENT_IGNITION, 0);

        for (material, temperature) in [
            (MaterialId::Water, -19.999),
            (MaterialId::Ice, -18.001),
            (MaterialId::Water, 79.999),
            (MaterialId::Steam, 78.001),
            (MaterialId::Stone, 1079.999),
            (MaterialId::Lava, 880.001),
            (MaterialId::Oil, 179.999),
            (MaterialId::Smoke, 429.999),
            (MaterialId::Wood, 279.999),
        ] {
            let result = evaluate_thermal_cell(
                temperature_cell(material, temperature),
                [Cell::default(); 4],
                0,
            );
            assert_eq!(result.cell.material(), Some(material), "{material:?}");
            assert_eq!(
                result.events & (THERMAL_EVENT_PHASE_TRANSITION | THERMAL_EVENT_IGNITION),
                0,
                "{material:?}"
            );
        }
    }

    #[test]
    fn initialization_installs_defaults_preserves_opaque_payload_and_stops() {
        let generic = 0x1555_0000 & THERMAL_GENERIC_FLAGS_MASK;
        let lava = Cell {
            material_id: MaterialId::Lava as u32,
            flags_lifetime: generic | THERMAL_BURNING | 99,
            temperature: -100.0,
            aux: 0xDEAD_BEEF,
        };
        let water = Cell::with_material(MaterialId::Water);
        let initialized = evaluate_thermal_cell(lava, [water; 4], THERMAL_NEIGHBOR_ALL);
        assert_eq!(initialized.events, 0);
        assert_eq!(initialized.cell.material(), Some(MaterialId::Lava));
        assert_eq!(initialized.cell.temperature, 1180.0);
        assert_eq!(
            initialized.cell.flags_lifetime,
            generic | THERMAL_INITIALIZED
        );
        assert_eq!(initialized.cell.aux, lava.aux);

        let next = evaluate_thermal_cell(initialized.cell, [water; 4], THERMAL_NEIGHBOR_ALL);
        assert_eq!(next.cell.material(), Some(MaterialId::Stone));
        assert_ne!(next.events & THERMAL_EVENT_PHASE_TRANSITION, 0);
    }

    #[test]
    fn contact_reactions_lifecycles_and_neighbor_mask_are_bounded() {
        let fire = Cell::with_material(MaterialId::Fire);
        let lava = Cell::with_material(MaterialId::Lava);
        let water = Cell::with_material(MaterialId::Water);
        let ice = Cell::with_material(MaterialId::Ice);
        let empty = Cell::default();

        let oil = evaluate_thermal_cell(
            temperature_cell(MaterialId::Oil, 60.0),
            [fire, empty, empty, empty],
            THERMAL_NEIGHBOR_NORTH,
        );
        assert_eq!(oil.cell.material(), Some(MaterialId::Fire));
        assert_eq!(thermal_lifetime(oil.cell), OIL_FIRE_LIFETIME);
        assert_ne!(oil.events & THERMAL_EVENT_IGNITION, 0);
        let masked = evaluate_thermal_cell(
            temperature_cell(MaterialId::Oil, 60.0),
            [fire, empty, empty, empty],
            0,
        );
        assert_eq!(masked.cell.material(), Some(MaterialId::Oil));
        let cold_oil = evaluate_thermal_cell(
            temperature_cell(MaterialId::Oil, 59.999),
            [fire, empty, empty, empty],
            THERMAL_NEIGHBOR_NORTH,
        );
        assert_eq!(cold_oil.cell.material(), Some(MaterialId::Oil));

        let wood = evaluate_thermal_cell(
            temperature_cell(MaterialId::Wood, 100.0),
            [lava, empty, empty, empty],
            THERMAL_NEIGHBOR_NORTH,
        );
        assert_ne!(wood.cell.flags_lifetime & THERMAL_BURNING, 0);
        assert_eq!(wood.cell.temperature, 700.0);
        let cold_wood = evaluate_thermal_cell(
            temperature_cell(MaterialId::Wood, 99.999),
            [lava, empty, empty, empty],
            THERMAL_NEIGHBOR_NORTH,
        );
        assert_eq!(cold_wood.cell.flags_lifetime & THERMAL_BURNING, 0);

        for material in [MaterialId::Water, MaterialId::Ice] {
            let flashed = evaluate_thermal_cell(
                temperature_cell(material, -100.0),
                [lava, empty, empty, empty],
                THERMAL_NEIGHBOR_NORTH,
            );
            assert_eq!(flashed.cell.material(), Some(MaterialId::Steam));
            assert_close(
                flashed.cell.temperature,
                100.0 * THERMAL_BATH_FACTOR,
                0.000_1,
            );
        }

        let three_coolants = evaluate_thermal_cell(
            temperature_cell(MaterialId::Lava, 1000.0),
            [water, ice, water, empty],
            THERMAL_NEIGHBOR_NORTH | THERMAL_NEIGHBOR_EAST | THERMAL_NEIGHBOR_SOUTH,
        );
        assert_eq!(three_coolants.cell.material(), Some(MaterialId::Stone));
        let two_coolants = evaluate_thermal_cell(
            temperature_cell(MaterialId::Lava, 1000.0),
            [water, ice, water, empty],
            THERMAL_NEIGHBOR_NORTH | THERMAL_NEIGHBOR_EAST,
        );
        assert_eq!(two_coolants.cell.material(), Some(MaterialId::Lava));

        let extinguished =
            evaluate_thermal_cell(fire, [water, empty, empty, empty], THERMAL_NEIGHBOR_NORTH);
        assert_eq!(extinguished.cell.material(), Some(MaterialId::Smoke));
        assert_eq!(thermal_lifetime(extinguished.cell), SMOKE_LIFETIME);
        assert_ne!(extinguished.events & THERMAL_EVENT_EXTINGUISHMENT, 0);

        let mut spent_fire = fire;
        spent_fire.flags_lifetime = THERMAL_INITIALIZED | 1;
        let burned_out = evaluate_thermal_cell(spent_fire, [empty; 4], 0);
        assert_eq!(burned_out.cell.material(), Some(MaterialId::Smoke));
        assert_ne!(burned_out.events & THERMAL_EVENT_BURNOUT, 0);

        let mut burning_wood = temperature_cell(MaterialId::Wood, 700.0);
        burning_wood.flags_lifetime = THERMAL_INITIALIZED | THERMAL_BURNING | 1;
        let quenched_wood = evaluate_thermal_cell(
            Cell {
                flags_lifetime: THERMAL_INITIALIZED | THERMAL_BURNING | 10,
                ..burning_wood
            },
            [ice, empty, empty, empty],
            THERMAL_NEIGHBOR_NORTH,
        );
        assert_eq!(quenched_wood.cell.material(), Some(MaterialId::Wood));
        assert_eq!(quenched_wood.cell.flags_lifetime & THERMAL_BURNING, 0);
        assert_ne!(quenched_wood.events & THERMAL_EVENT_EXTINGUISHMENT, 0);
        let wood_flame = evaluate_thermal_cell(burning_wood, [empty; 4], 0);
        assert_eq!(wood_flame.cell.material(), Some(MaterialId::Fire));
        assert_eq!(thermal_lifetime(wood_flame.cell), WOOD_FIRE_LIFETIME);
        assert_ne!(wood_flame.events & THERMAL_EVENT_BURNOUT, 0);

        let mut smoke = Cell::with_material(MaterialId::Smoke);
        smoke.flags_lifetime = THERMAL_INITIALIZED | 1;
        smoke.aux = 7;
        let gone = evaluate_thermal_cell(smoke, [empty; 4], 0);
        assert_eq!(gone.cell, Cell::default());
        assert_ne!(gone.events & THERMAL_EVENT_BURNOUT, 0);
    }

    #[test]
    fn proposals_do_not_create_same_tick_contact_cascades() {
        let empty = Cell::default();
        let original_oil = temperature_cell(MaterialId::Oil, 60.0);
        let fire = Cell::with_material(MaterialId::Fire);
        let oil_proposal = evaluate_thermal_cell(
            original_oil,
            [fire, empty, empty, empty],
            THERMAL_NEIGHBOR_NORTH,
        );
        assert_eq!(oil_proposal.cell.material(), Some(MaterialId::Fire));

        let wood = evaluate_thermal_cell(
            temperature_cell(MaterialId::Wood, 100.0),
            [original_oil, empty, empty, empty],
            THERMAL_NEIGHBOR_NORTH,
        );
        assert_eq!(wood.cell.material(), Some(MaterialId::Wood));
        assert_eq!(wood.cell.flags_lifetime & THERMAL_BURNING, 0);
    }

    #[test]
    fn lifecycle_owned_bits_change_but_generic_flags_and_aux_survive() {
        let generic = 0x1555_0000 & THERMAL_GENERIC_FLAGS_MASK;
        let oil = Cell {
            material_id: MaterialId::Oil as u32,
            flags_lifetime: generic | THERMAL_INITIALIZED | THERMAL_BURNING | 0xBEEF,
            temperature: 180.0,
            aux: 0xCAFE_BABE,
        };
        let result = evaluate_thermal_cell(oil, [Cell::default(); 4], 0);
        assert_eq!(result.cell.material(), Some(MaterialId::Fire));
        assert_eq!(
            result.cell.flags_lifetime & THERMAL_GENERIC_FLAGS_MASK,
            generic
        );
        assert_eq!(
            result.cell.flags_lifetime & THERMAL_LIFETIME_MASK,
            OIL_FIRE_LIFETIME
        );
        assert_eq!(result.cell.flags_lifetime & THERMAL_BURNING, 0);
        assert_ne!(result.cell.flags_lifetime & THERMAL_INITIALIZED, 0);
        assert_eq!(result.cell.aux, oil.aux);
    }

    #[test]
    fn diagnostic_state_classification_is_explicit() {
        let fire = Cell::with_material(MaterialId::Fire);
        let mut wood = Cell::with_material(MaterialId::Wood);
        wood.flags_lifetime |= THERMAL_BURNING | 5;
        assert!(thermal_cell_is_burning(fire));
        assert!(thermal_cell_is_burning(wood));
        assert!(!thermal_cell_is_burning(Cell::with_material(
            MaterialId::Smoke
        )));
        assert!(thermal_cell_is_hot(temperature_cell(
            MaterialId::Metal,
            100.0
        )));
        assert!(thermal_cell_is_cold(temperature_cell(
            MaterialId::Ice,
            -20.0
        )));
        assert!(!thermal_cell_is_hot(temperature_cell(
            MaterialId::Empty,
            500.0
        )));
        assert!(!thermal_cell_is_cold(Cell {
            material_id: 99,
            temperature: -100.0,
            ..Cell::default()
        }));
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
        let sand_water = update_matter_block(
            [
                Cell::with_material(MaterialId::Sand),
                wall,
                Cell::with_material(MaterialId::Water),
                wall,
            ],
            0,
        );
        assert_eq!(sand_water[0].material(), Some(MaterialId::Water));
        assert_eq!(sand_water[2].material(), Some(MaterialId::Sand));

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
    fn liquid_circulation_diagonal_and_blocked_vectors_are_exact() {
        let dense = tagged_cell(MaterialId::Water, 1);
        let surface = tagged_cell(MaterialId::Empty, 2);
        let direct_light = tagged_cell(MaterialId::Oil, 3);
        let reservoir_light = tagged_cell(MaterialId::Oil, 4);
        assert_eq!(
            update_matter_block([dense, surface, direct_light, reservoir_light], 0),
            [surface, reservoir_light, dense, direct_light]
        );

        let gas_surface = tagged_cell(MaterialId::Smoke, 5);
        let mirrored_dense = tagged_cell(MaterialId::Water, 6);
        let mirrored_reservoir = tagged_cell(MaterialId::Oil, 7);
        let mirrored_direct = tagged_cell(MaterialId::Oil, 8);
        assert_eq!(
            update_matter_block(
                [
                    gas_surface,
                    mirrored_dense,
                    mirrored_reservoir,
                    mirrored_direct,
                ],
                0,
            ),
            [
                mirrored_reservoir,
                gas_surface,
                mirrored_direct,
                mirrored_dense,
            ]
        );

        let free_dense = tagged_cell(MaterialId::Water, 9);
        let upper_empty = tagged_cell(MaterialId::Empty, 10);
        let blocked_light = tagged_cell(MaterialId::Oil, 11);
        let lower_empty = tagged_cell(MaterialId::Empty, 12);
        assert_eq!(
            update_matter_block([free_dense, upper_empty, blocked_light, lower_empty], 0),
            [lower_empty, upper_empty, blocked_light, free_dense]
        );

        let packed = [
            tagged_cell(MaterialId::Water, 13),
            tagged_cell(MaterialId::Water, 14),
            tagged_cell(MaterialId::Oil, 15),
            tagged_cell(MaterialId::Oil, 16),
        ];
        assert_eq!(
            update_matter_block(packed, 0),
            [packed[3], packed[1], packed[2], packed[0]]
        );
        assert_eq!(
            update_matter_block(packed, 2),
            [packed[0], packed[2], packed[1], packed[3]]
        );

        let stable = [
            tagged_cell(MaterialId::Oil, 17),
            tagged_cell(MaterialId::Oil, 18),
            tagged_cell(MaterialId::Water, 19),
            tagged_cell(MaterialId::Water, 20),
        ];
        let wall = tagged_cell(MaterialId::Wall, 21);
        let shaft = [
            tagged_cell(MaterialId::Water, 22),
            wall,
            tagged_cell(MaterialId::Oil, 23),
            wall,
        ];
        let partial = [
            tagged_cell(MaterialId::Water, 24),
            wall,
            tagged_cell(MaterialId::Oil, 25),
            tagged_cell(MaterialId::Oil, 26),
        ];
        let unlike_reservoir = [
            tagged_cell(MaterialId::Lava, 27),
            tagged_cell(MaterialId::Empty, 28),
            tagged_cell(MaterialId::Water, 29),
            tagged_cell(MaterialId::Oil, 30),
        ];
        let mut unlike_after = unlike_reservoir;
        let mut unlike_moved = 0;
        try_liquid_circulation(&mut unlike_after, &mut unlike_moved, 0);
        assert_eq!(unlike_after, unlike_reservoir);
        assert_eq!(unlike_moved, 0);
        for random in [0, 1, 2, 3, 4, 7, 0x1234_5678, u32::MAX] {
            assert_eq!(update_matter_block(stable, random), stable);
            assert_eq!(update_matter_block(shaft, random), shaft);
            assert_eq!(update_matter_block(partial, random), partial);
        }
    }

    #[test]
    fn every_material_block_conserves_payloads_solids_and_vertical_potential() {
        let material_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 99];
        let random_words = [0, 1, 2, 4, 0x1234_5678, u32::MAX];
        for encoded in 0..material_ids.len().pow(4) {
            let mut value = encoded;
            let mut block = [Cell::default(); 4];
            for (position, cell) in block.iter_mut().enumerate() {
                let id = material_ids[value % material_ids.len()];
                value /= material_ids.len();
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
                    assert_eq!(updated.iter().filter(|&&cell| cell == original).count(), 1);
                }
                for position in 0..4 {
                    let behavior = metadata_for_cell(block[position]).behavior;
                    if behavior == MaterialBehavior::Solid as u32 || behavior == u32::MAX {
                        assert_eq!(updated[position], block[position]);
                    }
                }

                for column in 0..2 {
                    let below = column + 2;
                    let vertically_transposed = is_liquid(block[column])
                        && is_liquid(block[below])
                        && updated[column] == block[below]
                        && updated[below] == block[column];
                    assert!(!vertically_transposed);
                }

                if is_liquid(block[0])
                    && is_liquid(block[1])
                    && is_liquid(block[2])
                    && is_liquid(block[3])
                {
                    assert!(
                        updated
                            .iter()
                            .zip(block)
                            .filter(|&(current, original)| *current != original)
                            .count()
                            <= 2
                    );
                }

                let has_powder = block.iter().any(|&cell| {
                    metadata_for_cell(cell).behavior == MaterialBehavior::Powder as u32
                });
                if !has_powder {
                    assert!(
                        liquid_density_weighted_vertical_moment(updated)
                            <= liquid_density_weighted_vertical_moment(block)
                    );
                }
            }
        }
    }

    fn tagged_cell(material: MaterialId, tag: u32) -> Cell {
        Cell {
            material_id: material as u32,
            flags_lifetime: 0x1000_0000 | tag,
            temperature: tag as f32 + 0.25,
            aux: 0xA500_0000 | tag,
        }
    }

    fn liquid_density_weighted_vertical_moment(cells: [Cell; 4]) -> u32 {
        // Use upward coordinate one for the top row and zero for the bottom;
        // falling denser liquid must therefore never increase this potential.
        let mut moment = 0;
        for cell in [cells[0], cells[1]] {
            let metadata = metadata_for_cell(cell);
            if metadata.behavior == MaterialBehavior::Liquid as u32 {
                moment += metadata.density;
            }
        }
        moment
    }

    fn temperature_cell(material: MaterialId, temperature: f32) -> Cell {
        Cell {
            temperature,
            ..Cell::with_material(material)
        }
    }

    fn assert_close(actual: f32, expected: f32, tolerance: f32) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual {actual}, expected {expected}, tolerance {tolerance}"
        );
    }
}
