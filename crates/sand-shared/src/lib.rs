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

/// Number of fine simulation cells represented by one coarse air-field axis.
pub const AIR_SCALE: u32 = 4;
/// Fine-grid activity tile extent in Cells per axis.
pub const ACTIVITY_TILE_SIZE: u32 = 16;
/// Number of matter/heat workgroup lanes per activity-tile axis.
pub const ACTIVITY_TILE_LANES: u32 = ACTIVITY_TILE_SIZE / 2;
/// Sentinel returned by invalid activity-coordinate mappings.
pub const ACTIVITY_INVALID_COORDINATE: u32 = u32::MAX;
/// Minimum finite pressure accepted by the air solver.
pub const AIR_PRESSURE_MIN: f32 = -32.0;
/// Maximum finite pressure accepted by the air solver.
pub const AIR_PRESSURE_MAX: f32 = 32.0;
/// Minimum finite velocity component accepted by the air solver.
pub const AIR_VELOCITY_MIN: f32 = -4.0;
/// Maximum finite velocity component accepted by the air solver.
pub const AIR_VELOCITY_MAX: f32 = 4.0;
/// Minimum finite ambient temperature accepted by the air solver.
pub const AIR_AMBIENT_TEMPERATURE_MIN: f32 = THERMAL_MIN_TEMPERATURE;
/// Maximum finite ambient temperature accepted by the air solver.
pub const AIR_AMBIENT_TEMPERATURE_MAX: f32 = THERMAL_MAX_TEMPERATURE;

/// Per-tick pressure retention used by the split air solver.
pub const AIR_PRESSURE_LOSS: f32 = 255.0 / 256.0;
/// Per-tick velocity retention used by the split air solver.
pub const AIR_VELOCITY_LOSS: f32 = 63.0 / 64.0;
/// Velocity-divergence contribution to pressure.
pub const AIR_DIVERGENCE_TO_PRESSURE: f32 = 1.0 / 4.0;
/// Pressure-gradient contribution to velocity.
pub const AIR_PRESSURE_TO_VELOCITY: f32 = 1.0 / 4.0;
/// Five-point pressure and velocity diffusion coefficient.
pub const AIR_FIELD_DIFFUSION: f32 = 1.0 / 32.0;
/// Five-point ambient-temperature diffusion coefficient.
pub const AIR_AMBIENT_DIFFUSION: f32 = 1.0 / 64.0;
/// Velocity multiplier used to backtrace an air sample.
pub const AIR_BACKTRACE_SCALE: f32 = 1.0 / 8.0;
/// Fraction of the backward-traced sample mixed into transported fields.
pub const AIR_ADVECTION_MIX: f32 = 1.0 / 4.0;
/// Relative heat capacity assigned to one complete coarse air block.
pub const AIR_AMBIENT_HEAT_CAPACITY: f32 = 16.0;
/// Ambient-temperature divisor used for Boussinesq-like buoyancy.
pub const AIR_BUOYANCY_DIVISOR: f32 = 40_000.0;
/// Greatest upward or downward buoyancy acceleration per tick.
pub const AIR_BUOYANCY_MAX: f32 = 0.01;
/// Fraction by which a fan approaches its target velocity per tick.
pub const AIR_FAN_RELAXATION: f32 = 1.0 / 4.0;

/// Obstruction-mask bit denoting a blocked coarse air cell.
pub const AIR_OBSTRUCTION_BLOCKED: u32 = 1;
/// Mask selecting the only defined obstruction bit.
pub const AIR_OBSTRUCTION_MASK: u32 = AIR_OBSTRUCTION_BLOCKED;
/// Bit selecting the north entry in a cardinal air-neighbor array.
pub const AIR_NEIGHBOR_NORTH: u32 = 1 << 0;
/// Bit selecting the east entry in a cardinal air-neighbor array.
pub const AIR_NEIGHBOR_EAST: u32 = 1 << 1;
/// Bit selecting the south entry in a cardinal air-neighbor array.
pub const AIR_NEIGHBOR_SOUTH: u32 = 1 << 2;
/// Bit selecting the west entry in a cardinal air-neighbor array.
pub const AIR_NEIGHBOR_WEST: u32 = 1 << 3;
/// Mask selecting every cardinal air-neighbor entry.
pub const AIR_NEIGHBOR_ALL: u32 = 0xF;

/// `Wall.aux` high-word mask used by the Phase 7 fan encoding.
pub const FAN_AUX_TAG_MASK: u32 = 0xFFFF_0000;
/// Exact `Wall.aux` high-word tag used by the Phase 7 fan encoding.
pub const FAN_AUX_TAG: u32 = 0x464E_0000;
/// Minimum target velocity represented by signed Q3.5 fan components.
pub const FAN_TARGET_MIN: f32 = -4.0;
/// Maximum target velocity represented by signed Q3.5 fan components.
pub const FAN_TARGET_MAX: f32 = 127.0 / 32.0;
/// Reciprocal quantization step for signed Q3.5 fan components.
pub const FAN_TARGET_QUANTIZATION: f32 = 32.0;

/// Material-palette presentation mode.
pub const FIELD_MODE_MATERIAL: u32 = 0;
/// Signed-pressure presentation mode.
pub const FIELD_MODE_PRESSURE: u32 = 1;
/// Velocity and positive-pressure presentation mode.
pub const FIELD_MODE_VELOCITY: u32 = 2;
/// Ambient-temperature presentation mode.
pub const FIELD_MODE_AMBIENT_TEMPERATURE: u32 = 3;
/// Packed RGBA8 override used to display a tagged fan Wall.
pub const FAN_COLOR_RGBA8: u32 = 0xFFFF_C040;

/// Domain separator for wind axis and pair ordering.
pub const AIR_MATTER_AXIS_ORDER_DOMAIN: u32 = 0x243F_6A88;
/// Domain separator for the top horizontal wind pair.
pub const AIR_MATTER_X_TOP_DOMAIN: u32 = 0x85A3_08D3;
/// Domain separator for the bottom horizontal wind pair.
pub const AIR_MATTER_X_BOTTOM_DOMAIN: u32 = 0x1319_8A2E;
/// Domain separator for the left vertical wind pair.
pub const AIR_MATTER_Y_LEFT_DOMAIN: u32 = 0x0370_7344;
/// Domain separator for the right vertical wind pair.
pub const AIR_MATTER_Y_RIGHT_DOMAIN: u32 = 0xA409_3822;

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

/// Checked row-major coarse-air dimensions derived from a fine grid.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable)]
pub struct AirDimensions {
    /// Number of coarse cells along the horizontal axis.
    pub width: u32,
    /// Number of coarse cells along the vertical axis.
    pub height: u32,
    /// Checked row-major element count.
    pub count: u32,
}

/// Checked row-major dimensions of the fine-grid activity tiles.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable)]
pub struct ActivityDimensions {
    /// Number of activity tiles along the horizontal axis.
    pub width: u32,
    /// Number of activity tiles along the vertical axis.
    pub height: u32,
    /// Checked row-major tile count.
    pub count: u32,
}

/// Exact current-tick activity flag written by the classifier.
///
/// This is intentionally distinct from [`ActivityMask`] so rust-gpu never
/// exposes read-only and writable runtime arrays of the same aggregate type in
/// the halo entry point.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable)]
pub struct ActivitySeed {
    /// Zero for sleeping and one for a changing tile.
    pub value: u32,
}

impl ActivitySeed {
    /// Canonical sleeping value.
    pub const INACTIVE: Self = Self { value: 0 };
    /// Canonical changing value.
    pub const ACTIVE: Self = Self { value: 1 };

    /// Reports whether this flag requests work.
    pub const fn is_active(self) -> bool {
        self.value != 0
    }
}

/// One-tile-halo activity flag consumed by compaction.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable)]
pub struct ActivityMask {
    /// Bitwise OR of the in-bounds 3x3 seed neighborhood.
    pub value: u32,
}

impl ActivityMask {
    /// Canonical sleeping value.
    pub const INACTIVE: Self = Self { value: 0 };

    /// Reports whether this flag requests work.
    pub const fn is_active(self) -> bool {
        self.value != 0
    }
}

/// One row-major tile index in the bounded compact dispatch list.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable)]
pub struct CompactTile {
    /// Row-major index into [`ActivityDimensions`].
    pub tile_index: u32,
}

/// Vulkan-compatible indirect compute-dispatch command.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Pod, Zeroable)]
pub struct IndirectDispatch {
    /// Workgroup count along x; compaction atomically increments this field.
    pub group_count_x: u32,
    /// Workgroup count along y, always one for fine-tile passes.
    pub group_count_y: u32,
    /// Workgroup count along z, always one for fine-tile passes.
    pub group_count_z: u32,
}

impl IndirectDispatch {
    /// Exact command written before every activity compaction pass.
    pub const RESET: Self = Self {
        group_count_x: 0,
        group_count_y: 1,
        group_count_z: 1,
    };
}

/// Returns the coarse extent needed to cover one fine-grid axis.
#[allow(clippy::manual_is_multiple_of)] // The pinned rust-gpu alpha lowers `%`, not this method.
pub const fn air_extent(grid_extent: u32) -> u32 {
    grid_extent / AIR_SCALE + if grid_extent % AIR_SCALE == 0 { 0 } else { 1 }
}

/// Derives nonzero coarse dimensions and checks their row-major count.
///
/// Empty fine grids and dimensions whose coarse product exceeds `u32` return
/// `None` rather than producing an allocation or indexing size.
pub const fn checked_air_dimensions(grid_width: u32, grid_height: u32) -> Option<AirDimensions> {
    if grid_width == 0 || grid_height == 0 {
        return None;
    }
    let width = air_extent(grid_width);
    let height = air_extent(grid_height);
    match width.checked_mul(height) {
        Some(count) => Some(AirDimensions {
            width,
            height,
            count,
        }),
        None => None,
    }
}

/// Returns the activity-tile extent needed to cover one fine-grid axis.
#[allow(clippy::manual_is_multiple_of)] // The pinned rust-gpu alpha lowers `%`, not this method.
pub const fn activity_extent(grid_extent: u32) -> u32 {
    grid_extent / ACTIVITY_TILE_SIZE
        + if grid_extent % ACTIVITY_TILE_SIZE == 0 {
            0
        } else {
            1
        }
}

/// Derives nonzero activity dimensions and checks their row-major count.
///
/// Empty fine grids and dimensions whose tile product exceeds `u32` return
/// `None`. Allocation byte sizes and device dispatch limits remain additional
/// engine-side checks because they depend on the selected Vulkan device.
pub const fn checked_activity_dimensions(
    grid_width: u32,
    grid_height: u32,
) -> Option<ActivityDimensions> {
    if grid_width == 0 || grid_height == 0 {
        return None;
    }
    let width = activity_extent(grid_width);
    let height = activity_extent(grid_height);
    match width.checked_mul(height) {
        Some(count) => Some(ActivityDimensions {
            width,
            height,
            count,
        }),
        None => None,
    }
}

/// Maps one local 8x8 lane and matter partition to its canonical 2x2 origin.
///
/// `lane_x` and `lane_y` must be below [`ACTIVITY_TILE_LANES`], and
/// `partition` must be in `0..4`. Invalid inputs return two
/// [`ACTIVITY_INVALID_COORDINATE`] values. Valid mappings use global parity;
/// odd partitions may therefore own primitives that cross a tile boundary.
pub const fn activity_matter_origin(
    tile_x: u32,
    tile_y: u32,
    lane_x: u32,
    lane_y: u32,
    partition: u32,
) -> [u32; 2] {
    if lane_x >= ACTIVITY_TILE_LANES
        || lane_y >= ACTIVITY_TILE_LANES
        || partition >= 4
        || tile_x > u32::MAX / ACTIVITY_TILE_SIZE
        || tile_y > u32::MAX / ACTIVITY_TILE_SIZE
    {
        return [ACTIVITY_INVALID_COORDINATE; 2];
    }
    let base_x = tile_x * ACTIVITY_TILE_SIZE;
    let base_y = tile_y * ACTIVITY_TILE_SIZE;
    let offset_x = lane_x * 2 + (partition & 1);
    let offset_y = lane_y * 2 + ((partition >> 1) & 1);
    if base_x > u32::MAX - offset_x || base_y > u32::MAX - offset_y {
        [ACTIVITY_INVALID_COORDINATE; 2]
    } else {
        [base_x + offset_x, base_y + offset_y]
    }
}

/// Maps one local lane, heat color, and half to a canonical cardinal pair.
///
/// Partitions zero/one are horizontal even/odd colors and two/three are
/// vertical even/odd colors. `half` selects the first or second eight-row or
/// eight-column half of the tile. Invalid inputs, including an endpoint that
/// overflows `u32`, return four [`ACTIVITY_INVALID_COORDINATE`] values.
pub const fn activity_heat_pair(
    tile_x: u32,
    tile_y: u32,
    lane_x: u32,
    lane_y: u32,
    partition: u32,
    half: u32,
) -> [u32; 4] {
    if lane_x >= ACTIVITY_TILE_LANES
        || lane_y >= ACTIVITY_TILE_LANES
        || partition >= 4
        || half >= 2
        || tile_x > u32::MAX / ACTIVITY_TILE_SIZE
        || tile_y > u32::MAX / ACTIVITY_TILE_SIZE
    {
        return [ACTIVITY_INVALID_COORDINATE; 4];
    }
    let base_x = tile_x * ACTIVITY_TILE_SIZE;
    let base_y = tile_y * ACTIVITY_TILE_SIZE;
    let parity = partition & 1;
    let (offset_x, offset_y, delta_x, delta_y) = if partition < 2 {
        (lane_x * 2 + parity, lane_y + 8 * half, 1, 0)
    } else {
        (lane_x + 8 * half, lane_y * 2 + parity, 0, 1)
    };
    if base_x > u32::MAX - offset_x || base_y > u32::MAX - offset_y {
        return [ACTIVITY_INVALID_COORDINATE; 4];
    }
    let first_x = base_x + offset_x;
    let first_y = base_y + offset_y;
    if first_x > u32::MAX - delta_x || first_y > u32::MAX - delta_y {
        [ACTIVITY_INVALID_COORDINATE; 4]
    } else {
        [first_x, first_y, first_x + delta_x, first_y + delta_y]
    }
}

/// Reports whether one dense matter primitive changes any complete Cell bit.
///
/// `top_left_index` is the canonical global row-major 2x2 origin and is used
/// directly by the scheduling-independent counter-random stream.
pub fn activity_matter_block_changes(
    cells: [Cell; 4],
    air: AirCell,
    top_left_index: u32,
    tick: u32,
    partition: u32,
    seed: u32,
) -> bool {
    let random = counter_random(top_left_index, tick, partition, seed);
    let updated = update_matter_block_with_air(cells, random, air);
    !cell_bits_equal(cells[0], updated[0])
        || !cell_bits_equal(cells[1], updated[1])
        || !cell_bits_equal(cells[2], updated[2])
        || !cell_bits_equal(cells[3], updated[3])
}

/// Reports whether one dense thermal pair changes any complete Cell bit.
///
/// This deliberately compares temperatures through `f32::to_bits`, so a
/// signed-zero change and every repair marker are visible to the scheduler.
pub fn activity_thermal_pair_changes(first: Cell, second: Cell) -> bool {
    let updated = update_thermal_pair(first, second);
    !cell_bits_equal(first, updated.first) || !cell_bits_equal(second, updated.second)
}

/// Classifies one 16x16 tile against the exact current tick-start snapshot.
///
/// All four matter partitions sample their canonical global origin, random
/// counters, and coarse A cell at `((origin_x + 1) / 4, (origin_y + 1) / 4)`.
/// All four heat colors and both halves use their canonical global pairs.
/// Out-of-bounds or unavailable buffer elements are skipped exactly like the
/// dense shaders. Every primitive is probed against the unchanged input slice;
/// a first-difference argument then makes an inactive result exact.
#[allow(clippy::too_many_arguments)]
pub fn activity_tile_seed(
    cells: &[Cell],
    air: &[AirCell],
    grid_width: u32,
    grid_height: u32,
    tile_x: u32,
    tile_y: u32,
    tick: u32,
    seed: u32,
) -> ActivitySeed {
    let tile_width = activity_extent(grid_width);
    let tile_height = activity_extent(grid_height);
    if grid_width == 0 || grid_height == 0 || tile_x >= tile_width || tile_y >= tile_height {
        return ActivitySeed::INACTIVE;
    }

    let mut partition = 0_u32;
    while partition < 4 {
        let mut lane_y = 0_u32;
        while lane_y < ACTIVITY_TILE_LANES {
            let mut lane_x = 0_u32;
            while lane_x < ACTIVITY_TILE_LANES {
                let origin = activity_matter_origin(tile_x, tile_y, lane_x, lane_y, partition);
                let indices = activity_matter_indices(
                    origin[0],
                    origin[1],
                    grid_width,
                    grid_height,
                    cells.len(),
                );
                if indices[0] != ACTIVITY_INVALID_COORDINATE {
                    let block = [
                        cells[indices[0] as usize],
                        cells[indices[1] as usize],
                        cells[indices[2] as usize],
                        cells[indices[3] as usize],
                    ];
                    let air_width = air_extent(grid_width);
                    let air_x = (origin[0] + 1) / AIR_SCALE;
                    let air_y = (origin[1] + 1) / AIR_SCALE;
                    let air_index = activity_buffer_index(
                        air_x,
                        air_y,
                        air_width,
                        air_extent(grid_height),
                        air.len(),
                    );
                    let local_air = if air_index == ACTIVITY_INVALID_COORDINATE {
                        AirCell::default()
                    } else {
                        air[air_index as usize]
                    };
                    if activity_matter_block_changes(
                        block, local_air, indices[0], tick, partition, seed,
                    ) {
                        return ActivitySeed::ACTIVE;
                    }
                }
                lane_x += 1;
            }
            lane_y += 1;
        }
        partition += 1;
    }

    let mut heat_partition = 0_u32;
    while heat_partition < 4 {
        let mut half = 0_u32;
        while half < 2 {
            let mut lane_y = 0_u32;
            while lane_y < ACTIVITY_TILE_LANES {
                let mut lane_x = 0_u32;
                while lane_x < ACTIVITY_TILE_LANES {
                    let pair =
                        activity_heat_pair(tile_x, tile_y, lane_x, lane_y, heat_partition, half);
                    let first_index = activity_buffer_index(
                        pair[0],
                        pair[1],
                        grid_width,
                        grid_height,
                        cells.len(),
                    );
                    let second_index = activity_buffer_index(
                        pair[2],
                        pair[3],
                        grid_width,
                        grid_height,
                        cells.len(),
                    );
                    if first_index != ACTIVITY_INVALID_COORDINATE
                        && second_index != ACTIVITY_INVALID_COORDINATE
                        && activity_thermal_pair_changes(
                            cells[first_index as usize],
                            cells[second_index as usize],
                        )
                    {
                        return ActivitySeed::ACTIVE;
                    }
                    lane_x += 1;
                }
                lane_y += 1;
            }
            half += 1;
        }
        heat_partition += 1;
    }
    ActivitySeed::INACTIVE
}

/// Computes the exact in-bounds Chebyshev-radius-one seed dilation for a tile.
///
/// Missing elements in a short defensive input slice are treated as inactive.
/// Valid production buffers contain exactly `dimensions.count` elements.
pub fn activity_halo_mask(
    seeds: &[ActivitySeed],
    dimensions: ActivityDimensions,
    tile_x: u32,
    tile_y: u32,
) -> ActivityMask {
    if dimensions.width == 0
        || dimensions.height == 0
        || tile_x >= dimensions.width
        || tile_y >= dimensions.height
    {
        return ActivityMask::INACTIVE;
    }
    let min_x = if tile_x == 0 { 0 } else { tile_x - 1 };
    let min_y = if tile_y == 0 { 0 } else { tile_y - 1 };
    let max_x = if tile_x + 1 < dimensions.width {
        tile_x + 1
    } else {
        tile_x
    };
    let max_y = if tile_y + 1 < dimensions.height {
        tile_y + 1
    } else {
        tile_y
    };
    let mut value = 0_u32;
    let mut y = min_y;
    while y <= max_y {
        let mut x = min_x;
        while x <= max_x {
            let index =
                activity_buffer_index(x, y, dimensions.width, dimensions.height, seeds.len());
            if index != ACTIVITY_INVALID_COORDINATE {
                value |= seeds[index as usize].value;
            }
            x += 1;
        }
        y += 1;
    }
    ActivityMask { value }
}

fn activity_matter_indices(
    origin_x: u32,
    origin_y: u32,
    width: u32,
    height: u32,
    length: usize,
) -> [u32; 4] {
    if origin_x >= width
        || origin_y >= height
        || origin_x == u32::MAX
        || origin_y == u32::MAX
        || origin_x + 1 >= width
        || origin_y + 1 >= height
    {
        return [ACTIVITY_INVALID_COORDINATE; 4];
    }
    let indices = [
        activity_buffer_index(origin_x, origin_y, width, height, length),
        activity_buffer_index(origin_x + 1, origin_y, width, height, length),
        activity_buffer_index(origin_x, origin_y + 1, width, height, length),
        activity_buffer_index(origin_x + 1, origin_y + 1, width, height, length),
    ];
    if indices[0] == ACTIVITY_INVALID_COORDINATE
        || indices[1] == ACTIVITY_INVALID_COORDINATE
        || indices[2] == ACTIVITY_INVALID_COORDINATE
        || indices[3] == ACTIVITY_INVALID_COORDINATE
    {
        [ACTIVITY_INVALID_COORDINATE; 4]
    } else {
        indices
    }
}

fn activity_buffer_index(x: u32, y: u32, width: u32, height: u32, length: usize) -> u32 {
    if width == 0 || x >= width || y >= height || y > (u32::MAX - x) / width {
        return ACTIVITY_INVALID_COORDINATE;
    }
    let index = y * width + x;
    if index == ACTIVITY_INVALID_COORDINATE || index as usize >= length {
        ACTIVITY_INVALID_COORDINATE
    } else {
        index
    }
}

fn cell_bits_equal(left: Cell, right: Cell) -> bool {
    left.material_id == right.material_id
        && left.flags_lifetime == right.flags_lifetime
        && left.temperature.to_bits() == right.temperature.to_bits()
        && left.aux == right.aux
}

/// Decoded signed Q3.5 target velocity from a tagged fan Wall.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct FanTarget {
    /// Horizontal target velocity.
    pub velocity_x: f32,
    /// Vertical target velocity; positive points down.
    pub velocity_y: f32,
}

/// Reports whether an auxiliary payload carries the exact fan tag.
pub const fn is_fan_aux(aux: u32) -> bool {
    aux & FAN_AUX_TAG_MASK == FAN_AUX_TAG
}

/// Decodes a tagged fan payload, rejecting every other high word.
pub const fn decode_fan_aux(aux: u32) -> Option<FanTarget> {
    if !is_fan_aux(aux) {
        return None;
    }
    Some(fan_target_or_zero(aux))
}

/// Decodes a tagged fan payload or returns a zero target for an ordinary Wall.
///
/// This total form avoids lowering an `Option<FanTarget>` aggregate in
/// shader-reachable code on the pinned rust-gpu alpha.
pub const fn fan_target_or_zero(aux: u32) -> FanTarget {
    if !is_fan_aux(aux) {
        FanTarget {
            velocity_x: 0.0,
            velocity_y: 0.0,
        }
    } else {
        let byte_x = aux & 0xFF;
        let byte_y = (aux >> 8) & 0xFF;
        let encoded_x = if byte_x >= 128 {
            byte_x as i32 - 256
        } else {
            byte_x as i32
        };
        let encoded_y = if byte_y >= 128 {
            byte_y as i32 - 256
        } else {
            byte_y as i32
        };
        FanTarget {
            velocity_x: encoded_x as f32 / FAN_TARGET_QUANTIZATION,
            velocity_y: encoded_y as f32 / FAN_TARGET_QUANTIZATION,
        }
    }
}

/// Encodes a fan target after finite repair, clamping, and nearest Q3.5 rounding.
///
/// NaN components repair to zero. Infinite and finite out-of-range components
/// clamp to the signed-byte range `[-4, 127/32]`. Exact half steps round away
/// from zero.
pub fn encode_fan_aux(velocity_x: f32, velocity_y: f32) -> u32 {
    let encoded_x = quantize_fan_component(velocity_x) as u32 & 0xFF;
    let encoded_y = quantize_fan_component(velocity_y) as u32 & 0xFF;
    FAN_AUX_TAG | encoded_x | (encoded_y << 8)
}

fn quantize_fan_component(value: f32) -> i32 {
    let value = if value.is_nan() {
        0.0
    } else {
        value.clamp(FAN_TARGET_MIN, FAN_TARGET_MAX)
    };
    let scaled = value * FAN_TARGET_QUANTIZATION;
    let rounded = if scaled < 0.0 {
        (scaled - 0.5) as i32
    } else {
        (scaled + 0.5) as i32
    };
    rounded.clamp(-128, 127)
}

/// Coarse atmospheric field cell.
///
/// Every production pass repairs non-finite input components to zero and
/// clamps them to the public Phase 7 bounds before publishing an output.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct AirCell {
    /// Finite pressure-like scalar in [`AIR_PRESSURE_MIN`] through [`AIR_PRESSURE_MAX`].
    pub pressure: f32,
    /// Finite horizontal velocity in [`AIR_VELOCITY_MIN`] through [`AIR_VELOCITY_MAX`].
    pub velocity_x: f32,
    /// Finite vertical velocity; positive points down.
    pub velocity_y: f32,
    /// Finite Celsius-like ambient offset within the thermal bounds.
    pub ambient_temperature: f32,
}

/// Counts and fan sums accumulated from one clipped 4×4 fine-cell block.
///
/// A shader invocation initializes this value to zero, feeds each stable and
/// proposed Cell pair through [`accumulate_air_source`], then calls
/// [`update_air_sources`] once for its uniquely owned coarse destination.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct AirSourceAccumulator {
    /// Ordinary Wall count; any nonzero value blocks the coarse cell.
    pub ordinary_walls: u32,
    /// Tagged fan Wall count.
    pub fans: u32,
    /// Sum of decoded horizontal fan targets.
    pub fan_target_sum_x: f32,
    /// Sum of decoded vertical fan targets.
    pub fan_target_sum_y: f32,
    /// Proposed Fire count.
    pub fire: u32,
    /// Proposed Smoke count.
    pub smoke: u32,
    /// Proposed Steam count.
    pub steam: u32,
    /// Proposed Lava count.
    pub lava: u32,
    /// Stable-Oil to lifetime-80 Fire transition count.
    pub freshly_ignited_oil_fire: u32,
}

/// Result of exchanging one fine Cell with an original coarse ambient value.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Pod, Zeroable)]
pub struct CellAmbientCoupling {
    /// Updated complete Cell.
    pub cell: Cell,
    /// Signed heat-capacity-weighted energy gained by the Cell.
    pub energy_to_cell: f32,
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
    /// One of the `FIELD_MODE_*` values; unknown values fall back to material.
    pub field_mode: u32,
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

/// Returns the exact material or coarse-field presentation color for one Cell.
///
/// Components are straight RGBA in zero through one. Tagged fan Walls use
/// [`FAN_COLOR_RGBA8`] and ordinary Walls retain their material color in every
/// field mode. Unknown modes fall back to the material palette. Air input is
/// repaired and clamped before the documented pressure, velocity, or ambient
/// mapping is evaluated.
pub fn presentation_cell_color(cell: Cell, air: AirCell, field_mode: u32) -> [f32; 4] {
    let material_color = if cell_is_fan_wall(cell) {
        FAN_COLOR_RGBA8
    } else {
        material_metadata_or_inert(cell.material_id).color_rgba8
    };
    if field_mode == FIELD_MODE_MATERIAL
        || field_mode > FIELD_MODE_AMBIENT_TEMPERATURE
        || cell.material_id == MaterialId::Wall as u32
    {
        return unpack_rgba8(material_color);
    }

    let air = repair_air_cell(air);
    if field_mode == FIELD_MODE_PRESSURE {
        [
            clamp_unit(air.pressure / 8.0),
            0.0,
            clamp_unit(-air.pressure / 8.0),
            1.0,
        ]
    } else if field_mode == FIELD_MODE_VELOCITY {
        [
            clamp_unit(absolute(air.velocity_x) / 4.0),
            clamp_unit(air.pressure / 8.0),
            clamp_unit(absolute(air.velocity_y) / 4.0),
            1.0,
        ]
    } else if air.ambient_temperature >= 0.0 {
        [
            clamp_unit(air.ambient_temperature / 1000.0),
            clamp_unit(air.ambient_temperature / 2000.0),
            0.0,
            1.0,
        ]
    } else {
        [0.0, 0.0, clamp_unit(-air.ambient_temperature / 200.0), 1.0]
    }
}

fn unpack_rgba8(packed: u32) -> [f32; 4] {
    let scale = 1.0 / 255.0;
    [
        (packed & 0xFF) as f32 * scale,
        ((packed >> 8) & 0xFF) as f32 * scale,
        ((packed >> 16) & 0xFF) as f32 * scale,
        ((packed >> 24) & 0xFF) as f32 * scale,
    ]
}

#[allow(clippy::manual_clamp)] // f32::clamp is not shader-lowered by the pinned alpha.
fn clamp_unit(value: f32) -> f32 {
    if value < 0.0 {
        0.0
    } else if value > 1.0 {
        1.0
    } else {
        value
    }
}

/// Repairs a non-finite pressure to zero and clamps it to the air ABI range.
pub fn repair_air_pressure(value: f32) -> f32 {
    repair_and_clamp(value, 0.0, AIR_PRESSURE_MIN, AIR_PRESSURE_MAX)
}

/// Repairs a non-finite velocity to zero and clamps it to the air ABI range.
pub fn repair_air_velocity(value: f32) -> f32 {
    repair_and_clamp(value, 0.0, AIR_VELOCITY_MIN, AIR_VELOCITY_MAX)
}

/// Repairs a non-finite ambient temperature to zero and clamps its ABI range.
pub fn repair_air_ambient_temperature(value: f32) -> f32 {
    repair_and_clamp(
        value,
        0.0,
        AIR_AMBIENT_TEMPERATURE_MIN,
        AIR_AMBIENT_TEMPERATURE_MAX,
    )
}

/// Repairs and clamps all four components of an air cell.
pub fn repair_air_cell(cell: AirCell) -> AirCell {
    AirCell {
        pressure: repair_air_pressure(cell.pressure),
        velocity_x: repair_air_velocity(cell.velocity_x),
        velocity_y: repair_air_velocity(cell.velocity_y),
        ambient_temperature: repair_air_ambient_temperature(cell.ambient_temperature),
    }
}

/// Reports whether every air component is finite and inside its ABI bound.
pub fn air_cell_is_valid(cell: AirCell) -> bool {
    cell.pressure >= AIR_PRESSURE_MIN
        && cell.pressure <= AIR_PRESSURE_MAX
        && cell.velocity_x >= AIR_VELOCITY_MIN
        && cell.velocity_x <= AIR_VELOCITY_MAX
        && cell.velocity_y >= AIR_VELOCITY_MIN
        && cell.velocity_y <= AIR_VELOCITY_MAX
        && cell.ambient_temperature >= AIR_AMBIENT_TEMPERATURE_MIN
        && cell.ambient_temperature <= AIR_AMBIENT_TEMPERATURE_MAX
}

#[allow(clippy::manual_range_contains)] // RangeInclusive is not shader-lowered by the pinned alpha.
fn repair_and_clamp(value: f32, repaired: f32, minimum: f32, maximum: f32) -> f32 {
    if value.is_nan() || value < -f32::MAX || value > f32::MAX {
        repaired
    } else if value < minimum {
        minimum
    } else if value > maximum {
        maximum
    } else {
        value
    }
}

/// Reports whether a Cell is a tagged fan Wall.
pub const fn cell_is_fan_wall(cell: Cell) -> bool {
    cell.material_id == MaterialId::Wall as u32 && is_fan_aux(cell.aux)
}

/// Reports whether a Cell conservatively obstructs its whole coarse air block.
pub const fn cell_obstructs_air(cell: Cell) -> bool {
    cell.material_id == MaterialId::Wall as u32 && !is_fan_aux(cell.aux)
}

/// Reports the exact stable-Oil to lifetime-80 Fire transition source.
pub const fn is_fresh_oil_fire_ignition(stable: Cell, proposal: Cell) -> bool {
    stable.material_id == MaterialId::Oil as u32
        && proposal.material_id == MaterialId::Fire as u32
        && proposal.flags_lifetime & THERMAL_LIFETIME_MASK == OIL_FIRE_LIFETIME
}

/// Accumulates one stable/proposed Cell pair into a coarse source summary.
///
/// Ordinary Wall obstruction is derived from the stable Cell. Ordinary source
/// counts use the fully evaluated proposal. The one-shot Oil impulse compares
/// both sides so an unrelated Fire decrementing from lifetime 81 to 80 cannot
/// be misclassified.
pub fn accumulate_air_source(
    mut accumulator: AirSourceAccumulator,
    stable: Cell,
    proposal: Cell,
) -> AirSourceAccumulator {
    if cell_is_fan_wall(stable) {
        let target = fan_target_or_zero(stable.aux);
        accumulator.fans += 1;
        accumulator.fan_target_sum_x += target.velocity_x;
        accumulator.fan_target_sum_y += target.velocity_y;
    } else if cell_obstructs_air(stable) {
        accumulator.ordinary_walls += 1;
    }

    if proposal.material_id == MaterialId::Fire as u32 {
        accumulator.fire += 1;
    } else if proposal.material_id == MaterialId::Smoke as u32 {
        accumulator.smoke += 1;
    } else if proposal.material_id == MaterialId::Steam as u32 {
        accumulator.steam += 1;
    } else if proposal.material_id == MaterialId::Lava as u32 {
        accumulator.lava += 1;
    }
    if is_fresh_oil_fire_ignition(stable, proposal) {
        accumulator.freshly_ignited_oil_fire += 1;
    }
    accumulator
}

/// Applies obstruction, material pressure sources, and averaged fan relaxation.
///
/// `open_boundary` identifies any coarse cell on the outer ring and forces the
/// exact room-state default. An ordinary Wall instead retains repaired ambient
/// temperature while zeroing pressure and velocity; it overrides every source
/// and fan accumulated in the same block.
pub fn update_air_sources(
    input: AirCell,
    sources: AirSourceAccumulator,
    open_boundary: bool,
) -> AirCell {
    if open_boundary {
        return AirCell::default();
    }
    let mut output = repair_air_cell(input);
    if sources.ordinary_walls != 0 {
        output.pressure = 0.0;
        output.velocity_x = 0.0;
        output.velocity_y = 0.0;
        return output;
    }

    output.pressure += (sources.fire as f32 + sources.smoke as f32) / 1024.0
        + (sources.steam as f32 + sources.lava as f32) / 4096.0
        + sources.freshly_ignited_oil_fire as f32 / 2.0;
    if sources.fans != 0 {
        let reciprocal_count = 1.0 / sources.fans as f32;
        let target_x = sources.fan_target_sum_x * reciprocal_count;
        let target_y = sources.fan_target_sum_y * reciprocal_count;
        output.velocity_x += AIR_FAN_RELAXATION * (target_x - output.velocity_x);
        output.velocity_y += AIR_FAN_RELAXATION * (target_y - output.velocity_y);
    }
    repair_air_cell(output)
}

/// Executes the split pressure update from one stable cardinal stencil.
///
/// Neighbors are north, east, south, and west. Bits in `neighbor_mask` denote
/// in-bounds entries; matching bits in `blocked_neighbor_mask` substitute zero
/// velocity in the divergence. A blocked center retains only repaired ambient
/// heat. `open_boundary` forces an exact default cell.
pub fn update_air_pressure(
    center: AirCell,
    neighbors: [AirCell; 4],
    neighbor_mask: u32,
    blocked_neighbor_mask: u32,
    center_blocked: bool,
    open_boundary: bool,
) -> AirCell {
    if open_boundary {
        return AirCell::default();
    }
    let center = repair_air_cell(center);
    if center_blocked {
        return blocked_air_cell(center);
    }
    let north = divergence_velocity(
        neighbors[0],
        AIR_NEIGHBOR_NORTH,
        neighbor_mask,
        blocked_neighbor_mask,
    );
    let east = divergence_velocity(
        neighbors[1],
        AIR_NEIGHBOR_EAST,
        neighbor_mask,
        blocked_neighbor_mask,
    );
    let south = divergence_velocity(
        neighbors[2],
        AIR_NEIGHBOR_SOUTH,
        neighbor_mask,
        blocked_neighbor_mask,
    );
    let west = divergence_velocity(
        neighbors[3],
        AIR_NEIGHBOR_WEST,
        neighbor_mask,
        blocked_neighbor_mask,
    );
    let divergence =
        ((east.velocity_x - west.velocity_x) + (south.velocity_y - north.velocity_y)) * 0.5;
    repair_air_cell(AirCell {
        pressure: AIR_PRESSURE_LOSS * center.pressure - AIR_DIVERGENCE_TO_PRESSURE * divergence,
        ..center
    })
}

fn divergence_velocity(
    neighbor: AirCell,
    bit: u32,
    neighbor_mask: u32,
    blocked_neighbor_mask: u32,
) -> AirCell {
    if neighbor_mask & bit == 0 || blocked_neighbor_mask & bit != 0 {
        AirCell::default()
    } else {
        repair_air_cell(neighbor)
    }
}

/// Executes the split pressure-gradient and buoyancy velocity update.
///
/// Blocked or absent pressure neighbors substitute the center pressure. A
/// blocked neighbor on either side of an axis additionally zeroes that output
/// velocity component, providing an exact no-through-flow wall.
pub fn update_air_velocity(
    center: AirCell,
    neighbors: [AirCell; 4],
    neighbor_mask: u32,
    blocked_neighbor_mask: u32,
    center_blocked: bool,
    open_boundary: bool,
) -> AirCell {
    if open_boundary {
        return AirCell::default();
    }
    let center = repair_air_cell(center);
    if center_blocked {
        return blocked_air_cell(center);
    }
    let north = no_flux_pressure(
        neighbors[0],
        AIR_NEIGHBOR_NORTH,
        neighbor_mask,
        blocked_neighbor_mask,
        center.pressure,
    );
    let east = no_flux_pressure(
        neighbors[1],
        AIR_NEIGHBOR_EAST,
        neighbor_mask,
        blocked_neighbor_mask,
        center.pressure,
    );
    let south = no_flux_pressure(
        neighbors[2],
        AIR_NEIGHBOR_SOUTH,
        neighbor_mask,
        blocked_neighbor_mask,
        center.pressure,
    );
    let west = no_flux_pressure(
        neighbors[3],
        AIR_NEIGHBOR_WEST,
        neighbor_mask,
        blocked_neighbor_mask,
        center.pressure,
    );
    let gradient_x = (east - west) * 0.5;
    let gradient_y = (south - north) * 0.5;
    let buoyancy = repair_and_clamp(
        center.ambient_temperature / AIR_BUOYANCY_DIVISOR,
        0.0,
        -AIR_BUOYANCY_MAX,
        AIR_BUOYANCY_MAX,
    );
    let mut velocity_x =
        AIR_VELOCITY_LOSS * center.velocity_x - AIR_PRESSURE_TO_VELOCITY * gradient_x;
    let mut velocity_y =
        AIR_VELOCITY_LOSS * center.velocity_y - AIR_PRESSURE_TO_VELOCITY * gradient_y - buoyancy;
    if blocked_neighbor_mask & (AIR_NEIGHBOR_EAST | AIR_NEIGHBOR_WEST) != 0 {
        velocity_x = 0.0;
    }
    if blocked_neighbor_mask & (AIR_NEIGHBOR_NORTH | AIR_NEIGHBOR_SOUTH) != 0 {
        velocity_y = 0.0;
    }
    repair_air_cell(AirCell {
        velocity_x,
        velocity_y,
        ..center
    })
}

fn no_flux_pressure(
    neighbor: AirCell,
    bit: u32,
    neighbor_mask: u32,
    blocked_neighbor_mask: u32,
    center_pressure: f32,
) -> f32 {
    if neighbor_mask & bit == 0 || blocked_neighbor_mask & bit != 0 {
        center_pressure
    } else {
        repair_air_pressure(neighbor.pressure)
    }
}

/// Executes convex diffusion and backward-traced air transport.
///
/// `stencil` is the stable row-major 3×3 neighborhood from northwest through
/// southeast, with the center at index four. Bits zero through eight of
/// `valid_mask` and `blocked_mask` correspond to those entries. Invalid
/// advection taps use [`AirCell::default`]; blocked taps use the repaired center.
/// Pressure is diffused but never advected.
pub fn update_air_transport(
    stencil: [AirCell; 9],
    valid_mask: u32,
    blocked_mask: u32,
    center_blocked: bool,
    open_boundary: bool,
) -> AirCell {
    if open_boundary {
        return AirCell::default();
    }
    let center = repair_air_cell(stencil[4]);
    if center_blocked {
        return blocked_air_cell(center);
    }
    let north = transport_tap(stencil[1], 1, valid_mask, blocked_mask, center);
    let east = transport_tap(stencil[5], 5, valid_mask, blocked_mask, center);
    let south = transport_tap(stencil[7], 7, valid_mask, blocked_mask, center);
    let west = transport_tap(stencil[3], 3, valid_mask, blocked_mask, center);

    let pressure_diffused = center.pressure
        + AIR_FIELD_DIFFUSION
            * (north.pressure + east.pressure + south.pressure + west.pressure
                - 4.0 * center.pressure);
    let velocity_x_diffused = center.velocity_x
        + AIR_FIELD_DIFFUSION
            * (north.velocity_x + east.velocity_x + south.velocity_x + west.velocity_x
                - 4.0 * center.velocity_x);
    let velocity_y_diffused = center.velocity_y
        + AIR_FIELD_DIFFUSION
            * (north.velocity_y + east.velocity_y + south.velocity_y + west.velocity_y
                - 4.0 * center.velocity_y);
    let ambient_diffused = center.ambient_temperature
        + AIR_AMBIENT_DIFFUSION
            * (north.ambient_temperature
                + east.ambient_temperature
                + south.ambient_temperature
                + west.ambient_temperature
                - 4.0 * center.ambient_temperature);

    let offset_x = repair_and_clamp(-center.velocity_x * AIR_BACKTRACE_SCALE, 0.0, -0.5, 0.5);
    let offset_y = repair_and_clamp(-center.velocity_y * AIR_BACKTRACE_SCALE, 0.0, -0.5, 0.5);
    let (i00, i10, i01, i11, fraction_x, fraction_y) = bilinear_stencil_indices(offset_x, offset_y);
    let sample00 = transport_tap(stencil[i00], i00, valid_mask, blocked_mask, center);
    let sample10 = transport_tap(stencil[i10], i10, valid_mask, blocked_mask, center);
    let sample01 = transport_tap(stencil[i01], i01, valid_mask, blocked_mask, center);
    let sample11 = transport_tap(stencil[i11], i11, valid_mask, blocked_mask, center);
    let advected_x = bilinear_component(
        sample00.velocity_x,
        sample10.velocity_x,
        sample01.velocity_x,
        sample11.velocity_x,
        fraction_x,
        fraction_y,
    );
    let advected_y = bilinear_component(
        sample00.velocity_y,
        sample10.velocity_y,
        sample01.velocity_y,
        sample11.velocity_y,
        fraction_x,
        fraction_y,
    );
    let advected_ambient = bilinear_component(
        sample00.ambient_temperature,
        sample10.ambient_temperature,
        sample01.ambient_temperature,
        sample11.ambient_temperature,
        fraction_x,
        fraction_y,
    );
    let retained = 1.0 - AIR_ADVECTION_MIX;
    repair_air_cell(AirCell {
        pressure: pressure_diffused,
        velocity_x: retained * velocity_x_diffused + AIR_ADVECTION_MIX * advected_x,
        velocity_y: retained * velocity_y_diffused + AIR_ADVECTION_MIX * advected_y,
        ambient_temperature: retained * ambient_diffused + AIR_ADVECTION_MIX * advected_ambient,
    })
}

fn blocked_air_cell(center: AirCell) -> AirCell {
    AirCell {
        ambient_temperature: center.ambient_temperature,
        ..AirCell::default()
    }
}

fn transport_tap(
    tap: AirCell,
    index: usize,
    valid_mask: u32,
    blocked_mask: u32,
    center: AirCell,
) -> AirCell {
    let bit = 1_u32 << index;
    if valid_mask & bit == 0 {
        AirCell::default()
    } else if blocked_mask & bit != 0 {
        center
    } else {
        repair_air_cell(tap)
    }
}

fn bilinear_stencil_indices(
    offset_x: f32,
    offset_y: f32,
) -> (usize, usize, usize, usize, f32, f32) {
    if offset_x < 0.0 {
        if offset_y < 0.0 {
            (0, 1, 3, 4, 1.0 + offset_x, 1.0 + offset_y)
        } else {
            (3, 4, 6, 7, 1.0 + offset_x, offset_y)
        }
    } else if offset_y < 0.0 {
        (1, 2, 4, 5, offset_x, 1.0 + offset_y)
    } else {
        (4, 5, 7, 8, offset_x, offset_y)
    }
}

fn bilinear_component(
    value00: f32,
    value10: f32,
    value01: f32,
    value11: f32,
    fraction_x: f32,
    fraction_y: f32,
) -> f32 {
    let top = value00 + fraction_x * (value10 - value00);
    let bottom = value01 + fraction_x * (value11 - value01);
    top + fraction_y * (bottom - top)
}

/// Exchanges heat between one fine Cell and an original coarse ambient value.
///
/// Every Cell in a coarse block must receive the same original ambient value.
/// The caller sums `energy_to_cell` for all in-bounds Cells and passes the total
/// to [`update_air_after_coupling`]. Legacy Phase 6 materials that have not yet
/// installed fresh defaults exchange no energy on that first tick.
pub fn couple_cell_to_ambient(cell: Cell, ambient_temperature: f32) -> CellAmbientCoupling {
    let mut cell = repair_thermal_temperature(cell);
    if cell.material_id >= MaterialId::Smoke as u32
        && cell.material_id <= MaterialId::Lava as u32
        && cell.flags_lifetime & THERMAL_INITIALIZED == 0
    {
        return CellAmbientCoupling {
            cell,
            energy_to_cell: 0.0,
        };
    }
    let properties = thermal_properties_or_inert(cell.material_id);
    if properties.heat_capacity <= 0.0 || properties.conductivity <= 0.0 {
        return CellAmbientCoupling {
            cell,
            energy_to_cell: 0.0,
        };
    }
    let ambient_temperature = repair_air_ambient_temperature(ambient_temperature);
    let old_temperature = cell.temperature;
    let beta = properties.conductivity / 256.0;
    cell.temperature += beta * (ambient_temperature - cell.temperature);
    cell = repair_thermal_temperature(cell);
    CellAmbientCoupling {
        cell,
        energy_to_cell: properties.heat_capacity * (cell.temperature - old_temperature),
    }
}

/// Applies the aggregate fine-Cell energy exchange to one coarse air cell.
pub fn update_air_after_coupling(air: AirCell, total_energy_to_cells: f32) -> AirCell {
    let mut air = repair_air_cell(air);
    let energy = repair_and_clamp(total_energy_to_cells, 0.0, -f32::MAX, f32::MAX);
    air.ambient_temperature -= energy / AIR_AMBIENT_HEAT_CAPACITY;
    repair_air_cell(air)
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

/// Returns the inclusive Water-to-Steam threshold at bounded local pressure.
pub fn water_boiling_temperature(local_pressure: f32) -> f32 {
    80.0 + 2.0 * repair_air_pressure(local_pressure)
}

/// Returns the inclusive Steam-to-Water threshold at bounded local pressure.
pub fn steam_condensation_temperature(local_pressure: f32) -> f32 {
    78.0 + 2.0 * repair_air_pressure(local_pressure)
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
    evaluate_thermal_cell_impl(cell, neighbors, neighbor_mask, 0.0, true)
}

/// Evaluates one Phase 7 thermal proposal at a stable local air pressure.
///
/// Pressure is repaired and clamped before shifting Water boiling and Steam
/// condensation by exactly `2 * pressure`. Unlike [`evaluate_thermal_cell`],
/// this entry omits the Phase 6 fixed room bath because the preceding
/// cell/ambient coupling pass owns environmental heat exchange in Phase 7.
pub fn evaluate_thermal_cell_at_pressure(
    cell: Cell,
    neighbors: [Cell; 4],
    neighbor_mask: u32,
    local_pressure: f32,
) -> ThermalEvaluation {
    evaluate_thermal_cell_impl(
        cell,
        neighbors,
        neighbor_mask,
        2.0 * repair_air_pressure(local_pressure),
        false,
    )
}

fn evaluate_thermal_cell_impl(
    cell: Cell,
    neighbors: [Cell; 4],
    neighbor_mask: u32,
    water_steam_threshold_shift: f32,
    apply_fixed_bath: bool,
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
            } else if cell.temperature >= 80.0 + water_steam_threshold_shift {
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
            if cell.temperature <= 78.0 + water_steam_threshold_shift {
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

    if apply_fixed_bath && receives_fixed_thermal_bath(cell) {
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
pub fn update_matter_block(cells: [Cell; 4], random: u32) -> [Cell; 4] {
    update_matter_block_after_air(cells, random, 0)
}

/// Applies bounded coarse-air advection before the generic 2×2 matter rule.
///
/// Both velocity axes are attempted strongest-first through one moved-position
/// mask. Exact counter-hash domains and ordering bits are frozen by the public
/// `AIR_MATTER_*_DOMAIN` constants. Wind may swap Powder or Liquid only with
/// Empty/Gas, and Gas only with Empty or a denser Gas; it can therefore never
/// exchange two Liquids or bypass a solid. `air.pressure` and ambient heat do
/// not directly change fine occupancy.
pub fn update_matter_block_with_air(mut cells: [Cell; 4], random: u32, air: AirCell) -> [Cell; 4] {
    let air = repair_air_cell(air);
    let velocity_x = air.velocity_x;
    let velocity_y = air.velocity_y;
    let magnitude_x = absolute(velocity_x);
    let magnitude_y = absolute(velocity_y);
    let axis_order = counter_hash(random ^ AIR_MATTER_AXIS_ORDER_DOMAIN);
    let horizontal_first =
        magnitude_x > magnitude_y || (magnitude_x == magnitude_y && axis_order & 1 == 0);
    let mut moved = 0_u32;
    if horizontal_first {
        try_air_horizontal(&mut cells, &mut moved, random, axis_order, velocity_x);
        try_air_vertical(&mut cells, &mut moved, random, axis_order, velocity_y);
    } else {
        try_air_vertical(&mut cells, &mut moved, random, axis_order, velocity_y);
        try_air_horizontal(&mut cells, &mut moved, random, axis_order, velocity_x);
    }
    update_matter_block_after_air(cells, random, moved)
}

/// Returns the frozen material response coefficient for air advection.
pub const fn material_air_advection(material_id: u32) -> f32 {
    match material_id {
        2 => 0.4,
        5 | 6 => 0.6,
        7 | 9 => 0.9,
        8 => 1.0,
        12 => 0.3,
        _ => 0.0,
    }
}

/// Returns the exact low-byte wind-movement threshold in zero through 256.
pub fn air_matter_advection_threshold(material_id: u32, axis_velocity: f32) -> u32 {
    let velocity = repair_air_velocity(axis_velocity);
    let scaled = 32.0 * absolute(velocity) * material_air_advection(material_id);
    let threshold = scaled as u32;
    if threshold > 256 { 256 } else { threshold }
}

fn update_matter_block_after_air(mut cells: [Cell; 4], random: u32, mut moved: u32) -> [Cell; 4] {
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

fn try_air_horizontal(
    cells: &mut [Cell; 4],
    moved: &mut u32,
    random: u32,
    axis_order: u32,
    velocity: f32,
) {
    if velocity == 0.0 {
        return;
    }
    let first_row = ((axis_order >> 1) & 1) as usize;
    try_air_horizontal_row(cells, moved, random, first_row, velocity);
    try_air_horizontal_row(cells, moved, random, 1 - first_row, velocity);
}

fn try_air_horizontal_row(
    cells: &mut [Cell; 4],
    moved: &mut u32,
    random: u32,
    row: usize,
    velocity: f32,
) {
    let left = row * 2;
    let right = left + 1;
    let domain = if row == 0 {
        AIR_MATTER_X_TOP_DOMAIN
    } else {
        AIR_MATTER_X_BOTTOM_DOMAIN
    };
    let word = counter_hash(random ^ domain);
    if velocity > 0.0 {
        try_air_advection(cells, moved, left, right, velocity, word);
    } else {
        try_air_advection(cells, moved, right, left, velocity, word);
    }
}

fn try_air_vertical(
    cells: &mut [Cell; 4],
    moved: &mut u32,
    random: u32,
    axis_order: u32,
    velocity: f32,
) {
    if velocity == 0.0 {
        return;
    }
    let first_column = ((axis_order >> 2) & 1) as usize;
    try_air_vertical_column(cells, moved, random, first_column, velocity);
    try_air_vertical_column(cells, moved, random, 1 - first_column, velocity);
}

fn try_air_vertical_column(
    cells: &mut [Cell; 4],
    moved: &mut u32,
    random: u32,
    column: usize,
    velocity: f32,
) {
    let top = column;
    let bottom = column + 2;
    let domain = if column == 0 {
        AIR_MATTER_Y_LEFT_DOMAIN
    } else {
        AIR_MATTER_Y_RIGHT_DOMAIN
    };
    let word = counter_hash(random ^ domain);
    if velocity > 0.0 {
        try_air_advection(cells, moved, top, bottom, velocity, word);
    } else {
        try_air_advection(cells, moved, bottom, top, velocity, word);
    }
}

fn try_air_advection(
    cells: &mut [Cell; 4],
    moved: &mut u32,
    source: usize,
    destination: usize,
    axis_velocity: f32,
    random: u32,
) {
    let threshold = air_matter_advection_threshold(cells[source].material_id, axis_velocity);
    if threshold != 0
        && random & 255 < threshold
        && can_air_advect(cells[source], cells[destination])
    {
        try_swap_cells(cells, moved, source, destination);
    }
}

fn can_air_advect(source: Cell, destination: Cell) -> bool {
    let source_metadata = metadata_for_cell(source);
    let destination_metadata = metadata_for_cell(destination);
    if material_air_advection(source.material_id) <= 0.0 {
        return false;
    }
    if source_metadata.behavior == MaterialBehavior::Powder as u32
        || source_metadata.behavior == MaterialBehavior::Liquid as u32
    {
        destination_metadata.behavior == MaterialBehavior::Empty as u32
            || destination_metadata.behavior == MaterialBehavior::Gas as u32
    } else if source_metadata.behavior == MaterialBehavior::Gas as u32 {
        destination_metadata.behavior == MaterialBehavior::Empty as u32
            || (destination_metadata.behavior == MaterialBehavior::Gas as u32
                && destination_metadata.density > source_metadata.density)
    } else {
        false
    }
}

const fn absolute(value: f32) -> f32 {
    if value < 0.0 { -value } else { value }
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
/// Compile-time AirDimensions ABI size.
pub const AIR_DIMENSIONS_BYTES: usize = core::mem::size_of::<AirDimensions>();
/// Compile-time activity-dimensions ABI size.
pub const ACTIVITY_DIMENSIONS_BYTES: usize = core::mem::size_of::<ActivityDimensions>();
/// Compile-time base-activity flag ABI size.
pub const ACTIVITY_SEED_BYTES: usize = core::mem::size_of::<ActivitySeed>();
/// Compile-time scheduled-activity mask ABI size.
pub const ACTIVITY_MASK_BYTES: usize = core::mem::size_of::<ActivityMask>();
/// Compile-time compact-tile index ABI size.
pub const COMPACT_TILE_BYTES: usize = core::mem::size_of::<CompactTile>();
/// Compile-time Vulkan indirect-dispatch command ABI size.
pub const INDIRECT_DISPATCH_BYTES: usize = core::mem::size_of::<IndirectDispatch>();
/// Compile-time fan-target ABI size.
pub const FAN_TARGET_BYTES: usize = core::mem::size_of::<FanTarget>();
/// Compile-time coarse source-accumulator ABI size.
pub const AIR_SOURCE_ACCUMULATOR_BYTES: usize = core::mem::size_of::<AirSourceAccumulator>();
/// Compile-time Cell/ambient coupling-result ABI size.
pub const CELL_AMBIENT_COUPLING_BYTES: usize = core::mem::size_of::<CellAmbientCoupling>();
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
        assert_eq!(AIR_DIMENSIONS_BYTES, 12);
        assert_eq!(ACTIVITY_DIMENSIONS_BYTES, 12);
        assert_eq!(ACTIVITY_SEED_BYTES, 4);
        assert_eq!(ACTIVITY_MASK_BYTES, 4);
        assert_eq!(COMPACT_TILE_BYTES, 4);
        assert_eq!(INDIRECT_DISPATCH_BYTES, 12);
        assert_eq!(FAN_TARGET_BYTES, 8);
        assert_eq!(AIR_SOURCE_ACCUMULATOR_BYTES, 36);
        assert_eq!(CELL_AMBIENT_COUPLING_BYTES, 20);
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
        assert_eq!(core::mem::align_of::<AirCell>(), 4);
        assert_eq!(core::mem::offset_of!(AirCell, pressure), 0);
        assert_eq!(core::mem::offset_of!(AirCell, velocity_x), 4);
        assert_eq!(core::mem::offset_of!(AirCell, velocity_y), 8);
        assert_eq!(core::mem::offset_of!(AirCell, ambient_temperature), 12);
        assert_eq!(core::mem::offset_of!(AirDimensions, width), 0);
        assert_eq!(core::mem::offset_of!(AirDimensions, height), 4);
        assert_eq!(core::mem::offset_of!(AirDimensions, count), 8);
        assert_eq!(core::mem::align_of::<ActivityDimensions>(), 4);
        assert_eq!(core::mem::offset_of!(ActivityDimensions, width), 0);
        assert_eq!(core::mem::offset_of!(ActivityDimensions, height), 4);
        assert_eq!(core::mem::offset_of!(ActivityDimensions, count), 8);
        assert_eq!(core::mem::align_of::<ActivitySeed>(), 4);
        assert_eq!(core::mem::offset_of!(ActivitySeed, value), 0);
        assert_eq!(core::mem::align_of::<ActivityMask>(), 4);
        assert_eq!(core::mem::offset_of!(ActivityMask, value), 0);
        assert_eq!(core::mem::align_of::<CompactTile>(), 4);
        assert_eq!(core::mem::offset_of!(CompactTile, tile_index), 0);
        assert_eq!(core::mem::align_of::<IndirectDispatch>(), 4);
        assert_eq!(core::mem::offset_of!(IndirectDispatch, group_count_x), 0);
        assert_eq!(core::mem::offset_of!(IndirectDispatch, group_count_y), 4);
        assert_eq!(core::mem::offset_of!(IndirectDispatch, group_count_z), 8);
        assert_eq!(core::mem::offset_of!(FanTarget, velocity_x), 0);
        assert_eq!(core::mem::offset_of!(FanTarget, velocity_y), 4);
        assert_eq!(core::mem::offset_of!(AirSourceAccumulator, fans), 4);
        assert_eq!(
            core::mem::offset_of!(AirSourceAccumulator, fan_target_sum_x),
            8
        );
        assert_eq!(core::mem::offset_of!(AirSourceAccumulator, fire), 16);
        assert_eq!(
            core::mem::offset_of!(AirSourceAccumulator, freshly_ignited_oil_fire),
            32
        );
        assert_eq!(core::mem::offset_of!(CellAmbientCoupling, cell), 0);
        assert_eq!(
            core::mem::offset_of!(CellAmbientCoupling, energy_to_cell),
            16
        );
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
        assert_eq!(
            core::mem::offset_of!(PresentationPushConstants, field_mode),
            28
        );
        assert_eq!(core::mem::offset_of!(OverlayVertex, atlas_uv), 8);
        assert_eq!(core::mem::offset_of!(OverlayVertex, color_rgba8), 16);
        assert_eq!(
            core::mem::offset_of!(OverlayPushConstants, pixels_per_point),
            16
        );
    }

    #[test]
    fn activity_extents_dimensions_and_reset_command_are_exact() {
        assert_eq!(ACTIVITY_TILE_SIZE, 16);
        assert_eq!(ACTIVITY_TILE_LANES, 8);
        let cases = [
            (0, 0),
            (1, 1),
            (2, 1),
            (15, 1),
            (16, 1),
            (17, 2),
            (31, 2),
            (32, 2),
            (33, 3),
            (u32::MAX, 268_435_456),
        ];
        for (extent, expected) in cases {
            assert_eq!(activity_extent(extent), expected);
        }
        assert_eq!(checked_activity_dimensions(0, 1), None);
        assert_eq!(checked_activity_dimensions(1, 0), None);
        assert_eq!(
            checked_activity_dimensions(1920, 1080),
            Some(ActivityDimensions {
                width: 120,
                height: 68,
                count: 8_160,
            })
        );
        assert_eq!(checked_activity_dimensions(u32::MAX, u32::MAX), None);
        assert_eq!(
            IndirectDispatch::RESET,
            IndirectDispatch {
                group_count_x: 0,
                group_count_y: 1,
                group_count_z: 1,
            }
        );
        assert!(!ActivitySeed::INACTIVE.is_active());
        assert!(ActivitySeed::ACTIVE.is_active());
        assert!(!ActivityMask::INACTIVE.is_active());
        assert!(ActivityMask { value: 8 }.is_active());
    }

    #[test]
    fn activity_matter_mapping_exhaustively_preserves_global_origins() {
        for tile_y in 0..4 {
            for tile_x in 0..4 {
                for partition in 0..4 {
                    for lane_y in 0..ACTIVITY_TILE_LANES {
                        for lane_x in 0..ACTIVITY_TILE_LANES {
                            assert_eq!(
                                activity_matter_origin(tile_x, tile_y, lane_x, lane_y, partition,),
                                [
                                    16 * tile_x + 2 * lane_x + (partition & 1),
                                    16 * tile_y + 2 * lane_y + ((partition >> 1) & 1),
                                ]
                            );
                        }
                    }
                }
            }
        }
        assert_eq!(activity_matter_origin(0, 0, 8, 0, 0), [u32::MAX; 2]);
        assert_eq!(activity_matter_origin(0, 0, 0, 8, 0), [u32::MAX; 2]);
        assert_eq!(activity_matter_origin(0, 0, 0, 0, 4), [u32::MAX; 2]);
        assert_eq!(activity_matter_origin(0, 0, 7, 7, 3), [15, 15]);
    }

    #[test]
    fn activity_heat_mapping_exhaustively_covers_both_tile_halves() {
        for tile_y in 0..3 {
            for tile_x in 0..3 {
                for partition in 0..4 {
                    for half in 0..2 {
                        for lane_y in 0..ACTIVITY_TILE_LANES {
                            for lane_x in 0..ACTIVITY_TILE_LANES {
                                let expected = if partition < 2 {
                                    let first_x = 16 * tile_x + 2 * lane_x + (partition & 1);
                                    let first_y = 16 * tile_y + lane_y + 8 * half;
                                    [first_x, first_y, first_x + 1, first_y]
                                } else {
                                    let first_x = 16 * tile_x + lane_x + 8 * half;
                                    let first_y = 16 * tile_y + 2 * lane_y + (partition & 1);
                                    [first_x, first_y, first_x, first_y + 1]
                                };
                                assert_eq!(
                                    activity_heat_pair(
                                        tile_x, tile_y, lane_x, lane_y, partition, half,
                                    ),
                                    expected
                                );
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(activity_heat_pair(0, 0, 8, 0, 0, 0), [u32::MAX; 4]);
        assert_eq!(activity_heat_pair(0, 0, 0, 8, 0, 0), [u32::MAX; 4]);
        assert_eq!(activity_heat_pair(0, 0, 0, 0, 4, 0), [u32::MAX; 4]);
        assert_eq!(activity_heat_pair(0, 0, 0, 0, 0, 2), [u32::MAX; 4]);
        assert_eq!(activity_heat_pair(0, 0, 7, 7, 1, 1), [15, 15, 16, 15]);
        assert_eq!(activity_heat_pair(0, 0, 7, 7, 3, 1), [15, 15, 15, 16]);
    }

    #[test]
    fn activity_primitives_compare_every_complete_cell_bit() {
        let negative_zero = Cell {
            temperature: -0.0,
            ..Cell::default()
        };
        let positive_zero = Cell {
            temperature: 0.0,
            ..Cell::default()
        };
        assert!(!cell_bits_equal(negative_zero, positive_zero));
        assert!(!cell_bits_equal(
            Cell {
                flags_lifetime: 1,
                ..Cell::default()
            },
            Cell::default()
        ));
        assert!(!cell_bits_equal(
            Cell {
                aux: 1,
                ..Cell::default()
            },
            Cell::default()
        ));

        let invalid_empty = Cell {
            temperature: f32::NAN,
            aux: 0xA5A5_5A5A,
            ..Cell::default()
        };
        assert!(activity_thermal_pair_changes(
            invalid_empty,
            Cell::default()
        ));
        assert!(!activity_thermal_pair_changes(
            Cell::default(),
            Cell::default()
        ));

        let stable = [
            Cell::default(),
            Cell::with_material(MaterialId::Sand),
            Cell::with_material(MaterialId::Wall),
            Cell::with_material(MaterialId::Wall),
        ];
        assert!(!activity_matter_block_changes(
            stable,
            AirCell::default(),
            68,
            0,
            0,
            7,
        ));
        let wind = AirCell {
            velocity_x: -4.0,
            ..AirCell::default()
        };
        assert!(
            (0..512).any(|tick| { activity_matter_block_changes(stable, wind, 68, tick, 0, 7) })
        );
        assert!(
            (0..512).any(|tick| { !activity_matter_block_changes(stable, wind, 68, tick, 0, 7) })
        );
    }

    #[test]
    fn activity_tile_probe_is_exact_for_empty_heat_wind_and_partial_worlds() {
        extern crate std;

        let empty_cells = std::vec![Cell::default(); 16 * 16];
        let mut air = std::vec![AirCell::default(); 4 * 4];
        assert_eq!(
            activity_tile_seed(&empty_cells, &air, 16, 16, 0, 0, 0, 7),
            ActivitySeed::INACTIVE
        );
        assert_eq!(
            activity_tile_seed(&empty_cells, &air, 16, 16, 1, 0, 0, 7),
            ActivitySeed::INACTIVE
        );

        let mut heat_cells = empty_cells.clone();
        heat_cells[0] = Cell {
            temperature: 200.0,
            ..Cell::with_material(MaterialId::Metal)
        };
        heat_cells[1] = Cell {
            temperature: -100.0,
            ..Cell::with_material(MaterialId::Metal)
        };
        assert_eq!(
            activity_tile_seed(&heat_cells, &air, 16, 16, 0, 0, 0, 7),
            ActivitySeed::ACTIVE
        );

        let mut wind_cells = std::vec![Cell::with_material(MaterialId::Wall); 16 * 16];
        wind_cells[4 * 16 + 4] = Cell::default();
        wind_cells[4 * 16 + 5] = Cell::with_material(MaterialId::Sand);
        assert_eq!(
            activity_tile_seed(&wind_cells, &air, 16, 16, 0, 0, 0, 7),
            ActivitySeed::INACTIVE
        );
        air[5] = AirCell {
            velocity_x: -4.0,
            ..AirCell::default()
        };
        let accepted_tick = (0..512)
            .find(|&tick| activity_tile_seed(&wind_cells, &air, 16, 16, 0, 0, tick, 7).is_active())
            .expect("one frozen counter tick must accept wind movement");
        assert!(activity_tile_seed(&wind_cells, &air, 16, 16, 0, 0, accepted_tick, 7,).is_active());

        let extents = [1_u32, 2, 15, 16, 17, 31, 32, 33];
        for height in extents {
            for width in extents {
                let cells = std::vec![Cell::default(); (width * height) as usize];
                let air = std::vec![
                    AirCell::default();
                    (air_extent(width) * air_extent(height)) as usize
                ];
                let dimensions = checked_activity_dimensions(width, height).unwrap();
                for tile_y in 0..dimensions.height {
                    for tile_x in 0..dimensions.width {
                        assert_eq!(
                            activity_tile_seed(&cells, &air, width, height, tile_x, tile_y, 91, 23,),
                            ActivitySeed::INACTIVE
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn activity_halo_is_exact_three_by_three_dilation() {
        extern crate std;

        let dimensions = ActivityDimensions {
            width: 5,
            height: 4,
            count: 20,
        };
        for seed_y in 0..dimensions.height {
            for seed_x in 0..dimensions.width {
                let mut seeds = std::vec![ActivitySeed::INACTIVE; dimensions.count as usize];
                seeds[(seed_y * dimensions.width + seed_x) as usize] = ActivitySeed::ACTIVE;
                for tile_y in 0..dimensions.height {
                    for tile_x in 0..dimensions.width {
                        let expected = tile_x.abs_diff(seed_x) <= 1 && tile_y.abs_diff(seed_y) <= 1;
                        assert_eq!(
                            activity_halo_mask(&seeds, dimensions, tile_x, tile_y).is_active(),
                            expected
                        );
                    }
                }
            }
        }

        let mut exact_or = std::vec![ActivitySeed::INACTIVE; dimensions.count as usize];
        exact_or[0].value = 2;
        exact_or[6].value = 4;
        assert_eq!(activity_halo_mask(&exact_or, dimensions, 0, 0).value, 6);
        assert_eq!(
            activity_halo_mask(&exact_or[..1], dimensions, 1, 1).value,
            2
        );
        assert_eq!(
            activity_halo_mask(&exact_or, dimensions, dimensions.width, 0),
            ActivityMask::INACTIVE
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
            field_mode: FIELD_MODE_MATERIAL,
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
            field_mode: FIELD_MODE_MATERIAL,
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
    fn presentation_field_colors_wall_fan_and_fallback_are_exact() {
        let empty = Cell::default();
        assert_eq!(
            presentation_cell_color(empty, AirCell::default(), FIELD_MODE_MATERIAL),
            [
                12.0 * (1.0 / 255.0),
                15.0 * (1.0 / 255.0),
                20.0 * (1.0 / 255.0),
                1.0,
            ]
        );
        assert_eq!(
            presentation_cell_color(empty, AirCell::default(), 99),
            presentation_cell_color(empty, AirCell::default(), FIELD_MODE_MATERIAL)
        );
        assert_eq!(
            presentation_cell_color(
                empty,
                AirCell {
                    pressure: 8.0,
                    ..AirCell::default()
                },
                FIELD_MODE_PRESSURE,
            ),
            [1.0, 0.0, 0.0, 1.0]
        );
        assert_eq!(
            presentation_cell_color(
                empty,
                AirCell {
                    pressure: -4.0,
                    ..AirCell::default()
                },
                FIELD_MODE_PRESSURE,
            ),
            [0.0, 0.0, 0.5, 1.0]
        );
        assert_eq!(
            presentation_cell_color(
                empty,
                AirCell {
                    pressure: 4.0,
                    velocity_x: -2.0,
                    velocity_y: 4.0,
                    ..AirCell::default()
                },
                FIELD_MODE_VELOCITY,
            ),
            [0.5, 0.5, 1.0, 1.0]
        );
        assert_eq!(
            presentation_cell_color(
                empty,
                AirCell {
                    ambient_temperature: 1000.0,
                    ..AirCell::default()
                },
                FIELD_MODE_AMBIENT_TEMPERATURE,
            ),
            [1.0, 0.5, 0.0, 1.0]
        );
        assert_eq!(
            presentation_cell_color(
                empty,
                AirCell {
                    ambient_temperature: -100.0,
                    ..AirCell::default()
                },
                FIELD_MODE_AMBIENT_TEMPERATURE,
            ),
            [0.0, 0.0, 0.5, 1.0]
        );

        let wall = Cell::with_material(MaterialId::Wall);
        let wall_color = unpack_rgba8(material_metadata_or_inert(wall.material_id).color_rgba8);
        assert_eq!(
            presentation_cell_color(
                wall,
                AirCell {
                    pressure: 8.0,
                    ..AirCell::default()
                },
                FIELD_MODE_PRESSURE,
            ),
            wall_color
        );
        let fan = Cell {
            aux: encode_fan_aux(1.0, 0.0),
            ..wall
        };
        for mode in 0..=FIELD_MODE_AMBIENT_TEMPERATURE {
            assert_eq!(
                presentation_cell_color(fan, AirCell::default(), mode),
                [64.0 * (1.0 / 255.0), 192.0 * (1.0 / 255.0), 1.0, 1.0,]
            );
        }
    }

    #[test]
    fn air_extents_bounds_constants_and_field_modes_are_frozen() {
        assert_eq!(AIR_SCALE, 4);
        assert_eq!(air_extent(0), 0);
        assert_eq!(air_extent(1), 1);
        assert_eq!(air_extent(4), 1);
        assert_eq!(air_extent(5), 2);
        assert_eq!(air_extent(u32::MAX), 1_073_741_824);
        assert_eq!(checked_air_dimensions(0, 4), None);
        assert_eq!(
            checked_air_dimensions(13, 9),
            Some(AirDimensions {
                width: 4,
                height: 3,
                count: 12,
            })
        );
        assert_eq!(checked_air_dimensions(u32::MAX, u32::MAX), None);

        assert_eq!(AIR_PRESSURE_MIN, -32.0);
        assert_eq!(AIR_PRESSURE_MAX, 32.0);
        assert_eq!(AIR_VELOCITY_MIN, -4.0);
        assert_eq!(AIR_VELOCITY_MAX, 4.0);
        assert_eq!(AIR_AMBIENT_TEMPERATURE_MIN, -200.0);
        assert_eq!(AIR_AMBIENT_TEMPERATURE_MAX, 2000.0);
        assert_eq!(AIR_PRESSURE_LOSS.to_bits(), (255.0_f32 / 256.0).to_bits());
        assert_eq!(AIR_VELOCITY_LOSS.to_bits(), (63.0_f32 / 64.0).to_bits());
        assert_eq!(AIR_DIVERGENCE_TO_PRESSURE, 0.25);
        assert_eq!(AIR_PRESSURE_TO_VELOCITY, 0.25);
        assert_eq!(AIR_FIELD_DIFFUSION, 0.03125);
        assert_eq!(AIR_AMBIENT_DIFFUSION, 0.015625);
        assert_eq!(AIR_BACKTRACE_SCALE, 0.125);
        assert_eq!(AIR_ADVECTION_MIX, 0.25);
        assert_eq!(AIR_AMBIENT_HEAT_CAPACITY, 16.0);
        assert_eq!(AIR_OBSTRUCTION_BLOCKED, 1);
        assert_eq!(AIR_OBSTRUCTION_MASK, 1);
        assert_eq!(
            [
                FIELD_MODE_MATERIAL,
                FIELD_MODE_PRESSURE,
                FIELD_MODE_VELOCITY,
                FIELD_MODE_AMBIENT_TEMPERATURE,
            ],
            [0, 1, 2, 3]
        );
        assert_eq!(FAN_COLOR_RGBA8, 0xFFFF_C040);
    }

    #[test]
    fn fan_aux_encoding_obstruction_and_source_accumulation_are_exact() {
        let extremes = encode_fan_aux(-4.0, 127.0 / 32.0);
        assert_eq!(extremes, FAN_AUX_TAG | 0x7F80);
        assert_eq!(
            decode_fan_aux(extremes),
            Some(FanTarget {
                velocity_x: -4.0,
                velocity_y: 127.0 / 32.0,
            })
        );
        assert_eq!(
            decode_fan_aux(encode_fan_aux(1.0 / 64.0, -1.0 / 64.0)),
            Some(FanTarget {
                velocity_x: 1.0 / 32.0,
                velocity_y: -1.0 / 32.0,
            })
        );
        assert_eq!(
            decode_fan_aux(encode_fan_aux(f32::INFINITY, f32::NEG_INFINITY)),
            Some(FanTarget {
                velocity_x: FAN_TARGET_MAX,
                velocity_y: FAN_TARGET_MIN,
            })
        );
        assert_eq!(
            decode_fan_aux(encode_fan_aux(f32::NAN, f32::NAN)),
            Some(FanTarget::default())
        );
        assert_eq!(decode_fan_aux(0x464F_0000), None);
        assert_eq!(fan_target_or_zero(0), FanTarget::default());

        let ordinary_wall = Cell::with_material(MaterialId::Wall);
        let fan_wall = Cell {
            aux: encode_fan_aux(2.0, -1.0),
            ..ordinary_wall
        };
        assert!(cell_obstructs_air(ordinary_wall));
        assert!(!cell_is_fan_wall(ordinary_wall));
        assert!(!cell_obstructs_air(fan_wall));
        assert!(cell_is_fan_wall(fan_wall));

        let mut proposal = Cell::with_material(MaterialId::Fire);
        proposal.flags_lifetime = THERMAL_INITIALIZED | OIL_FIRE_LIFETIME;
        let oil = Cell::with_material(MaterialId::Oil);
        let accumulator = accumulate_air_source(AirSourceAccumulator::default(), oil, proposal);
        assert_eq!(accumulator.fire, 1);
        assert_eq!(accumulator.freshly_ignited_oil_fire, 1);
        let unrelated_fire = Cell {
            flags_lifetime: THERMAL_INITIALIZED | (OIL_FIRE_LIFETIME + 1),
            ..Cell::with_material(MaterialId::Fire)
        };
        let accumulator = accumulate_air_source(accumulator, unrelated_fire, proposal);
        assert_eq!(accumulator.fire, 2);
        assert_eq!(accumulator.freshly_ignited_oil_fire, 1);
        let accumulator = accumulate_air_source(accumulator, fan_wall, fan_wall);
        assert_eq!(accumulator.fans, 1);
        assert_eq!(accumulator.fan_target_sum_x, 2.0);
        assert_eq!(accumulator.fan_target_sum_y, -1.0);
        let accumulator = accumulate_air_source(accumulator, ordinary_wall, ordinary_wall);
        assert_eq!(accumulator.ordinary_walls, 1);
    }

    #[test]
    fn air_repair_sources_fans_obstruction_and_boundaries_are_exact() {
        assert_eq!(repair_air_pressure(f32::NAN).to_bits(), 0.0_f32.to_bits());
        assert_eq!(
            repair_air_pressure(f32::INFINITY).to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            repair_air_velocity(f32::NEG_INFINITY).to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(repair_air_ambient_temperature(3000.0), 2000.0);
        assert_eq!(repair_air_pressure(-40.0), -32.0);
        assert_eq!(repair_air_velocity(5.0), 4.0);
        assert!(!air_cell_is_valid(AirCell {
            pressure: f32::NAN,
            ..AirCell::default()
        }));
        assert!(air_cell_is_valid(AirCell {
            pressure: -32.0,
            velocity_x: 4.0,
            velocity_y: -4.0,
            ambient_temperature: 2000.0,
        }));

        let input = AirCell {
            pressure: 1.0,
            velocity_x: 0.0,
            velocity_y: 1.0,
            ambient_temperature: 50.0,
        };
        let sources = AirSourceAccumulator {
            fans: 2,
            fan_target_sum_x: 6.0,
            fan_target_sum_y: -2.0,
            fire: 1,
            smoke: 1,
            steam: 1,
            lava: 1,
            freshly_ignited_oil_fire: 1,
            ..AirSourceAccumulator::default()
        };
        assert_eq!(
            update_air_sources(input, sources, false),
            AirCell {
                pressure: 1.0 + 2.0 / 1024.0 + 2.0 / 4096.0 + 0.5,
                velocity_x: 0.75,
                velocity_y: 0.5,
                ambient_temperature: 50.0,
            }
        );

        let blocked = update_air_sources(
            input,
            AirSourceAccumulator {
                ordinary_walls: 1,
                fans: 1,
                fan_target_sum_x: 4.0,
                freshly_ignited_oil_fire: 16,
                ..AirSourceAccumulator::default()
            },
            false,
        );
        assert_eq!(
            blocked,
            AirCell {
                ambient_temperature: 50.0,
                ..AirCell::default()
            }
        );
        assert_eq!(update_air_sources(input, sources, true), AirCell::default());

        let fan_only = AirSourceAccumulator {
            fans: 1,
            fan_target_sum_x: 3.0,
            fan_target_sum_y: -2.0,
            ..AirSourceAccumulator::default()
        };
        let mut fan_state = AirCell::default();
        let mut prior_distance = 5.0;
        for _ in 0..64 {
            fan_state = update_air_sources(fan_state, fan_only, false);
            let distance = (3.0 - fan_state.velocity_x).abs() + (-2.0 - fan_state.velocity_y).abs();
            assert!(distance <= prior_distance);
            prior_distance = distance;
        }
        assert_close(fan_state.velocity_x, 3.0, 1.0e-6);
        assert_close(fan_state.velocity_y, -2.0, 1.0e-6);
    }

    #[test]
    fn split_pressure_velocity_wall_and_buoyancy_vectors_are_exact() {
        let center = AirCell {
            pressure: 4.0,
            velocity_x: 1.0,
            velocity_y: 2.0,
            ambient_temperature: 400.0,
        };
        let neighbors = [
            AirCell {
                pressure: 2.0,
                velocity_y: 1.0,
                ..AirCell::default()
            },
            AirCell {
                pressure: 8.0,
                velocity_x: 2.0,
                ..AirCell::default()
            },
            AirCell {
                pressure: 10.0,
                velocity_y: 3.0,
                ..AirCell::default()
            },
            AirCell {
                pressure: 0.0,
                velocity_x: -2.0,
                ..AirCell::default()
            },
        ];
        let pressure = update_air_pressure(center, neighbors, AIR_NEIGHBOR_ALL, 0, false, false);
        assert_eq!(pressure.pressure, 3.234375);
        assert_eq!(pressure.velocity_x, 1.0);
        assert_eq!(pressure.velocity_y, 2.0);
        assert_eq!(pressure.ambient_temperature, 400.0);

        let velocity = update_air_velocity(center, neighbors, AIR_NEIGHBOR_ALL, 0, false, false);
        assert_eq!(velocity.velocity_x, -0.015625);
        assert_close(velocity.velocity_y, 0.95875, 1.0e-7);
        assert_eq!(velocity.pressure, center.pressure);

        let blocked_east = update_air_velocity(
            center,
            neighbors,
            AIR_NEIGHBOR_ALL,
            AIR_NEIGHBOR_EAST,
            false,
            false,
        );
        assert_eq!(blocked_east.velocity_x.to_bits(), 0.0_f32.to_bits());
        assert_close(blocked_east.velocity_y, 0.95875, 1.0e-7);
        assert_eq!(
            update_air_pressure(center, neighbors, AIR_NEIGHBOR_ALL, 0, true, false,),
            AirCell {
                ambient_temperature: 400.0,
                ..AirCell::default()
            }
        );
        assert_eq!(
            update_air_velocity(center, neighbors, AIR_NEIGHBOR_ALL, 0, false, true,),
            AirCell::default()
        );

        let hot = update_air_velocity(
            AirCell {
                ambient_temperature: 2000.0,
                ..AirCell::default()
            },
            [AirCell::default(); 4],
            AIR_NEIGHBOR_ALL,
            0,
            false,
            false,
        );
        let cold = update_air_velocity(
            AirCell {
                ambient_temperature: -200.0,
                ..AirCell::default()
            },
            [AirCell::default(); 4],
            AIR_NEIGHBOR_ALL,
            0,
            false,
            false,
        );
        assert_eq!(hot.velocity_y, -0.01);
        assert_eq!(cold.velocity_y, 0.005);
    }

    #[test]
    fn air_transport_diffusion_bilinear_masks_and_boundary_are_exact() {
        let mut diffusion = [AirCell::default(); 9];
        diffusion[4] = AirCell {
            pressure: 8.0,
            ambient_temperature: 160.0,
            ..AirCell::default()
        };
        let diffused = update_air_transport(diffusion, 0x1FF, 0, false, false);
        assert_eq!(diffused.pressure, 7.0);
        assert_eq!(diffused.ambient_temperature, 152.5);

        let mut advected = [AirCell {
            velocity_x: 4.0,
            velocity_y: 4.0,
            ..AirCell::default()
        }; 9];
        advected[0].ambient_temperature = 100.0;
        let mixed = update_air_transport(advected, 0x1FF, 0, false, false);
        assert_eq!(mixed.velocity_x, 4.0);
        assert_eq!(mixed.velocity_y, 4.0);
        assert_eq!(mixed.ambient_temperature, 6.25);
        let invalid_northwest = update_air_transport(advected, 0x1FF & !(1 << 0), 0, false, false);
        assert_eq!(invalid_northwest.ambient_temperature, 0.0);
        let blocked_northwest = update_air_transport(advected, 0x1FF, 1 << 0, false, false);
        assert_eq!(blocked_northwest.ambient_temperature, 0.0);
        assert_eq!(
            update_air_transport(advected, 0x1FF, 0, false, true),
            AirCell::default()
        );
        assert_eq!(
            update_air_transport(advected, 0x1FF, 0, true, false),
            AirCell::default()
        );
    }

    #[test]
    #[allow(clippy::assertions_on_constants)] // The test deliberately freezes public coefficients.
    fn split_solver_jury_and_convex_stability_inequalities_are_strict() {
        let determinant = AIR_PRESSURE_LOSS * AIR_VELOCITY_LOSS;
        assert!(1.0 - determinant > 0.0);
        for wave_number_squared in [0.0_f32, 2.0] {
            let trace = AIR_PRESSURE_LOSS + AIR_VELOCITY_LOSS
                - AIR_DIVERGENCE_TO_PRESSURE * AIR_PRESSURE_TO_VELOCITY * wave_number_squared;
            assert!(1.0 - trace + determinant > 0.0);
            assert!(1.0 + trace + determinant > 0.0);
        }
        assert!(AIR_FIELD_DIFFUSION > 0.0 && AIR_FIELD_DIFFUSION < 0.25);
        assert!(AIR_AMBIENT_DIFFUSION > 0.0 && AIR_AMBIENT_DIFFUSION < 0.25);
        assert!(AIR_ADVECTION_MIX > 0.0 && AIR_ADVECTION_MIX < 1.0);
        assert!(
            AIR_DIVERGENCE_TO_PRESSURE * AIR_PRESSURE_TO_VELOCITY * 2.0
                < (1.0 + AIR_PRESSURE_LOSS) * (1.0 + AIR_VELOCITY_LOSS)
        );

        let rejected_determinant = 0.995_f32 * 0.98 + 0.20 * 0.25 * 2.0;
        assert!(rejected_determinant > 1.0);
    }

    #[test]
    fn split_solver_quiescence_and_worst_modes_are_bounded_for_100k_ticks() {
        let mut quiescent = [AirCell::default(); 16];
        let mut checkerboard = [AirCell::default(); 16];
        let mut diagonal = [AirCell::default(); 16];
        let diagonal_phase = [0.0_f32, 1.0, 0.0, -1.0];
        for y in 0..4 {
            for x in 0..4 {
                let index = y * 4 + x;
                checkerboard[index].pressure = if (x + y) & 1 == 0 { 8.0 } else { -8.0 };
                let phase = diagonal_phase[(x + y) & 3];
                diagonal[index] = AirCell {
                    pressure: 8.0 * phase,
                    velocity_x: phase,
                    velocity_y: phase,
                    ambient_temperature: 100.0 * phase,
                };
            }
        }
        for tick in 0..100_000 {
            quiescent = periodic_air_tick(quiescent);
            checkerboard = periodic_air_tick(checkerboard);
            diagonal = periodic_air_tick(diagonal);
            if tick % 1000 == 0 {
                for field in [checkerboard, diagonal] {
                    for cell in field {
                        assert!(air_cell_is_valid(cell));
                    }
                }
            }
        }
        for cell in quiescent {
            assert_eq!(cell.pressure.to_bits(), 0.0_f32.to_bits());
            assert_eq!(cell.velocity_x.to_bits(), 0.0_f32.to_bits());
            assert_eq!(cell.velocity_y.to_bits(), 0.0_f32.to_bits());
            assert_eq!(cell.ambient_temperature.to_bits(), 0.0_f32.to_bits());
        }
        assert!(maximum_air_magnitude(checkerboard) < 0.001);
        let mut diagonal_flow = 0.0_f32;
        let mut diagonal_ambient = 0.0_f32;
        for cell in diagonal {
            diagonal_flow = diagonal_flow.max(cell.pressure.abs());
            diagonal_flow = diagonal_flow.max(cell.velocity_x.abs());
            diagonal_flow = diagonal_flow.max(cell.velocity_y.abs());
            diagonal_ambient = diagonal_ambient.max(cell.ambient_temperature.abs());
        }
        assert!(diagonal_flow < 0.1, "diagonal flow {diagonal_flow}");
        assert!(
            diagonal_ambient < 50.0,
            "diagonal ambient {diagonal_ambient}"
        );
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
    fn ambient_coupling_known_answer_conserves_energy_and_skips_legacy_defaults() {
        let metal = Cell {
            flags_lifetime: 0x1555_0000,
            temperature: 100.0,
            aux: 0xCAFE_BABE,
            ..Cell::with_material(MaterialId::Metal)
        };
        let coupled = couple_cell_to_ambient(metal, 0.0);
        assert_eq!(coupled.cell.temperature, 99.804_69);
        assert_eq!(coupled.energy_to_cell, -0.097_656_25);
        assert_eq!(coupled.cell.material_id, metal.material_id);
        assert_eq!(coupled.cell.flags_lifetime, metal.flags_lifetime);
        assert_eq!(coupled.cell.aux, metal.aux);
        let air = update_air_after_coupling(AirCell::default(), coupled.energy_to_cell);
        assert_eq!(air.ambient_temperature, 0.006_103_515_6);
        let before_energy = 0.5 * metal.temperature;
        let after_energy =
            AIR_AMBIENT_HEAT_CAPACITY * air.ambient_temperature + 0.5 * coupled.cell.temperature;
        assert_eq!(before_energy, after_energy);

        let mut cells = [metal; 16];
        let materials = [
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
            MaterialId::Metal,
            MaterialId::Water,
            MaterialId::Fire,
            MaterialId::Lava,
        ];
        let ambient = 50.0;
        for index in 0..16 {
            cells[index] = Cell {
                temperature: -150.0 + index as f32 * 120.0,
                aux: index as u32,
                ..Cell::with_material(materials[index])
            };
        }
        let mut before = AIR_AMBIENT_HEAT_CAPACITY * ambient;
        let mut magnitude = AIR_AMBIENT_HEAT_CAPACITY * ambient.abs();
        let mut energy_to_cells = 0.0;
        let mut updated = cells;
        for index in 0..16 {
            let properties = thermal_properties_or_inert(cells[index].material_id);
            before += properties.heat_capacity * cells[index].temperature;
            magnitude += properties.heat_capacity * cells[index].temperature.abs();
            let result = couple_cell_to_ambient(cells[index], ambient);
            let minimum = if cells[index].temperature < ambient {
                cells[index].temperature
            } else {
                ambient
            };
            let maximum = if cells[index].temperature > ambient {
                cells[index].temperature
            } else {
                ambient
            };
            assert!(result.cell.temperature >= minimum);
            assert!(result.cell.temperature <= maximum);
            updated[index] = result.cell;
            energy_to_cells += result.energy_to_cell;
        }
        let coupled_air = update_air_after_coupling(
            AirCell {
                ambient_temperature: ambient,
                ..AirCell::default()
            },
            energy_to_cells,
        );
        let mut after = AIR_AMBIENT_HEAT_CAPACITY * coupled_air.ambient_temperature;
        for cell in updated {
            let properties = thermal_properties_or_inert(cell.material_id);
            after += properties.heat_capacity * cell.temperature;
        }
        let error_bound = 128.0 * f32::EPSILON * magnitude.max(1.0);
        assert_close(after, before, error_bound);

        let legacy_smoke = Cell {
            material_id: MaterialId::Smoke as u32,
            flags_lifetime: 0x1555_0000,
            temperature: -123.0,
            aux: 77,
        };
        assert_eq!(
            couple_cell_to_ambient(legacy_smoke, 1000.0),
            CellAmbientCoupling {
                cell: legacy_smoke,
                energy_to_cell: 0.0,
            }
        );
    }

    #[test]
    fn pressure_shifted_water_steam_thresholds_and_no_bath_are_exact() {
        for (pressure, boiling, condensation) in
            [(-32.0, 16.0, 14.0), (0.0, 80.0, 78.0), (32.0, 144.0, 142.0)]
        {
            assert_eq!(water_boiling_temperature(pressure), boiling);
            assert_eq!(steam_condensation_temperature(pressure), condensation);
            let boiled = evaluate_thermal_cell_at_pressure(
                temperature_cell(MaterialId::Water, boiling),
                [Cell::default(); 4],
                0,
                pressure,
            );
            assert_eq!(boiled.cell.material(), Some(MaterialId::Steam));
            assert_eq!(boiled.cell.temperature, boiling);
            let retained_water = evaluate_thermal_cell_at_pressure(
                temperature_cell(MaterialId::Water, boiling - 0.001),
                [Cell::default(); 4],
                0,
                pressure,
            );
            assert_eq!(retained_water.cell.material(), Some(MaterialId::Water));
            assert_eq!(retained_water.cell.temperature, boiling - 0.001);

            let condensed = evaluate_thermal_cell_at_pressure(
                temperature_cell(MaterialId::Steam, condensation),
                [Cell::default(); 4],
                0,
                pressure,
            );
            assert_eq!(condensed.cell.material(), Some(MaterialId::Water));
            assert_eq!(condensed.cell.temperature, condensation);
            let retained_steam = evaluate_thermal_cell_at_pressure(
                temperature_cell(MaterialId::Steam, condensation + 0.001),
                [Cell::default(); 4],
                0,
                pressure,
            );
            assert_eq!(retained_steam.cell.material(), Some(MaterialId::Steam));
            assert_eq!(retained_steam.cell.temperature, condensation + 0.001);
        }
        assert_eq!(water_boiling_temperature(f32::INFINITY), 80.0);
        assert_eq!(steam_condensation_temperature(f32::NAN), 78.0);

        let metal = temperature_cell(MaterialId::Metal, 100.0);
        assert_eq!(
            evaluate_thermal_cell_at_pressure(metal, [Cell::default(); 4], 0, 0.0)
                .cell
                .temperature,
            100.0
        );
        assert_eq!(
            evaluate_thermal_cell(metal, [Cell::default(); 4], 0)
                .cell
                .temperature,
            100.0 * THERMAL_BATH_FACTOR
        );
        let lava = evaluate_thermal_cell_at_pressure(
            temperature_cell(MaterialId::Stone, 1080.0),
            [Cell::default(); 4],
            0,
            32.0,
        );
        assert_eq!(lava.cell.material(), Some(MaterialId::Lava));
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
    fn air_matter_coefficients_thresholds_domains_and_order_are_exact() {
        let expected = [
            (MaterialId::Empty, 0.0),
            (MaterialId::Wall, 0.0),
            (MaterialId::Sand, 0.4),
            (MaterialId::Stone, 0.0),
            (MaterialId::Metal, 0.0),
            (MaterialId::Water, 0.6),
            (MaterialId::Oil, 0.6),
            (MaterialId::Smoke, 0.9),
            (MaterialId::Steam, 1.0),
            (MaterialId::Fire, 0.9),
            (MaterialId::Wood, 0.0),
            (MaterialId::Ice, 0.0),
            (MaterialId::Lava, 0.3),
            (MaterialId::Spark, 0.0),
        ];
        for (material, coefficient) in expected {
            assert_eq!(material_air_advection(material as u32), coefficient);
        }
        assert_eq!(material_air_advection(99), 0.0);
        assert_eq!(
            air_matter_advection_threshold(MaterialId::Sand as u32, 4.0),
            51
        );
        assert_eq!(
            air_matter_advection_threshold(MaterialId::Water as u32, 4.0),
            76
        );
        assert_eq!(
            air_matter_advection_threshold(MaterialId::Smoke as u32, 4.0),
            115
        );
        assert_eq!(
            air_matter_advection_threshold(MaterialId::Steam as u32, 4.0),
            128
        );
        assert_eq!(
            air_matter_advection_threshold(MaterialId::Lava as u32, 4.0),
            38
        );
        assert_eq!(
            air_matter_advection_threshold(MaterialId::Steam as u32, f32::INFINITY),
            0
        );

        assert_eq!(counter_hash(AIR_MATTER_AXIS_ORDER_DOMAIN), 556_574_340);
        assert_eq!(counter_hash(AIR_MATTER_X_TOP_DOMAIN), 2_946_752_163);
        assert_eq!(counter_hash(AIR_MATTER_X_BOTTOM_DOMAIN), 38_854_811);
        assert_eq!(counter_hash(AIR_MATTER_Y_LEFT_DOMAIN), 422_949_957);
        assert_eq!(counter_hash(AIR_MATTER_Y_RIGHT_DOMAIN), 1_218_284_780);
        let axis_order = counter_hash(5 ^ AIR_MATTER_AXIS_ORDER_DOMAIN);
        assert_eq!(axis_order & 1, 0);
        assert_eq!((axis_order >> 1) & 1, 0);
        assert_eq!((axis_order >> 2) & 1, 1);
        assert_eq!(counter_hash(5 ^ AIR_MATTER_X_TOP_DOMAIN) & 255, 54);
        assert_eq!(counter_hash(5 ^ AIR_MATTER_X_BOTTOM_DOMAIN) & 255, 186);
        assert_eq!(counter_hash(5 ^ AIR_MATTER_Y_LEFT_DOMAIN) & 255, 15);
        assert_eq!(counter_hash(5 ^ AIR_MATTER_Y_RIGHT_DOMAIN) & 255, 181);
    }

    #[test]
    fn air_matter_vectors_preserve_payloads_order_and_liquid_restrictions() {
        let water = tagged_cell(MaterialId::Water, 1);
        let empty = tagged_cell(MaterialId::Empty, 2);
        let wall0 = tagged_cell(MaterialId::Wall, 3);
        let wall1 = tagged_cell(MaterialId::Wall, 4);
        let horizontal = update_matter_block_with_air(
            [water, empty, wall0, wall1],
            5,
            AirCell {
                velocity_x: 4.0,
                ..AirCell::default()
            },
        );
        assert_eq!(horizontal, [empty, water, wall0, wall1]);

        let tied_axes = update_matter_block_with_air(
            [water, empty, tagged_cell(MaterialId::Empty, 5), wall1],
            5,
            AirCell {
                velocity_x: 4.0,
                velocity_y: 4.0,
                ..AirCell::default()
            },
        );
        assert_eq!(tied_axes[1], water);
        assert_eq!(tied_axes[0], empty);

        let fire = tagged_cell(MaterialId::Fire, 6);
        let smoke = tagged_cell(MaterialId::Smoke, 7);
        let gas = update_matter_block_with_air(
            [fire, smoke, wall0, wall1],
            5,
            AirCell {
                velocity_x: 4.0,
                ..AirCell::default()
            },
        );
        assert_eq!(gas[0], smoke);
        assert_eq!(gas[1], fire);
        let forbidden_gas = [smoke, fire, wall0, wall1];
        assert_eq!(
            update_matter_block_with_air(
                forbidden_gas,
                5,
                AirCell {
                    velocity_x: 4.0,
                    ..AirCell::default()
                },
            ),
            forbidden_gas
        );

        let oil = tagged_cell(MaterialId::Oil, 8);
        let liquid_pair = [water, oil, wall0, wall1];
        assert_eq!(
            update_matter_block_with_air(
                liquid_pair,
                5,
                AirCell {
                    velocity_x: 4.0,
                    ..AirCell::default()
                },
            ),
            liquid_pair
        );
        let sealed_shaft = [water, wall0, oil, wall1];
        assert_eq!(
            update_matter_block_with_air(
                sealed_shaft,
                5,
                AirCell {
                    velocity_y: 4.0,
                    ..AirCell::default()
                },
            ),
            sealed_shaft
        );
        let stable_layer = [oil, oil, water, water];
        assert_eq!(
            update_matter_block_with_air(
                stable_layer,
                5,
                AirCell {
                    velocity_y: 4.0,
                    ..AirCell::default()
                },
            ),
            stable_layer
        );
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
                assert_eq!(
                    update_matter_block_with_air(block, random, AirCell::default()),
                    updated
                );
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

                let wind_updated = update_matter_block_with_air(
                    block,
                    random,
                    AirCell {
                        velocity_x: 4.0,
                        velocity_y: -4.0,
                        ..AirCell::default()
                    },
                );
                for original in block {
                    assert_eq!(
                        wind_updated
                            .iter()
                            .filter(|&&cell| cell == original)
                            .count(),
                        1
                    );
                }
                for position in 0..4 {
                    let behavior = metadata_for_cell(block[position]).behavior;
                    if behavior == MaterialBehavior::Solid as u32 || behavior == u32::MAX {
                        assert_eq!(wind_updated[position], block[position]);
                    }
                }
                for column in 0..2 {
                    let below = column + 2;
                    let vertically_transposed = is_liquid(block[column])
                        && is_liquid(block[below])
                        && wind_updated[column] == block[below]
                        && wind_updated[below] == block[column];
                    assert!(!vertically_transposed);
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

    fn periodic_air_tick(input: [AirCell; 16]) -> [AirCell; 16] {
        let mut pressure = [AirCell::default(); 16];
        for y in 0..4_i32 {
            for x in 0..4_i32 {
                let index = periodic_index(x, y);
                pressure[index] = update_air_pressure(
                    input[index],
                    [
                        input[periodic_index(x, y - 1)],
                        input[periodic_index(x + 1, y)],
                        input[periodic_index(x, y + 1)],
                        input[periodic_index(x - 1, y)],
                    ],
                    AIR_NEIGHBOR_ALL,
                    0,
                    false,
                    false,
                );
            }
        }
        let mut velocity = [AirCell::default(); 16];
        for y in 0..4_i32 {
            for x in 0..4_i32 {
                let index = periodic_index(x, y);
                velocity[index] = update_air_velocity(
                    pressure[index],
                    [
                        pressure[periodic_index(x, y - 1)],
                        pressure[periodic_index(x + 1, y)],
                        pressure[periodic_index(x, y + 1)],
                        pressure[periodic_index(x - 1, y)],
                    ],
                    AIR_NEIGHBOR_ALL,
                    0,
                    false,
                    false,
                );
            }
        }
        let mut output = [AirCell::default(); 16];
        for y in 0..4_i32 {
            for x in 0..4_i32 {
                let mut stencil = [AirCell::default(); 9];
                let mut stencil_index = 0;
                for offset_y in -1..=1 {
                    for offset_x in -1..=1 {
                        stencil[stencil_index] =
                            velocity[periodic_index(x + offset_x, y + offset_y)];
                        stencil_index += 1;
                    }
                }
                output[periodic_index(x, y)] =
                    update_air_transport(stencil, 0x1FF, 0, false, false);
            }
        }
        output
    }

    fn periodic_index(x: i32, y: i32) -> usize {
        (y.rem_euclid(4) * 4 + x.rem_euclid(4)) as usize
    }

    fn maximum_air_magnitude(field: [AirCell; 16]) -> f32 {
        let mut maximum = 0.0_f32;
        for cell in field {
            maximum = maximum.max(cell.pressure.abs());
            maximum = maximum.max(cell.velocity_x.abs());
            maximum = maximum.max(cell.velocity_y.abs());
            maximum = maximum.max(cell.ambient_temperature.abs());
        }
        maximum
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
