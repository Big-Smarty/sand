//! Bounded, versioned persistence for complete simulation worlds.
//!
//! The format is deliberately independent of Rust layout and host endianness.
//! Version 2 has a fixed 88-byte header followed by one 16-byte little-endian
//! record per row-major [`Cell`] and one per canonical coarse [`AirCell`]. A
//! CRC-32 covers the complete file. Version 1 Cell-only saves remain readable
//! and migrate to a zeroed derived air field.

use std::{
    fs::{self, File, OpenOptions},
    io::{self, Read, Write},
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

pub use sand_shared::AIR_SCALE;
use sand_shared::{
    AIR_AMBIENT_TEMPERATURE_MAX, AIR_AMBIENT_TEMPERATURE_MIN, AIR_CELL_BYTES, AIR_PRESSURE_MAX,
    AIR_PRESSURE_MIN, AIR_VELOCITY_MAX, AIR_VELOCITY_MIN, AirCell, CELL_BYTES, Cell, MaterialId,
    air_cell_is_valid, checked_air_dimensions,
};
use thiserror::Error;

const MAGIC: [u8; 8] = *b"SANDSAV\0";
const VERSION_V1: u16 = 1;
const VERSION: u16 = 2;
const HEADER_BYTES_V1: usize = 56;
const HEADER_BYTES: usize = 88;
const CHECKSUM_OFFSET: usize = 48;
const RESERVED0_OFFSET: usize = 52;
const AIR_SCALE_OFFSET: usize = 56;
const AIR_WIDTH_OFFSET: usize = 60;
const AIR_HEIGHT_OFFSET: usize = 64;
const RESERVED1_OFFSET: usize = 68;
const AIR_COUNT_OFFSET: usize = 72;
const AIR_PAYLOAD_BYTES_OFFSET: usize = 80;
static TEMP_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Resource bounds applied before a decoder allocates either persisted payload.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SaveLimits {
    /// Largest accepted width in cells.
    pub max_width: u32,
    /// Largest accepted height in cells.
    pub max_height: u32,
    /// Largest accepted total cell count.
    pub max_cells: u64,
}

impl Default for SaveLimits {
    fn default() -> Self {
        Self {
            max_width: 16_384,
            max_height: 16_384,
            max_cells: 16_777_216,
        }
    }
}

/// A validated, complete simulation state suitable for persistence or restore.
#[derive(Clone, Debug, PartialEq)]
pub struct Snapshot {
    width: u32,
    height: u32,
    seed: u32,
    tick: u32,
    cells: Vec<Cell>,
    air_width: u32,
    air_height: u32,
    air_cells: Vec<AirCell>,
}

impl Snapshot {
    /// Validates and constructs a snapshot under the default resource bounds.
    pub fn new(
        width: u32,
        height: u32,
        seed: u32,
        tick: u32,
        cells: Vec<Cell>,
    ) -> Result<Self, PersistenceError> {
        Self::with_limits(width, height, seed, tick, cells, SaveLimits::default())
    }

    /// Validates and constructs a snapshot under caller-provided bounds.
    pub fn with_limits(
        width: u32,
        height: u32,
        seed: u32,
        tick: u32,
        cells: Vec<Cell>,
        limits: SaveLimits,
    ) -> Result<Self, PersistenceError> {
        validate_shape(width, height, cells.len() as u64, limits)?;
        validate_cells(&cells)?;
        let (air_width, air_height, air_count) = derived_air_shape(width, height)?;
        let air_count = usize::try_from(air_count)
            .map_err(|_| PersistenceError::InvalidHeader("air count does not fit address space"))?;
        Ok(Self {
            width,
            height,
            seed,
            tick,
            cells,
            air_width,
            air_height,
            air_cells: vec![AirCell::default(); air_count],
        })
    }

    /// Validates and constructs a snapshot with canonical coarse air under the
    /// default resource bounds.
    pub fn new_with_air(
        width: u32,
        height: u32,
        seed: u32,
        tick: u32,
        cells: Vec<Cell>,
        air_cells: Vec<AirCell>,
    ) -> Result<Self, PersistenceError> {
        Self::with_air_and_limits(
            width,
            height,
            seed,
            tick,
            cells,
            air_cells,
            SaveLimits::default(),
        )
    }

    /// Validates and constructs a snapshot with canonical coarse air under
    /// caller-provided resource bounds.
    pub fn with_air_and_limits(
        width: u32,
        height: u32,
        seed: u32,
        tick: u32,
        cells: Vec<Cell>,
        air_cells: Vec<AirCell>,
        limits: SaveLimits,
    ) -> Result<Self, PersistenceError> {
        validate_shape(width, height, cells.len() as u64, limits)?;
        validate_cells(&cells)?;
        let (air_width, air_height, air_count) = derived_air_shape(width, height)?;
        validate_air_count(air_width, air_height, air_count, air_cells.len() as u64)?;
        validate_air_cells(&air_cells)?;
        Ok(Self {
            width,
            height,
            seed,
            tick,
            cells,
            air_width,
            air_height,
            air_cells,
        })
    }

    /// World width in cells.
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// World height in cells.
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Counter-random seed used by the simulation.
    pub const fn seed(&self) -> u32 {
        self.seed
    }

    /// Next simulation tick to execute after restoring this state.
    pub const fn tick(&self) -> u32 {
        self.tick
    }

    /// Complete row-major cells, including every payload field.
    pub fn cells(&self) -> &[Cell] {
        &self.cells
    }

    /// Derived canonical coarse-air width.
    pub const fn air_width(&self) -> u32 {
        self.air_width
    }

    /// Derived canonical coarse-air height.
    pub const fn air_height(&self) -> u32 {
        self.air_height
    }

    /// Complete canonical row-major coarse atmospheric cells.
    pub fn air_cells(&self) -> &[AirCell] {
        &self.air_cells
    }

    /// Consumes the snapshot and returns its complete row-major cells.
    pub fn into_cells(self) -> Vec<Cell> {
        self.cells
    }

    /// Consumes the snapshot and returns both complete row-major payloads.
    pub fn into_parts(self) -> (Vec<Cell>, Vec<AirCell>) {
        (self.cells, self.air_cells)
    }
}

/// A save-format, validation, or filesystem failure.
#[derive(Debug, Error)]
pub enum PersistenceError {
    /// The input does not start with the save-format magic bytes.
    #[error("invalid save magic")]
    InvalidMagic,
    /// The save uses a newer or otherwise unsupported version.
    #[error("unsupported save version {0}")]
    UnsupportedVersion(u16),
    /// A fixed header field is invalid or inconsistent.
    #[error("invalid save header: {0}")]
    InvalidHeader(&'static str),
    /// The input length is inconsistent with its declared payload.
    #[error("invalid save length: expected {expected} bytes, found {actual}")]
    InvalidLength {
        /// Length implied by the validated header.
        expected: u64,
        /// Actual input length.
        actual: u64,
    },
    /// A file exceeds the largest byte count allowed by the configured limits.
    #[error("save file is too large: limit {limit} bytes, found at least {actual}")]
    FileTooLarge {
        /// Largest accepted total file length.
        limit: u64,
        /// Observed length, or the bounded read length proving excess data.
        actual: u64,
    },
    /// The grid is empty, inconsistent, overflowing, or above configured bounds.
    #[error("invalid or unbounded save dimensions {width}x{height} ({cells} cells)")]
    InvalidDimensions {
        /// Declared width.
        width: u32,
        /// Declared height.
        height: u32,
        /// Declared or supplied cell count.
        cells: u64,
    },
    /// A cell contains a material identifier outside the stable ABI.
    #[error("cell {index} has invalid material identifier {material_id}")]
    InvalidMaterial {
        /// Row-major cell index.
        index: usize,
        /// Rejected material identifier.
        material_id: u32,
    },
    /// A cell contains NaN or infinite temperature state.
    #[error("cell {index} has non-finite temperature bits {bits:#010x}")]
    NonFiniteTemperature {
        /// Row-major cell index.
        index: usize,
        /// Exact rejected IEEE-754 bits.
        bits: u32,
    },
    /// A coarse atmospheric component contains NaN or infinity.
    #[error("air cell {index} has non-finite {component} bits {bits:#010x}")]
    NonFiniteAirComponent {
        /// Row-major coarse-air index.
        index: usize,
        /// Rejected component name.
        component: &'static str,
        /// Exact rejected IEEE-754 bits.
        bits: u32,
    },
    /// A finite coarse atmospheric component is outside its frozen bounds.
    #[error("air cell {index} has out-of-range {component} bits {bits:#010x}")]
    OutOfRangeAirComponent {
        /// Row-major coarse-air index.
        index: usize,
        /// Rejected component name.
        component: &'static str,
        /// Exact rejected IEEE-754 bits.
        bits: u32,
    },
    /// The stored checksum does not match the complete save contents.
    #[error("save checksum mismatch")]
    ChecksumMismatch,
    /// A filesystem operation failed.
    #[error("save I/O failed: {0}")]
    Io(#[from] io::Error),
}

/// Encodes a validated snapshot as the current little-endian save version.
pub fn encode(snapshot: &Snapshot) -> Result<Vec<u8>, PersistenceError> {
    validate_shape(
        snapshot.width,
        snapshot.height,
        snapshot.cells.len() as u64,
        SaveLimits::default(),
    )?;
    validate_cells(&snapshot.cells)?;
    let (air_width, air_height, air_count) = derived_air_shape(snapshot.width, snapshot.height)?;
    if snapshot.air_width != air_width || snapshot.air_height != air_height {
        return Err(PersistenceError::InvalidHeader("air extents"));
    }
    validate_air_count(
        air_width,
        air_height,
        air_count,
        snapshot.air_cells.len() as u64,
    )?;
    validate_air_cells(&snapshot.air_cells)?;

    let cell_payload_len = (snapshot.cells.len() as u64)
        .checked_mul(CELL_BYTES as u64)
        .ok_or(PersistenceError::InvalidHeader(
            "cell payload length overflow",
        ))?;
    let air_payload_len = (snapshot.air_cells.len() as u64)
        .checked_mul(AIR_CELL_BYTES as u64)
        .ok_or(PersistenceError::InvalidHeader(
            "air payload length overflow",
        ))?;
    let total_len = (HEADER_BYTES as u64)
        .checked_add(cell_payload_len)
        .and_then(|length| length.checked_add(air_payload_len))
        .ok_or(PersistenceError::InvalidHeader("file length overflow"))?;
    let capacity = usize::try_from(total_len)
        .map_err(|_| PersistenceError::InvalidHeader("file does not fit address space"))?;
    let mut output = Vec::with_capacity(capacity);
    output.extend_from_slice(&MAGIC);
    output.extend_from_slice(&VERSION.to_le_bytes());
    output.extend_from_slice(&(HEADER_BYTES as u16).to_le_bytes());
    output.extend_from_slice(&0_u32.to_le_bytes());
    output.extend_from_slice(&snapshot.width.to_le_bytes());
    output.extend_from_slice(&snapshot.height.to_le_bytes());
    output.extend_from_slice(&snapshot.seed.to_le_bytes());
    output.extend_from_slice(&snapshot.tick.to_le_bytes());
    output.extend_from_slice(&(snapshot.cells.len() as u64).to_le_bytes());
    output.extend_from_slice(&cell_payload_len.to_le_bytes());
    output.extend_from_slice(&0_u32.to_le_bytes());
    output.extend_from_slice(&0_u32.to_le_bytes());
    output.extend_from_slice(&AIR_SCALE.to_le_bytes());
    output.extend_from_slice(&air_width.to_le_bytes());
    output.extend_from_slice(&air_height.to_le_bytes());
    output.extend_from_slice(&0_u32.to_le_bytes());
    output.extend_from_slice(&air_count.to_le_bytes());
    output.extend_from_slice(&air_payload_len.to_le_bytes());
    for cell in &snapshot.cells {
        output.extend_from_slice(&cell.material_id.to_le_bytes());
        output.extend_from_slice(&cell.flags_lifetime.to_le_bytes());
        output.extend_from_slice(&cell.temperature.to_bits().to_le_bytes());
        output.extend_from_slice(&cell.aux.to_le_bytes());
    }
    for air_cell in &snapshot.air_cells {
        output.extend_from_slice(&air_cell.pressure.to_bits().to_le_bytes());
        output.extend_from_slice(&air_cell.velocity_x.to_bits().to_le_bytes());
        output.extend_from_slice(&air_cell.velocity_y.to_bits().to_le_bytes());
        output.extend_from_slice(&air_cell.ambient_temperature.to_bits().to_le_bytes());
    }
    debug_assert_eq!(output.len(), capacity);
    let checksum = checksum_with_zeroed_field(&output);
    output[CHECKSUM_OFFSET..CHECKSUM_OFFSET + 4].copy_from_slice(&checksum.to_le_bytes());
    Ok(output)
}

/// Decodes and validates a save under the default resource bounds.
pub fn decode(bytes: &[u8]) -> Result<Snapshot, PersistenceError> {
    decode_with_limits(bytes, SaveLimits::default())
}

/// Decodes and validates a save under caller-provided resource bounds.
pub fn decode_with_limits(bytes: &[u8], limits: SaveLimits) -> Result<Snapshot, PersistenceError> {
    if bytes.len() < HEADER_BYTES_V1 {
        return Err(PersistenceError::InvalidLength {
            expected: HEADER_BYTES_V1 as u64,
            actual: bytes.len() as u64,
        });
    }
    if bytes[..8] != MAGIC {
        return Err(PersistenceError::InvalidMagic);
    }
    match read_u16(bytes, 8) {
        VERSION_V1 => decode_v1(bytes, limits),
        VERSION => decode_v2(bytes, limits),
        version => Err(PersistenceError::UnsupportedVersion(version)),
    }
}

fn decode_v1(bytes: &[u8], limits: SaveLimits) -> Result<Snapshot, PersistenceError> {
    if read_u16(bytes, 10) as usize != HEADER_BYTES_V1 {
        return Err(PersistenceError::InvalidHeader("header length"));
    }
    if read_u32(bytes, 12) != 0 {
        return Err(PersistenceError::InvalidHeader("unknown flags"));
    }
    if read_u32(bytes, RESERVED0_OFFSET) != 0 {
        return Err(PersistenceError::InvalidHeader("reserved field"));
    }
    let width = read_u32(bytes, 16);
    let height = read_u32(bytes, 20);
    let seed = read_u32(bytes, 24);
    let tick = read_u32(bytes, 28);
    let cell_count = read_u64(bytes, 32);
    validate_shape(width, height, cell_count, limits)?;
    let expected_payload = cell_count
        .checked_mul(CELL_BYTES as u64)
        .ok_or(PersistenceError::InvalidHeader("payload length overflow"))?;
    if read_u64(bytes, 40) != expected_payload {
        return Err(PersistenceError::InvalidHeader("payload length"));
    }
    let expected_total = (HEADER_BYTES_V1 as u64)
        .checked_add(expected_payload)
        .ok_or(PersistenceError::InvalidHeader("file length overflow"))?;
    if bytes.len() as u64 != expected_total {
        return Err(PersistenceError::InvalidLength {
            expected: expected_total,
            actual: bytes.len() as u64,
        });
    }
    if read_u32(bytes, CHECKSUM_OFFSET) != checksum_with_zeroed_field(bytes) {
        return Err(PersistenceError::ChecksumMismatch);
    }

    let count = usize::try_from(cell_count)
        .map_err(|_| PersistenceError::InvalidHeader("cell count does not fit address space"))?;
    let cells = decode_cells(bytes, HEADER_BYTES_V1, count);
    validate_cells(&cells)?;
    let (air_width, air_height, air_count) = derived_air_shape(width, height)?;
    let air_count = usize::try_from(air_count)
        .map_err(|_| PersistenceError::InvalidHeader("air count does not fit address space"))?;
    Ok(Snapshot {
        width,
        height,
        seed,
        tick,
        cells,
        air_width,
        air_height,
        air_cells: vec![AirCell::default(); air_count],
    })
}

fn decode_v2(bytes: &[u8], limits: SaveLimits) -> Result<Snapshot, PersistenceError> {
    if bytes.len() < HEADER_BYTES {
        return Err(PersistenceError::InvalidLength {
            expected: HEADER_BYTES as u64,
            actual: bytes.len() as u64,
        });
    }
    if read_u16(bytes, 10) as usize != HEADER_BYTES {
        return Err(PersistenceError::InvalidHeader("header length"));
    }
    if read_u32(bytes, 12) != 0 {
        return Err(PersistenceError::InvalidHeader("unknown flags"));
    }
    if read_u32(bytes, RESERVED0_OFFSET) != 0 {
        return Err(PersistenceError::InvalidHeader("reserved0"));
    }
    if read_u32(bytes, RESERVED1_OFFSET) != 0 {
        return Err(PersistenceError::InvalidHeader("reserved1"));
    }

    let width = read_u32(bytes, 16);
    let height = read_u32(bytes, 20);
    let seed = read_u32(bytes, 24);
    let tick = read_u32(bytes, 28);
    let cell_count = read_u64(bytes, 32);
    validate_shape(width, height, cell_count, limits)?;
    let expected_cell_payload =
        cell_count
            .checked_mul(CELL_BYTES as u64)
            .ok_or(PersistenceError::InvalidHeader(
                "cell payload length overflow",
            ))?;
    if read_u64(bytes, 40) != expected_cell_payload {
        return Err(PersistenceError::InvalidHeader("cell payload length"));
    }
    if read_u32(bytes, AIR_SCALE_OFFSET) != AIR_SCALE {
        return Err(PersistenceError::InvalidHeader("air scale"));
    }

    let (air_width, air_height, air_count) = derived_air_shape(width, height)?;
    if read_u32(bytes, AIR_WIDTH_OFFSET) != air_width
        || read_u32(bytes, AIR_HEIGHT_OFFSET) != air_height
    {
        return Err(PersistenceError::InvalidHeader("air extents"));
    }
    if read_u64(bytes, AIR_COUNT_OFFSET) != air_count {
        return Err(PersistenceError::InvalidHeader("air count"));
    }
    let expected_air_payload =
        air_count
            .checked_mul(AIR_CELL_BYTES as u64)
            .ok_or(PersistenceError::InvalidHeader(
                "air payload length overflow",
            ))?;
    if read_u64(bytes, AIR_PAYLOAD_BYTES_OFFSET) != expected_air_payload {
        return Err(PersistenceError::InvalidHeader("air payload length"));
    }
    let expected_total = (HEADER_BYTES as u64)
        .checked_add(expected_cell_payload)
        .and_then(|length| length.checked_add(expected_air_payload))
        .ok_or(PersistenceError::InvalidHeader("file length overflow"))?;
    if bytes.len() as u64 != expected_total {
        return Err(PersistenceError::InvalidLength {
            expected: expected_total,
            actual: bytes.len() as u64,
        });
    }
    if read_u32(bytes, CHECKSUM_OFFSET) != checksum_with_zeroed_field(bytes) {
        return Err(PersistenceError::ChecksumMismatch);
    }

    let cell_count = usize::try_from(cell_count)
        .map_err(|_| PersistenceError::InvalidHeader("cell count does not fit address space"))?;
    let air_count = usize::try_from(air_count)
        .map_err(|_| PersistenceError::InvalidHeader("air count does not fit address space"))?;
    let cells = decode_cells(bytes, HEADER_BYTES, cell_count);
    validate_cells(&cells)?;
    let air_offset =
        HEADER_BYTES
            .checked_add(cell_count.checked_mul(CELL_BYTES).ok_or(
                PersistenceError::InvalidHeader("cell payload does not fit address space"),
            )?)
            .ok_or(PersistenceError::InvalidHeader(
                "air offset does not fit address space",
            ))?;
    let air_cells = decode_air_cells(bytes, air_offset, air_count);
    validate_air_cells(&air_cells)?;
    Ok(Snapshot {
        width,
        height,
        seed,
        tick,
        cells,
        air_width,
        air_height,
        air_cells,
    })
}

fn decode_cells(bytes: &[u8], offset: usize, count: usize) -> Vec<Cell> {
    let mut cells = Vec::with_capacity(count);
    for index in 0..count {
        let offset = offset + index * CELL_BYTES;
        cells.push(Cell {
            material_id: read_u32(bytes, offset),
            flags_lifetime: read_u32(bytes, offset + 4),
            temperature: f32::from_bits(read_u32(bytes, offset + 8)),
            aux: read_u32(bytes, offset + 12),
        });
    }
    cells
}

fn decode_air_cells(bytes: &[u8], offset: usize, count: usize) -> Vec<AirCell> {
    let mut air_cells = Vec::with_capacity(count);
    for index in 0..count {
        let offset = offset + index * AIR_CELL_BYTES;
        air_cells.push(AirCell {
            pressure: f32::from_bits(read_u32(bytes, offset)),
            velocity_x: f32::from_bits(read_u32(bytes, offset + 4)),
            velocity_y: f32::from_bits(read_u32(bytes, offset + 8)),
            ambient_temperature: f32::from_bits(read_u32(bytes, offset + 12)),
        });
    }
    air_cells
}

/// Reads and validates a snapshot file under the default bounds.
pub fn load_file(path: impl AsRef<Path>) -> Result<Snapshot, PersistenceError> {
    load_file_with_limits(path, SaveLimits::default())
}

/// Reads and validates a snapshot file under caller-provided stricter bounds.
///
/// The byte cap is enforced while reading, rather than after an unbounded file
/// allocation. Caller limits are clamped to the format's default hard maxima.
pub fn load_file_with_limits(
    path: impl AsRef<Path>,
    limits: SaveLimits,
) -> Result<Snapshot, PersistenceError> {
    let limit = maximum_file_bytes(limits)?;
    let mut file = File::open(path)?;
    let metadata_len = file.metadata()?.len();
    if metadata_len > limit {
        return Err(PersistenceError::FileTooLarge {
            limit,
            actual: metadata_len,
        });
    }
    let read_cap = limit
        .checked_add(1)
        .ok_or(PersistenceError::InvalidHeader("file byte cap overflow"))?;
    let capacity = usize::try_from(metadata_len.min(limit))
        .map_err(|_| PersistenceError::InvalidHeader("file does not fit address space"))?;
    let mut bytes = Vec::with_capacity(capacity);
    Read::take(&mut file, read_cap).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > limit {
        return Err(PersistenceError::FileTooLarge {
            limit,
            actual: bytes.len() as u64,
        });
    }
    decode_with_limits(&bytes, limits)
}

/// Atomically replaces a save file with a fully written current-version snapshot.
///
/// Encoding and validation finish before the target is touched. The encoded
/// bytes are written to a uniquely created sibling, synchronized, and renamed
/// over the target on the same filesystem. On Unix the parent directory is
/// synchronized after rename so the directory entry is durable as well.
pub fn save_file_atomic(
    path: impl AsRef<Path>,
    snapshot: &Snapshot,
) -> Result<(), PersistenceError> {
    let bytes = encode(snapshot)?;
    atomic_replace(path.as_ref(), &bytes).map_err(PersistenceError::Io)
}

fn atomic_replace(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let parent = path
        .parent()
        .filter(|path| !path.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let name = path
        .file_name()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "save path has no file name"))?;
    let sequence = TEMP_SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let temp_name = format!(
        ".{}.{}.{}.tmp",
        name.to_string_lossy(),
        std::process::id(),
        sequence
    );
    let temp_path: PathBuf = parent.join(temp_name);
    let result = (|| {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp_path, path)?;
        sync_parent(parent)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp_path);
    }
    result
}

#[cfg(unix)]
fn sync_parent(parent: &Path) -> io::Result<()> {
    File::open(parent)?.sync_all()
}

#[cfg(not(unix))]
fn sync_parent(_parent: &Path) -> io::Result<()> {
    Ok(())
}

fn validate_shape(
    width: u32,
    height: u32,
    cell_count: u64,
    limits: SaveLimits,
) -> Result<(), PersistenceError> {
    let hard = SaveLimits::default();
    let limits = SaveLimits {
        max_width: limits.max_width.min(hard.max_width),
        max_height: limits.max_height.min(hard.max_height),
        max_cells: limits.max_cells.min(hard.max_cells),
    };
    let expected = u64::from(width) * u64::from(height);
    if width == 0
        || height == 0
        || width > limits.max_width
        || height > limits.max_height
        || expected > limits.max_cells
        || expected != cell_count
    {
        return Err(PersistenceError::InvalidDimensions {
            width,
            height,
            cells: cell_count,
        });
    }
    Ok(())
}

fn maximum_file_bytes(limits: SaveLimits) -> Result<u64, PersistenceError> {
    let hard = SaveLimits::default();
    let cells = limits.max_cells.min(hard.max_cells);
    let bytes_per_cell_bound = (CELL_BYTES as u64)
        .checked_add(AIR_CELL_BYTES as u64)
        .ok_or(PersistenceError::InvalidHeader(
            "file byte cap element size overflow",
        ))?;
    (HEADER_BYTES as u64)
        .checked_add(cells.checked_mul(bytes_per_cell_bound).ok_or(
            PersistenceError::InvalidHeader("file byte cap payload overflow"),
        )?)
        .ok_or(PersistenceError::InvalidHeader("file byte cap overflow"))
}

fn validate_cells(cells: &[Cell]) -> Result<(), PersistenceError> {
    for (index, cell) in cells.iter().enumerate() {
        if MaterialId::from_u32(cell.material_id).is_none() {
            return Err(PersistenceError::InvalidMaterial {
                index,
                material_id: cell.material_id,
            });
        }
        if !cell.temperature.is_finite() {
            return Err(PersistenceError::NonFiniteTemperature {
                index,
                bits: cell.temperature.to_bits(),
            });
        }
    }
    Ok(())
}

fn derived_air_shape(width: u32, height: u32) -> Result<(u32, u32, u64), PersistenceError> {
    let dimensions = checked_air_dimensions(width, height)
        .ok_or(PersistenceError::InvalidHeader("air dimensions overflow"))?;
    Ok((
        dimensions.width,
        dimensions.height,
        u64::from(dimensions.count),
    ))
}

fn validate_air_count(
    air_width: u32,
    air_height: u32,
    expected: u64,
    actual: u64,
) -> Result<(), PersistenceError> {
    let dimensions_count = u64::from(air_width)
        .checked_mul(u64::from(air_height))
        .ok_or(PersistenceError::InvalidHeader("air count overflow"))?;
    if expected != dimensions_count || actual != expected {
        return Err(PersistenceError::InvalidHeader("air count"));
    }
    Ok(())
}

fn validate_air_cells(air_cells: &[AirCell]) -> Result<(), PersistenceError> {
    for (index, air_cell) in air_cells.iter().enumerate() {
        if air_cell_is_valid(*air_cell) {
            continue;
        }
        validate_air_component(
            index,
            "pressure",
            air_cell.pressure,
            AIR_PRESSURE_MIN,
            AIR_PRESSURE_MAX,
        )?;
        validate_air_component(
            index,
            "velocity_x",
            air_cell.velocity_x,
            AIR_VELOCITY_MIN,
            AIR_VELOCITY_MAX,
        )?;
        validate_air_component(
            index,
            "velocity_y",
            air_cell.velocity_y,
            AIR_VELOCITY_MIN,
            AIR_VELOCITY_MAX,
        )?;
        validate_air_component(
            index,
            "ambient_temperature",
            air_cell.ambient_temperature,
            AIR_AMBIENT_TEMPERATURE_MIN,
            AIR_AMBIENT_TEMPERATURE_MAX,
        )?;
        return Err(PersistenceError::InvalidHeader(
            "air validation contract mismatch",
        ));
    }
    Ok(())
}

fn validate_air_component(
    index: usize,
    component: &'static str,
    value: f32,
    minimum: f32,
    maximum: f32,
) -> Result<(), PersistenceError> {
    if !value.is_finite() {
        return Err(PersistenceError::NonFiniteAirComponent {
            index,
            component,
            bits: value.to_bits(),
        });
    }
    if value < minimum || value > maximum {
        return Err(PersistenceError::OutOfRangeAirComponent {
            index,
            component,
            bits: value.to_bits(),
        });
    }
    Ok(())
}

fn checksum_with_zeroed_field(bytes: &[u8]) -> u32 {
    let checksum = crc32_update(u32::MAX, &bytes[..CHECKSUM_OFFSET]);
    let checksum = crc32_update(checksum, &[0; 4]);
    !crc32_update(checksum, &bytes[CHECKSUM_OFFSET + 4..])
}

// IEEE CRC-32 (the Ethernet/ZIP polynomial in reflected form). This checksum
// detects accidental save corruption; it is not intended as authentication.
const CRC32_TABLE: [u32; 256] = crc32_table();

const fn crc32_table() -> [u32; 256] {
    let mut table = [0_u32; 256];
    let mut index = 0;
    while index < table.len() {
        let mut value = index as u32;
        let mut bit = 0;
        while bit < 8 {
            value = if value & 1 == 0 {
                value >> 1
            } else {
                (value >> 1) ^ 0xedb8_8320
            };
            bit += 1;
        }
        table[index] = value;
        index += 1;
    }
    table
}

fn crc32_update(mut checksum: u32, bytes: &[u8]) -> u32 {
    for &byte in bytes {
        let index = ((checksum ^ u32::from(byte)) & 0xff) as usize;
        checksum = CRC32_TABLE[index] ^ (checksum >> 8);
    }
    checksum
}

fn read_u16(bytes: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes(
        bytes[offset..offset + 2]
            .try_into()
            .expect("header checked"),
    )
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(
        bytes[offset..offset + 4]
            .try_into()
            .expect("length checked"),
    )
}

fn read_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(
        bytes[offset..offset + 8]
            .try_into()
            .expect("header checked"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use sand_shared::{
        THERMAL_BURNING, THERMAL_GENERIC_FLAGS_MASK, THERMAL_INITIALIZED, THERMAL_LIFETIME_MASK,
    };
    use std::time::{SystemTime, UNIX_EPOCH};

    fn fixture() -> Snapshot {
        Snapshot::new(
            2,
            1,
            0x1122_3344,
            0x5566_7788,
            vec![
                Cell {
                    material_id: MaterialId::Water as u32,
                    flags_lifetime: 0x99aa_bbcc,
                    temperature: -12.5,
                    aux: 0xddee_ff00,
                },
                Cell {
                    material_id: MaterialId::Spark as u32,
                    flags_lifetime: 7,
                    temperature: 123.25,
                    aux: u32::MAX,
                },
            ],
        )
        .unwrap()
    }

    fn air_fixture() -> Snapshot {
        let cells = (0..25)
            .map(|index| Cell {
                material_id: index % 14,
                flags_lifetime: 0x8000_0000 | index,
                temperature: index as f32 - 12.0,
                aux: 0xa5a5_0000 | index,
            })
            .collect();
        Snapshot::new_with_air(
            5,
            5,
            0x1020_3040,
            0x5060_7080,
            cells,
            vec![
                AirCell {
                    pressure: AIR_PRESSURE_MIN,
                    velocity_x: AIR_VELOCITY_MIN,
                    velocity_y: AIR_VELOCITY_MAX,
                    ambient_temperature: AIR_AMBIENT_TEMPERATURE_MIN,
                },
                AirCell {
                    pressure: -0.0,
                    velocity_x: f32::from_bits(1),
                    velocity_y: -f32::from_bits(1),
                    ambient_temperature: 20.0,
                },
                AirCell {
                    pressure: 1.5,
                    velocity_x: -2.25,
                    velocity_y: 3.5,
                    ambient_temperature: 780.0,
                },
                AirCell {
                    pressure: AIR_PRESSURE_MAX,
                    velocity_x: AIR_VELOCITY_MAX,
                    velocity_y: AIR_VELOCITY_MIN,
                    ambient_temperature: AIR_AMBIENT_TEMPERATURE_MAX,
                },
            ],
        )
        .unwrap()
    }

    fn encode_v1(snapshot: &Snapshot) -> Vec<u8> {
        let cell_payload_bytes = snapshot.cells().len() * CELL_BYTES;
        let mut bytes = Vec::with_capacity(HEADER_BYTES_V1 + cell_payload_bytes);
        bytes.extend_from_slice(&MAGIC);
        bytes.extend_from_slice(&VERSION_V1.to_le_bytes());
        bytes.extend_from_slice(&(HEADER_BYTES_V1 as u16).to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&snapshot.width().to_le_bytes());
        bytes.extend_from_slice(&snapshot.height().to_le_bytes());
        bytes.extend_from_slice(&snapshot.seed().to_le_bytes());
        bytes.extend_from_slice(&snapshot.tick().to_le_bytes());
        bytes.extend_from_slice(&(snapshot.cells().len() as u64).to_le_bytes());
        bytes.extend_from_slice(&(cell_payload_bytes as u64).to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        bytes.extend_from_slice(&0_u32.to_le_bytes());
        for cell in snapshot.cells() {
            bytes.extend_from_slice(&cell.material_id.to_le_bytes());
            bytes.extend_from_slice(&cell.flags_lifetime.to_le_bytes());
            bytes.extend_from_slice(&cell.temperature.to_bits().to_le_bytes());
            bytes.extend_from_slice(&cell.aux.to_le_bytes());
        }
        rewrite_checksum(&mut bytes);
        bytes
    }

    fn rewrite_checksum(bytes: &mut [u8]) {
        bytes[CHECKSUM_OFFSET..CHECKSUM_OFFSET + 4].fill(0);
        let checksum = checksum_with_zeroed_field(bytes);
        bytes[CHECKSUM_OFFSET..CHECKSUM_OFFSET + 4].copy_from_slice(&checksum.to_le_bytes());
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    #[test]
    fn version_two_layout_is_little_endian_and_round_trips_every_field() {
        let snapshot = fixture();
        let bytes = encode(&snapshot).unwrap();
        assert_eq!(&bytes[..8], b"SANDSAV\0");
        assert_eq!(&bytes[8..10], &2_u16.to_le_bytes());
        assert_eq!(&bytes[10..12], &88_u16.to_le_bytes());
        assert_eq!(&bytes[16..20], &2_u32.to_le_bytes());
        assert_eq!(&bytes[24..28], &0x1122_3344_u32.to_le_bytes());
        assert_eq!(&bytes[28..32], &0x5566_7788_u32.to_le_bytes());
        assert_eq!(&bytes[32..40], &2_u64.to_le_bytes());
        assert_eq!(&bytes[40..48], &32_u64.to_le_bytes());
        assert_eq!(&bytes[56..60], &AIR_SCALE.to_le_bytes());
        assert_eq!(&bytes[60..64], &1_u32.to_le_bytes());
        assert_eq!(&bytes[64..68], &1_u32.to_le_bytes());
        assert_eq!(&bytes[72..80], &1_u64.to_le_bytes());
        assert_eq!(&bytes[80..88], &16_u64.to_le_bytes());
        assert_eq!(&bytes[88..92], &(MaterialId::Water as u32).to_le_bytes());
        assert_eq!(&bytes[92..96], &0x99aa_bbcc_u32.to_le_bytes());
        assert_eq!(&bytes[96..100], &(-12.5_f32).to_bits().to_le_bytes());
        assert_eq!(bytes.len(), 136);
        assert_eq!(decode(&bytes).unwrap(), snapshot);
    }

    #[test]
    fn version_two_known_file_bytes_and_crc_are_exact() {
        let snapshot = Snapshot::new_with_air(
            1,
            1,
            0x1122_3344,
            0x5566_7788,
            vec![Cell {
                material_id: MaterialId::Water as u32,
                flags_lifetime: 0x99aa_bbcc,
                temperature: -12.5,
                aux: 0xddee_ff00,
            }],
            vec![AirCell {
                pressure: 1.5,
                velocity_x: -2.25,
                velocity_y: 4.0,
                ambient_temperature: -200.0,
            }],
        )
        .unwrap();

        assert_eq!(
            hex(&encode(&snapshot).unwrap()),
            "53414e4453415600020058000000000001000000010000004433221188776655\
             01000000000000001000000000000000f2cf6494000000000400000001000000\
             01000000000000000100000000000000100000000000000005000000ccbbaa99\
             000048c100ffeedd0000c03f000010c000008040000048c3"
                .replace(' ', "")
        );
    }

    #[test]
    fn cell_only_constructor_derives_zero_air_and_into_parts_preserves_both_payloads() {
        let cells = vec![Cell::default(); 45];
        let snapshot = Snapshot::new(5, 9, 7, 11, cells.clone()).unwrap();
        assert_eq!([snapshot.air_width(), snapshot.air_height()], [2, 3]);
        assert_eq!(snapshot.air_cells().len(), 6);
        assert!(snapshot.air_cells().iter().all(|air| {
            air.pressure.to_bits() == 0
                && air.velocity_x.to_bits() == 0
                && air.velocity_y.to_bits() == 0
                && air.ambient_temperature.to_bits() == 0
        }));

        let (actual_cells, air_cells) = snapshot.into_parts();
        assert_eq!(actual_cells, cells);
        assert_eq!(air_cells.len(), 6);
    }

    #[test]
    fn version_one_known_file_migrates_to_derived_zero_air() {
        let snapshot = fixture();
        let version_one = encode_v1(&snapshot);
        assert_eq!(
            hex(&version_one),
            "53414e4453415600010038000000000002000000010000004433221188776655\
             020000000000000020000000000000000f05e7c50000000005000000ccbbaa99\
             000048c100ffeedd0d000000070000000080f642ffffffff"
                .replace(' ', "")
        );

        let migrated = decode(&version_one).unwrap();
        assert_eq!(migrated.width(), snapshot.width());
        assert_eq!(migrated.height(), snapshot.height());
        assert_eq!(migrated.seed(), snapshot.seed());
        assert_eq!(migrated.tick(), snapshot.tick());
        assert_eq!(migrated.cells(), snapshot.cells());
        assert_eq!([migrated.air_width(), migrated.air_height()], [1, 1]);
        assert_eq!(migrated.air_cells(), &[AirCell::default()]);
        assert_eq!(read_u16(&encode(&migrated).unwrap(), 8), VERSION);
    }

    #[test]
    fn version_two_round_trips_canonical_air_bits_and_partial_extents() {
        let snapshot = air_fixture();
        let encoded = encode(&snapshot).unwrap();
        let decoded = decode(&encoded).unwrap();
        assert_eq!([decoded.air_width(), decoded.air_height()], [2, 2]);
        assert_eq!(decoded, snapshot);
        for (actual, expected) in decoded.air_cells().iter().zip(snapshot.air_cells()) {
            assert_eq!(actual.pressure.to_bits(), expected.pressure.to_bits());
            assert_eq!(actual.velocity_x.to_bits(), expected.velocity_x.to_bits());
            assert_eq!(actual.velocity_y.to_bits(), expected.velocity_y.to_bits());
            assert_eq!(
                actual.ambient_temperature.to_bits(),
                expected.ambient_temperature.to_bits()
            );
        }
    }

    #[test]
    fn version_two_round_trips_every_stable_id_and_phase_six_payload_bit_exactly() {
        let materials = [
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
            MaterialId::Spark,
        ];
        let temperature_bits = [
            0x0000_0000,
            0x8000_0000,
            0x0000_0001,
            0x8000_0001,
            (-200.0_f32).to_bits(),
            2_000.0_f32.to_bits(),
            1.0_f32.to_bits(),
            (-1.0_f32).to_bits(),
            100.0_f32.to_bits(),
            780.0_f32.to_bits(),
            700.0_f32.to_bits(),
            (-40.0_f32).to_bits(),
            1_180.0_f32.to_bits(),
            f32::MAX.to_bits(),
        ];
        let cells = materials
            .into_iter()
            .enumerate()
            .map(|(index, material)| {
                let generic =
                    ((index as u32).wrapping_mul(0x0211_0000)) & THERMAL_GENERIC_FLAGS_MASK;
                let thermal = match material {
                    MaterialId::Fire => THERMAL_INITIALIZED | 48,
                    MaterialId::Wood => THERMAL_INITIALIZED | THERMAL_BURNING | 160,
                    MaterialId::Smoke | MaterialId::Steam | MaterialId::Ice | MaterialId::Lava => {
                        THERMAL_INITIALIZED
                    }
                    _ => 0,
                };
                Cell {
                    material_id: material as u32,
                    flags_lifetime: generic | thermal,
                    temperature: f32::from_bits(temperature_bits[index]),
                    aux: 0xa5a5_0000 ^ (index as u32).wrapping_mul(0x0101_0101),
                }
            })
            .collect::<Vec<_>>();
        let snapshot = Snapshot::new(14, 1, 0x1357_9bdf, 0x2468_ace0, cells).unwrap();

        let decoded = decode(&encode(&snapshot).unwrap()).unwrap();
        assert_eq!(
            decoded
                .cells()
                .iter()
                .map(|cell| cell.material_id)
                .collect::<Vec<_>>(),
            (0_u32..14).collect::<Vec<_>>()
        );
        assert_eq!(
            decoded
                .cells()
                .iter()
                .map(|cell| cell.temperature.to_bits())
                .collect::<Vec<_>>(),
            temperature_bits
        );
        for (actual, expected) in decoded.cells().iter().zip(snapshot.cells()) {
            assert_eq!(actual.flags_lifetime, expected.flags_lifetime);
            assert_eq!(actual.aux, expected.aux);
        }

        let fire = decoded.cells()[MaterialId::Fire as usize];
        assert_eq!(fire.flags_lifetime & THERMAL_LIFETIME_MASK, 48);
        assert_ne!(fire.flags_lifetime & THERMAL_INITIALIZED, 0);
        assert_eq!(fire.flags_lifetime & THERMAL_BURNING, 0);
        let wood = decoded.cells()[MaterialId::Wood as usize];
        assert_eq!(wood.flags_lifetime & THERMAL_LIFETIME_MASK, 160);
        assert_ne!(wood.flags_lifetime & THERMAL_INITIALIZED, 0);
        assert_ne!(wood.flags_lifetime & THERMAL_BURNING, 0);
    }

    #[test]
    fn crc32_matches_the_ieee_known_answer() {
        assert_eq!(!crc32_update(u32::MAX, b"123456789"), 0xcbf4_3926);
    }

    #[test]
    fn rejects_corrupt_fixed_header_fields_and_versions() {
        let original = encode(&fixture()).unwrap();
        for (offset, value) in [(0, 1_u8), (10, 87), (12, 1), (52, 1), (68, 1)] {
            let mut bytes = original.clone();
            bytes[offset] = value;
            rewrite_checksum(&mut bytes);
            assert!(decode(&bytes).is_err());
        }
        let mut future = original.clone();
        future[8..10].copy_from_slice(&3_u16.to_le_bytes());
        assert!(matches!(
            decode(&future),
            Err(PersistenceError::UnsupportedVersion(3))
        ));

        let v1 = encode_v1(&fixture());
        let mut invalid_v1 = v1.clone();
        invalid_v1[52] = 1;
        rewrite_checksum(&mut invalid_v1);
        assert!(matches!(
            decode(&invalid_v1),
            Err(PersistenceError::InvalidHeader("reserved field"))
        ));
        assert!(matches!(
            decode(&original[..HEADER_BYTES - 1]),
            Err(PersistenceError::InvalidLength {
                expected: 88,
                actual: 87
            })
        ));
    }

    #[test]
    fn rejects_bad_checksum_truncation_and_trailing_data() {
        let original = encode(&fixture()).unwrap();
        let mut corrupt = original.clone();
        corrupt[HEADER_BYTES] ^= 1;
        assert!(matches!(
            decode(&corrupt),
            Err(PersistenceError::ChecksumMismatch)
        ));
        let mut corrupt_air = original.clone();
        *corrupt_air.last_mut().unwrap() ^= 1;
        assert!(matches!(
            decode(&corrupt_air),
            Err(PersistenceError::ChecksumMismatch)
        ));
        assert!(matches!(
            decode(&original[..original.len() - 1]),
            Err(PersistenceError::InvalidLength { .. })
        ));
        let mut trailing = original;
        trailing.push(0);
        assert!(matches!(
            decode(&trailing),
            Err(PersistenceError::InvalidLength { .. })
        ));
    }

    #[test]
    fn rejects_dimension_and_declared_length_inconsistencies_before_payload_use() {
        for (offset, replacement) in [
            (16, 0_u32.to_le_bytes()),
            (20, 0_u32.to_le_bytes()),
            (16, 3_u32.to_le_bytes()),
        ] {
            let mut bytes = encode(&fixture()).unwrap();
            bytes[offset..offset + 4].copy_from_slice(&replacement);
            rewrite_checksum(&mut bytes);
            assert!(matches!(
                decode(&bytes),
                Err(PersistenceError::InvalidDimensions { .. })
            ));
        }
        let mut cells = encode(&fixture()).unwrap();
        cells[32..40].copy_from_slice(&3_u64.to_le_bytes());
        rewrite_checksum(&mut cells);
        assert!(matches!(
            decode(&cells),
            Err(PersistenceError::InvalidDimensions { .. })
        ));

        let mut payload = encode(&fixture()).unwrap();
        payload[40..48].copy_from_slice(&48_u64.to_le_bytes());
        rewrite_checksum(&mut payload);
        assert!(matches!(
            decode(&payload),
            Err(PersistenceError::InvalidHeader("cell payload length"))
        ));

        let limits = SaveLimits {
            max_width: 1,
            max_height: 1,
            max_cells: 1,
        };
        assert_eq!(maximum_file_bytes(limits).unwrap(), 120);
        assert!(matches!(
            decode_with_limits(&encode(&fixture()).unwrap(), limits),
            Err(PersistenceError::InvalidDimensions { .. })
        ));
    }

    #[test]
    fn rejects_invalid_air_scale_extents_count_and_payload_relations() {
        let original = encode(&fixture()).unwrap();
        for (offset, replacement, expected) in [
            (
                AIR_SCALE_OFFSET,
                3_u32.to_le_bytes(),
                PersistenceError::InvalidHeader("air scale"),
            ),
            (
                AIR_WIDTH_OFFSET,
                2_u32.to_le_bytes(),
                PersistenceError::InvalidHeader("air extents"),
            ),
            (
                AIR_HEIGHT_OFFSET,
                2_u32.to_le_bytes(),
                PersistenceError::InvalidHeader("air extents"),
            ),
        ] {
            let mut bytes = original.clone();
            bytes[offset..offset + 4].copy_from_slice(&replacement);
            rewrite_checksum(&mut bytes);
            let error = decode(&bytes).unwrap_err();
            assert_eq!(error.to_string(), expected.to_string());
        }

        let mut count = original.clone();
        count[AIR_COUNT_OFFSET..AIR_COUNT_OFFSET + 8].copy_from_slice(&2_u64.to_le_bytes());
        rewrite_checksum(&mut count);
        assert!(matches!(
            decode(&count),
            Err(PersistenceError::InvalidHeader("air count"))
        ));

        let mut payload = original;
        payload[AIR_PAYLOAD_BYTES_OFFSET..AIR_PAYLOAD_BYTES_OFFSET + 8]
            .copy_from_slice(&32_u64.to_le_bytes());
        rewrite_checksum(&mut payload);
        assert!(matches!(
            decode(&payload),
            Err(PersistenceError::InvalidHeader("air payload length"))
        ));
    }

    #[test]
    fn checked_air_constructor_rejects_wrong_count_nonfinite_and_out_of_range_values() {
        let cells = vec![Cell::default()];
        assert!(matches!(
            Snapshot::new_with_air(1, 1, 0, 0, cells.clone(), Vec::new()),
            Err(PersistenceError::InvalidHeader("air count"))
        ));
        assert!(matches!(
            Snapshot::new_with_air(
                1,
                1,
                0,
                0,
                cells.clone(),
                vec![AirCell {
                    pressure: f32::NAN,
                    ..Default::default()
                }],
            ),
            Err(PersistenceError::NonFiniteAirComponent {
                index: 0,
                component: "pressure",
                ..
            })
        ));
        assert!(matches!(
            Snapshot::new_with_air(
                1,
                1,
                0,
                0,
                cells,
                vec![AirCell {
                    ambient_temperature: AIR_AMBIENT_TEMPERATURE_MAX + 1.0,
                    ..Default::default()
                }],
            ),
            Err(PersistenceError::OutOfRangeAirComponent {
                index: 0,
                component: "ambient_temperature",
                ..
            })
        ));
    }

    #[test]
    fn rejects_every_nonfinite_and_out_of_range_air_component() {
        let original = encode(&fixture()).unwrap();
        let air_offset = HEADER_BYTES + fixture().cells().len() * CELL_BYTES;
        for (component_offset, component) in [
            (0, "pressure"),
            (4, "velocity_x"),
            (8, "velocity_y"),
            (12, "ambient_temperature"),
        ] {
            for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut bytes = original.clone();
                bytes[air_offset + component_offset..air_offset + component_offset + 4]
                    .copy_from_slice(&value.to_bits().to_le_bytes());
                rewrite_checksum(&mut bytes);
                assert!(matches!(
                    decode(&bytes),
                    Err(PersistenceError::NonFiniteAirComponent {
                        index: 0,
                        component: actual,
                        ..
                    }) if actual == component
                ));
            }
        }

        for (component_offset, component, values) in [
            (
                0,
                "pressure",
                [AIR_PRESSURE_MIN - 1.0, AIR_PRESSURE_MAX + 1.0],
            ),
            (
                4,
                "velocity_x",
                [AIR_VELOCITY_MIN - 1.0, AIR_VELOCITY_MAX + 1.0],
            ),
            (
                8,
                "velocity_y",
                [AIR_VELOCITY_MIN - 1.0, AIR_VELOCITY_MAX + 1.0],
            ),
            (
                12,
                "ambient_temperature",
                [
                    AIR_AMBIENT_TEMPERATURE_MIN - 1.0,
                    AIR_AMBIENT_TEMPERATURE_MAX + 1.0,
                ],
            ),
        ] {
            for value in values {
                let mut bytes = original.clone();
                bytes[air_offset + component_offset..air_offset + component_offset + 4]
                    .copy_from_slice(&value.to_bits().to_le_bytes());
                rewrite_checksum(&mut bytes);
                assert!(matches!(
                    decode(&bytes),
                    Err(PersistenceError::OutOfRangeAirComponent {
                        index: 0,
                        component: actual,
                        ..
                    }) if actual == component
                ));
            }
        }
    }

    #[test]
    fn rejects_invalid_material_and_every_nonfinite_temperature_class() {
        let original = encode(&fixture()).unwrap();
        let mut invalid_material = original.clone();
        invalid_material[HEADER_BYTES..HEADER_BYTES + 4].copy_from_slice(&14_u32.to_le_bytes());
        rewrite_checksum(&mut invalid_material);
        assert!(matches!(
            decode(&invalid_material),
            Err(PersistenceError::InvalidMaterial { index: 0, .. })
        ));

        for temperature in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut bytes = original.clone();
            bytes[HEADER_BYTES + 8..HEADER_BYTES + 12]
                .copy_from_slice(&temperature.to_bits().to_le_bytes());
            rewrite_checksum(&mut bytes);
            assert!(matches!(
                decode(&bytes),
                Err(PersistenceError::NonFiniteTemperature { index: 0, .. })
            ));
        }
    }

    #[test]
    fn atomic_save_replaces_target_and_leaves_no_sibling_temp() {
        let root = std::env::temp_dir().join(format!(
            "sand-save-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let path = root.join("world.sand");
        fs::write(&path, b"old complete contents").unwrap();
        save_file_atomic(&path, &fixture()).unwrap();
        assert_eq!(load_file(&path).unwrap(), fixture());
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn validation_failure_does_not_touch_an_existing_target() {
        let root = std::env::temp_dir().join(format!(
            "sand-save-invalid-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let path = root.join("world.sand");
        fs::write(&path, b"old complete contents").unwrap();
        let mut invalid = fixture();
        invalid.cells[0].temperature = f32::NAN;
        assert!(matches!(
            save_file_atomic(&path, &invalid),
            Err(PersistenceError::NonFiniteTemperature { .. })
        ));
        assert_eq!(fs::read(&path).unwrap(), b"old complete contents");
        assert_eq!(fs::read_dir(&root).unwrap().count(), 1);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn file_loading_enforces_the_byte_cap_before_decode() {
        let root = std::env::temp_dir().join(format!(
            "sand-save-bounds-test-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&root).unwrap();
        let path = root.join("too-large.sand");
        fs::write(
            &path,
            vec![0; HEADER_BYTES + CELL_BYTES + AIR_CELL_BYTES + 1],
        )
        .unwrap();
        let limits = SaveLimits {
            max_width: 1,
            max_height: 1,
            max_cells: 1,
        };
        assert!(matches!(
            load_file_with_limits(&path, limits),
            Err(PersistenceError::FileTooLarge {
                limit: 120,
                actual: 121
            })
        ));
        let exact = Snapshot::new(1, 1, 0, 0, vec![Cell::default()]).unwrap();
        fs::write(&path, encode(&exact).unwrap()).unwrap();
        assert_eq!(load_file_with_limits(&path, limits).unwrap(), exact);
        fs::remove_dir_all(root).unwrap();
    }
}
