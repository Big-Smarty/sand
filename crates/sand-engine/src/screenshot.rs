//! Deterministic PNG screenshots derived from synchronized simulation snapshots.
//!
//! This module has no GPU access of its own. Callers explicitly obtain a
//! validated [`Snapshot`] through the simulation's synchronized diagnostic
//! transfer, then pass it here. Each cell becomes one RGBA8 pixel using the
//! shared material-mode presentation helper, preserving row-major orientation
//! and the tagged-Fan override.

use std::{
    fs::{self, OpenOptions},
    io::{self, Write},
    path::{Path, PathBuf},
};

use png::{BitDepth, ColorType, Compression, Encoder, EncodingError, Filter};
use sand_shared::{AirCell, FIELD_MODE_MATERIAL, presentation_cell_color};
use thiserror::Error;

use crate::persistence::Snapshot;

const CHANNELS: usize = 4;
const MAX_COLLISION_ATTEMPTS: u32 = 10_000;

/// A screenshot encoding, validation, or filesystem failure.
#[derive(Debug, Error)]
pub enum ScreenshotError {
    /// The validated dimensions cannot be represented as an RGBA byte buffer.
    #[error("screenshot dimensions {width}x{height} overflow the address space")]
    DimensionOverflow {
        /// Snapshot width in pixels.
        width: u32,
        /// Snapshot height in pixels.
        height: u32,
    },
    /// A file stem was empty or contained path/extension characters.
    #[error("invalid screenshot file stem")]
    InvalidFileStem,
    /// Every bounded collision-safe filename was already occupied.
    #[error("no collision-safe screenshot filename is available")]
    FilenameExhausted,
    /// PNG encoding failed.
    #[error("could not encode screenshot PNG: {0}")]
    Encode(#[from] EncodingError),
    /// A filesystem operation failed.
    #[error("screenshot I/O failed: {0}")]
    Io(#[from] io::Error),
}

/// Encodes one grid cell per pixel as a deterministic RGBA8 PNG.
///
/// Every pixel uses the material-mode presentation helper, so tagged Fan Walls
/// use `FAN_COLOR_RGBA8` and ordinary stable materials share the direct GPU
/// palette. Stable IDs reserved for later phases use diagnostic magenta. The
/// pinned encoder uses balanced DEFLATE and a fixed no-filter row transform; it
/// emits no timestamps or other nondeterministic metadata.
pub fn encode_png(snapshot: &Snapshot) -> Result<Vec<u8>, ScreenshotError> {
    let pixel_count = usize::try_from(u64::from(snapshot.width()) * u64::from(snapshot.height()))
        .map_err(|_| dimension_overflow(snapshot))?;
    let rgba_len = pixel_count
        .checked_mul(CHANNELS)
        .ok_or_else(|| dimension_overflow(snapshot))?;
    if snapshot.cells().len() != pixel_count {
        return Err(dimension_overflow(snapshot));
    }

    let mut rgba = Vec::with_capacity(rgba_len);
    for cell in snapshot.cells() {
        rgba.extend(
            presentation_cell_color(*cell, AirCell::default(), FIELD_MODE_MATERIAL)
                .map(|component| (component * 255.0).round() as u8),
        );
    }

    let mut output = Vec::new();
    {
        let mut encoder = Encoder::new(&mut output, snapshot.width(), snapshot.height());
        encoder.set_color(ColorType::Rgba);
        encoder.set_depth(BitDepth::Eight);
        encoder.set_compression(Compression::Balanced);
        encoder.set_filter(Filter::NoFilter);
        let mut writer = encoder.write_header()?;
        writer.write_image_data(&rgba)?;
    }
    Ok(output)
}

/// Creates a collision-safe PNG in `directory` and returns its chosen path.
///
/// `file_stem` must contain only ASCII letters, digits, `-`, and `_`. The
/// first candidate is `<stem>.png`; occupied names advance through
/// `<stem>-001.png` to `<stem>-9999.png`. Creation uses `create_new`, so
/// concurrent writers cannot replace one another. A failed write removes its
/// incomplete file.
pub fn write_png_collision_safe(
    directory: impl AsRef<Path>,
    file_stem: &str,
    snapshot: &Snapshot,
) -> Result<PathBuf, ScreenshotError> {
    validate_file_stem(file_stem)?;
    let bytes = encode_png(snapshot)?;
    let directory = directory.as_ref();

    for attempt in 0..MAX_COLLISION_ATTEMPTS {
        let file_name = if attempt == 0 {
            format!("{file_stem}.png")
        } else {
            format!("{file_stem}-{attempt:03}.png")
        };
        let path = directory.join(file_name);
        match OpenOptions::new().write(true).create_new(true).open(&path) {
            Ok(mut file) => {
                let result = file.write_all(&bytes).and_then(|()| file.sync_all());
                if let Err(error) = result {
                    drop(file);
                    let _ = fs::remove_file(&path);
                    return Err(ScreenshotError::Io(error));
                }
                return Ok(path);
            }
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(ScreenshotError::Io(error)),
        }
    }
    Err(ScreenshotError::FilenameExhausted)
}

fn validate_file_stem(file_stem: &str) -> Result<(), ScreenshotError> {
    if file_stem.is_empty()
        || !file_stem
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(ScreenshotError::InvalidFileStem);
    }
    Ok(())
}

fn dimension_overflow(snapshot: &Snapshot) -> ScreenshotError {
    ScreenshotError::DimensionOverflow {
        width: snapshot.width(),
        height: snapshot.height(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::persistence::Snapshot;
    use sand_shared::{Cell, FAN_COLOR_RGBA8, MaterialId, encode_fan_aux};
    use std::{
        fs,
        io::Cursor,
        time::{SystemTime, UNIX_EPOCH},
    };

    fn fixture() -> Snapshot {
        Snapshot::new(
            2,
            2,
            17,
            23,
            [
                MaterialId::Sand,
                MaterialId::Water,
                MaterialId::Smoke,
                MaterialId::Spark,
            ]
            .map(Cell::with_material)
            .to_vec(),
        )
        .unwrap()
    }

    fn decoded_rgba(bytes: &[u8]) -> (u32, u32, Vec<u8>) {
        let decoder = png::Decoder::new(Cursor::new(bytes));
        let mut reader = decoder.read_info().unwrap();
        let mut output = vec![0; reader.output_buffer_size().unwrap()];
        let info = reader.next_frame(&mut output).unwrap();
        assert_eq!(info.color_type, ColorType::Rgba);
        assert_eq!(info.bit_depth, BitDepth::Eight);
        output.truncate(info.buffer_size());
        (info.width, info.height, output)
    }

    #[test]
    fn encoding_is_byte_deterministic_with_exact_dimensions_and_palette() {
        let snapshot = fixture();
        let first = encode_png(&snapshot).unwrap();
        let second = encode_png(&snapshot).unwrap();
        assert_eq!(first, second);
        assert_eq!(&first[..8], b"\x89PNG\r\n\x1a\n");

        let (width, height, rgba) = decoded_rgba(&first);
        assert_eq!([width, height], [2, 2]);
        let expected = [
            0xd2, 0xb1, 0x5a, 0xff, // Sand, top-left.
            0x2d, 0x73, 0xdc, 0xff, // Water, top-right.
            0x7d, 0x82, 0x8c, 0xbe, // Smoke, bottom-left.
            0xff, 0x00, 0xff, 0xff, // Reserved Spark diagnostic, bottom-right.
        ];
        assert_eq!(
            rgba, expected,
            "PNG rows must preserve row-major orientation"
        );
    }

    #[test]
    fn diagnostic_material_color_and_alpha_are_preserved() {
        let snapshot = Snapshot::new(
            2,
            1,
            0,
            0,
            vec![
                Cell::with_material(MaterialId::Spark),
                Cell::with_material(MaterialId::Smoke),
            ],
        )
        .unwrap();
        let (_, _, rgba) = decoded_rgba(&encode_png(&snapshot).unwrap());
        assert_eq!(&rgba[..4], &[255, 0, 255, 255]);
        assert_eq!(rgba[7], 0xbe, "Smoke palette alpha must remain non-opaque");
    }

    #[test]
    fn phase_six_material_pixels_match_the_frozen_palette() {
        let snapshot = Snapshot::new(
            5,
            1,
            0,
            0,
            [
                MaterialId::Steam,
                MaterialId::Fire,
                MaterialId::Wood,
                MaterialId::Ice,
                MaterialId::Lava,
            ]
            .map(Cell::with_material)
            .to_vec(),
        )
        .unwrap();
        let (width, height, rgba) = decoded_rgba(&encode_png(&snapshot).unwrap());
        assert_eq!([width, height], [5, 1]);
        assert_eq!(
            rgba,
            [
                0xd7, 0xe1, 0xe9, 0xbe, // Steam.
                0xff, 0x5a, 0x14, 0xff, // Fire.
                0x91, 0x5c, 0x2d, 0xff, // Wood.
                0xa0, 0xcd, 0xf5, 0xff, // Ice.
                0xeb, 0x41, 0x0c, 0xff, // Lava.
            ]
        );
    }

    #[test]
    fn fan_wall_uses_the_same_material_mode_override_as_presentation() {
        let mut fan = Cell::with_material(MaterialId::Wall);
        fan.aux = encode_fan_aux(1.0, -0.5);
        let snapshot =
            Snapshot::new(2, 1, 0, 0, vec![fan, Cell::with_material(MaterialId::Wall)]).unwrap();
        let (_, _, rgba) = decoded_rgba(&encode_png(&snapshot).unwrap());
        assert_eq!(&rgba[..4], &FAN_COLOR_RGBA8.to_le_bytes());
        assert_eq!(&rgba[4..], &[0x4c, 0x52, 0x5c, 0xff]);
    }

    #[test]
    fn writer_never_replaces_an_existing_screenshot() {
        let root = unique_test_directory("collision");
        let first_path = root.join("sand.png");
        fs::write(&first_path, b"existing").unwrap();
        let chosen = write_png_collision_safe(&root, "sand", &fixture()).unwrap();
        assert_eq!(chosen.file_name().unwrap(), "sand-001.png");
        assert_eq!(fs::read(first_path).unwrap(), b"existing");
        assert_eq!(fs::read(chosen).unwrap(), encode_png(&fixture()).unwrap());
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn writer_rejects_path_like_or_empty_stems() {
        for stem in ["", ".", "../sand", "sand.png", "sand shot", "sand/shot"] {
            assert!(matches!(
                write_png_collision_safe(".", stem, &fixture()),
                Err(ScreenshotError::InvalidFileStem)
            ));
        }
    }

    fn unique_test_directory(label: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "sand-screenshot-{label}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&path).unwrap();
        path
    }
}
