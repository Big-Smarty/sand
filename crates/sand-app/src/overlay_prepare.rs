//! Pure egui overlay preparation.
//!
//! This module deliberately contains no Vulkan types. It validates and owns the
//! CPU data that a later TaskGraph renderer can translate into bounded uploads.

use std::{collections::BTreeMap, ops::Range};

use egui::{ClippedPrimitive, ImageData, TextureId, TextureOptions, epaint::Primitive};
use thiserror::Error;

/// Hard limits for retained textures and expanded overlay geometry.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OverlayLimits {
    /// Maximum width or height of one texture.
    pub max_texture_side: u32,
    /// Maximum number of simultaneously retained textures.
    pub max_textures: usize,
    /// Maximum sum of retained texture pixels.
    pub max_texture_pixels: usize,
    /// Maximum number of vertices after indexed meshes are expanded.
    pub max_vertices: usize,
}

impl Default for OverlayLimits {
    fn default() -> Self {
        Self {
            max_texture_side: 4_096,
            max_textures: 64,
            max_texture_pixels: 16 * 1_024 * 1_024,
            max_vertices: 1_000_000,
        }
    }
}

/// Stable, renderer-independent form of an egui texture identifier.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum PreparedTextureId {
    /// Texture managed by egui.
    Managed(u64),
    /// Texture registered by the application.
    User(u64),
}

impl From<TextureId> for PreparedTextureId {
    fn from(value: TextureId) -> Self {
        match value {
            TextureId::Managed(id) => Self::Managed(id),
            TextureId::User(id) => Self::User(id),
        }
    }
}

/// Texture sampling filter.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PreparedFilter {
    /// Nearest-neighbor sampling.
    Nearest,
    /// Linear sampling.
    Linear,
}

/// Texture-coordinate wrapping mode.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PreparedWrapMode {
    /// Clamp coordinates to the texture edge.
    ClampToEdge,
    /// Repeat the texture.
    Repeat,
    /// Repeat while mirroring alternate copies.
    MirroredRepeat,
}

/// Renderer-independent texture sampling options.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PreparedTextureOptions {
    /// Magnification filter.
    pub magnification: PreparedFilter,
    /// Minification filter.
    pub minification: PreparedFilter,
    /// Coordinate wrapping mode.
    pub wrap_mode: PreparedWrapMode,
}

/// An owned, tightly packed, top-to-bottom premultiplied-sRGBA texture.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedTexture {
    /// Texture identifier used by draw records.
    pub id: PreparedTextureId,
    /// Width and height in texels.
    pub size: [u32; 2],
    /// Four bytes per texel in RGBA order.
    pub rgba8: Vec<u8>,
    /// Sampling behavior requested by egui.
    pub options: PreparedTextureOptions,
}

/// One expanded overlay vertex.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PreparedVertex {
    /// Position in egui logical points.
    pub position_points: [f32; 2],
    /// Normalized texture coordinates.
    pub uv: [f32; 2],
    /// Premultiplied sRGBA vertex color.
    pub color_srgba_premultiplied: [u8; 4],
}

/// A physical-pixel scissor rectangle.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PhysicalScissor {
    /// Top-left physical-pixel offset.
    pub offset: [u32; 2],
    /// Physical-pixel width and height.
    pub extent: [u32; 2],
}

/// One ordered non-indexed draw over a range of [`PreparedFrame::vertices`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PreparedDraw {
    /// Texture sampled by this draw.
    pub texture_id: PreparedTextureId,
    /// Expanded vertex range.
    pub vertices: Range<u32>,
    /// Physical-pixel clip rectangle.
    pub scissor: PhysicalScissor,
}

/// Complete owned input for one later overlay render.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedFrame {
    /// Physical pixels per egui logical point used for scissors and vertices.
    pub pixels_per_point: f32,
    /// Physical target extent used to clamp scissors.
    pub framebuffer_extent: [u32; 2],
    /// Textures referenced by this frame, sorted by identifier.
    pub textures: Vec<PreparedTexture>,
    /// Mesh vertices expanded in primitive/index order.
    pub vertices: Vec<PreparedVertex>,
    /// Draws in egui painter order.
    pub draws: Vec<PreparedDraw>,
}

/// A rejected texture delta or overlay primitive.
#[derive(Clone, Debug, Error, PartialEq)]
pub enum OverlayPrepareError {
    /// Pixels-per-point must be finite and positive.
    #[error("invalid pixels-per-point value {0}")]
    InvalidPixelsPerPoint(f32),
    /// A clip rectangle contains a non-finite coordinate or overflows scaling.
    #[error("primitive {primitive} has an invalid clip rectangle")]
    InvalidClipRect {
        /// Primitive index in painter order.
        primitive: usize,
    },
    /// Egui paint callbacks are not supported by the in-tree mesh renderer.
    #[error("primitive {primitive} is an unsupported paint callback")]
    UnsupportedCallback {
        /// Primitive index in painter order.
        primitive: usize,
    },
    /// A partial update or draw references a texture that is not retained.
    #[error("texture {texture:?} is missing")]
    MissingTexture {
        /// Missing identifier.
        texture: PreparedTextureId,
    },
    /// A texture dimension is zero or exceeds the configured side bound.
    #[error("texture {texture:?} has invalid size {size:?}")]
    TextureSize {
        /// Texture identifier.
        texture: PreparedTextureId,
        /// Rejected width and height.
        size: [usize; 2],
    },
    /// A partial update lies outside its retained texture.
    #[error("partial update for texture {texture:?} is out of bounds")]
    TextureUpdateOutOfBounds {
        /// Texture identifier.
        texture: PreparedTextureId,
    },
    /// Retained texture count exceeds the configured bound.
    #[error("texture count {requested} exceeds limit {limit}")]
    TextureCountOverflow {
        /// Requested count.
        requested: usize,
        /// Configured limit.
        limit: usize,
    },
    /// Retained texture pixels exceed the configured bound or arithmetic range.
    #[error("texture pixels exceed limit {limit}")]
    TexturePixelOverflow {
        /// Configured limit.
        limit: usize,
    },
    /// Mesh index count is not a triangle list.
    #[error("primitive {primitive} has {index_count} indices, not a triangle list")]
    NonTriangularMesh {
        /// Primitive index.
        primitive: usize,
        /// Rejected index count.
        index_count: usize,
    },
    /// A mesh index does not name a source vertex.
    #[error("primitive {primitive} index {index} is outside {vertex_count} vertices")]
    MeshIndexOutOfBounds {
        /// Primitive index.
        primitive: usize,
        /// Rejected vertex index.
        index: u32,
        /// Source vertex count.
        vertex_count: usize,
    },
    /// Expanded geometry exceeds the configured bound or `u32` draw range.
    #[error("expanded vertex count exceeds limit {limit}")]
    VertexOverflow {
        /// Configured limit.
        limit: usize,
    },
}

#[derive(Clone, Debug)]
struct CpuTexture {
    size: [u32; 2],
    rgba8: Vec<u8>,
    options: PreparedTextureOptions,
}

/// Retained bounded CPU texture state and pure frame preparation.
#[derive(Debug)]
pub struct OverlayPreparer {
    limits: OverlayLimits,
    textures: BTreeMap<PreparedTextureId, CpuTexture>,
}

impl OverlayPreparer {
    /// Creates an empty preparer with explicit bounds.
    pub fn new(limits: OverlayLimits) -> Self {
        Self {
            limits,
            textures: BTreeMap::new(),
        }
    }

    /// Returns the number of retained textures.
    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }

    /// Applies texture sets, prepares meshes, and applies frees after capturing
    /// all texture bytes referenced by this frame.
    ///
    /// The operation is transactional: an error leaves retained state unchanged.
    pub fn prepare(
        &mut self,
        textures_delta: &egui::TexturesDelta,
        primitives: &[ClippedPrimitive],
        pixels_per_point: f32,
        framebuffer_extent: [u32; 2],
    ) -> Result<PreparedFrame, OverlayPrepareError> {
        if !pixels_per_point.is_finite() || pixels_per_point <= 0.0 {
            return Err(OverlayPrepareError::InvalidPixelsPerPoint(pixels_per_point));
        }

        let mut next_textures = self.textures.clone();
        for (id, delta) in &textures_delta.set {
            apply_texture_delta(&mut next_textures, self.limits, *id, delta)?;
        }
        validate_texture_bounds(&next_textures, self.limits)?;
        for id in &textures_delta.free {
            let id = PreparedTextureId::from(*id);
            if !next_textures.contains_key(&id) {
                return Err(OverlayPrepareError::MissingTexture { texture: id });
            }
        }

        let mut vertices = Vec::new();
        let mut draws = Vec::new();
        let mut referenced = BTreeMap::<PreparedTextureId, PreparedTexture>::new();
        for (primitive_index, primitive) in primitives.iter().enumerate() {
            let scissor = physical_scissor(
                primitive.clip_rect,
                pixels_per_point,
                framebuffer_extent,
                primitive_index,
            )?;
            let mesh = match &primitive.primitive {
                Primitive::Mesh(mesh) => mesh,
                Primitive::Callback(_) => {
                    return Err(OverlayPrepareError::UnsupportedCallback {
                        primitive: primitive_index,
                    });
                }
            };
            if mesh.indices.len() % 3 != 0 {
                return Err(OverlayPrepareError::NonTriangularMesh {
                    primitive: primitive_index,
                    index_count: mesh.indices.len(),
                });
            }
            let texture_id = PreparedTextureId::from(mesh.texture_id);
            let texture =
                next_textures
                    .get(&texture_id)
                    .ok_or(OverlayPrepareError::MissingTexture {
                        texture: texture_id,
                    })?;
            referenced
                .entry(texture_id)
                .or_insert_with(|| PreparedTexture {
                    id: texture_id,
                    size: texture.size,
                    rgba8: texture.rgba8.clone(),
                    options: texture.options,
                });

            let start =
                u32::try_from(vertices.len()).map_err(|_| OverlayPrepareError::VertexOverflow {
                    limit: self.limits.max_vertices,
                })?;
            let expanded = vertices
                .len()
                .checked_add(mesh.indices.len())
                .filter(|count| *count <= self.limits.max_vertices)
                .and_then(|count| u32::try_from(count).ok())
                .ok_or(OverlayPrepareError::VertexOverflow {
                    limit: self.limits.max_vertices,
                })?;
            for &index in &mesh.indices {
                let vertex = mesh.vertices.get(index as usize).ok_or(
                    OverlayPrepareError::MeshIndexOutOfBounds {
                        primitive: primitive_index,
                        index,
                        vertex_count: mesh.vertices.len(),
                    },
                )?;
                vertices.push(PreparedVertex {
                    position_points: [vertex.pos.x, vertex.pos.y],
                    uv: [vertex.uv.x, vertex.uv.y],
                    color_srgba_premultiplied: vertex.color.to_array(),
                });
            }
            if scissor.extent[0] != 0 && scissor.extent[1] != 0 && !mesh.indices.is_empty() {
                draws.push(PreparedDraw {
                    texture_id,
                    vertices: start..expanded,
                    scissor,
                });
            }
        }

        for id in &textures_delta.free {
            next_textures.remove(&PreparedTextureId::from(*id));
        }
        self.textures = next_textures;

        Ok(PreparedFrame {
            pixels_per_point,
            framebuffer_extent,
            textures: referenced.into_values().collect(),
            vertices,
            draws,
        })
    }
}

fn apply_texture_delta(
    textures: &mut BTreeMap<PreparedTextureId, CpuTexture>,
    limits: OverlayLimits,
    id: TextureId,
    delta: &egui::epaint::ImageDelta,
) -> Result<(), OverlayPrepareError> {
    let id = PreparedTextureId::from(id);
    let size = delta.image.size();
    validate_texture_size(id, size, limits)?;
    let options = prepared_options(delta.options);
    let pixels = image_rgba8(&delta.image, id, limits)?;
    if let Some([x, y]) = delta.pos {
        let texture = textures
            .get_mut(&id)
            .ok_or(OverlayPrepareError::MissingTexture { texture: id })?;
        let width = usize::try_from(texture.size[0]).unwrap_or(usize::MAX);
        let height = usize::try_from(texture.size[1]).unwrap_or(usize::MAX);
        let x_end = x.checked_add(size[0]);
        let y_end = y.checked_add(size[1]);
        if x_end.is_none_or(|end| end > width) || y_end.is_none_or(|end| end > height) {
            return Err(OverlayPrepareError::TextureUpdateOutOfBounds { texture: id });
        }
        for row in 0..size[1] {
            let source_start = row * size[0] * 4;
            let destination_start = ((y + row) * width + x) * 4;
            texture.rgba8[destination_start..destination_start + size[0] * 4]
                .copy_from_slice(&pixels[source_start..source_start + size[0] * 4]);
        }
        texture.options = options;
    } else {
        textures.insert(
            id,
            CpuTexture {
                size: [size[0] as u32, size[1] as u32],
                rgba8: pixels,
                options,
            },
        );
    }
    Ok(())
}

fn image_rgba8(
    image: &ImageData,
    id: PreparedTextureId,
    limits: OverlayLimits,
) -> Result<Vec<u8>, OverlayPrepareError> {
    let size = image.size();
    let byte_count = size[0]
        .checked_mul(size[1])
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(OverlayPrepareError::TexturePixelOverflow {
            limit: limits.max_texture_pixels,
        })?;
    let mut bytes = Vec::with_capacity(byte_count);
    match image {
        ImageData::Color(image) => {
            for color in &image.pixels {
                bytes.extend_from_slice(&color.to_array());
            }
        }
    }
    if bytes.len() != byte_count {
        return Err(OverlayPrepareError::TextureSize { texture: id, size });
    }
    Ok(bytes)
}

fn validate_texture_size(
    id: PreparedTextureId,
    size: [usize; 2],
    limits: OverlayLimits,
) -> Result<(), OverlayPrepareError> {
    let valid = size[0] != 0
        && size[1] != 0
        && u32::try_from(size[0]).is_ok_and(|value| value <= limits.max_texture_side)
        && u32::try_from(size[1]).is_ok_and(|value| value <= limits.max_texture_side);
    if valid {
        Ok(())
    } else {
        Err(OverlayPrepareError::TextureSize { texture: id, size })
    }
}

fn validate_texture_bounds(
    textures: &BTreeMap<PreparedTextureId, CpuTexture>,
    limits: OverlayLimits,
) -> Result<(), OverlayPrepareError> {
    if textures.len() > limits.max_textures {
        return Err(OverlayPrepareError::TextureCountOverflow {
            requested: textures.len(),
            limit: limits.max_textures,
        });
    }
    let total = textures.values().try_fold(0_usize, |total, texture| {
        let pixels = usize::try_from(texture.size[0])
            .ok()?
            .checked_mul(usize::try_from(texture.size[1]).ok()?)?;
        total.checked_add(pixels)
    });
    if total.is_none_or(|total| total > limits.max_texture_pixels) {
        return Err(OverlayPrepareError::TexturePixelOverflow {
            limit: limits.max_texture_pixels,
        });
    }
    Ok(())
}

fn physical_scissor(
    clip: egui::Rect,
    pixels_per_point: f32,
    extent: [u32; 2],
    primitive: usize,
) -> Result<PhysicalScissor, OverlayPrepareError> {
    let coordinates = [clip.min.x, clip.min.y, clip.max.x, clip.max.y];
    if coordinates.iter().any(|value| !value.is_finite()) {
        return Err(OverlayPrepareError::InvalidClipRect { primitive });
    }
    let scaled = coordinates.map(|value| value * pixels_per_point);
    if scaled.iter().any(|value| !value.is_finite()) {
        return Err(OverlayPrepareError::InvalidClipRect { primitive });
    }
    let min_x = scaled[0].floor().clamp(0.0, extent[0] as f32) as u32;
    let min_y = scaled[1].floor().clamp(0.0, extent[1] as f32) as u32;
    let max_x = scaled[2].ceil().clamp(0.0, extent[0] as f32) as u32;
    let max_y = scaled[3].ceil().clamp(0.0, extent[1] as f32) as u32;
    Ok(PhysicalScissor {
        offset: [min_x, min_y],
        extent: [max_x.saturating_sub(min_x), max_y.saturating_sub(min_y)],
    })
}

fn prepared_options(options: TextureOptions) -> PreparedTextureOptions {
    use egui::TextureFilter::{Linear, Nearest};
    use egui::TextureWrapMode::{ClampToEdge, MirroredRepeat, Repeat};
    PreparedTextureOptions {
        magnification: match options.magnification {
            Nearest => PreparedFilter::Nearest,
            Linear => PreparedFilter::Linear,
        },
        minification: match options.minification {
            Nearest => PreparedFilter::Nearest,
            Linear => PreparedFilter::Linear,
        },
        wrap_mode: match options.wrap_mode {
            ClampToEdge => PreparedWrapMode::ClampToEdge,
            Repeat => PreparedWrapMode::Repeat,
            MirroredRepeat => PreparedWrapMode::MirroredRepeat,
        },
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use egui::{
        Color32, ColorImage, Mesh, PaintCallback, Pos2, Rect, TextureId, TextureOptions,
        TexturesDelta,
        epaint::{ImageDelta, Vertex},
    };

    use super::*;

    #[test]
    fn scissors_floor_ceil_and_clamp_at_supported_dpi() {
        let cases = [
            (1.0, [1, 2], [4, 4]),
            (1.5, [1, 3], [6, 6]),
            (2.0, [2, 4], [7, 8]),
        ];
        for (scale, expected_offset, expected_extent) in cases {
            let scissor = physical_scissor(
                Rect::from_min_max(Pos2::new(1.1, 2.0), Pos2::new(4.4, 5.6)),
                scale,
                [20, 20],
                0,
            )
            .unwrap();
            assert_eq!(scissor.offset, expected_offset, "scale {scale}");
            assert_eq!(scissor.extent, expected_extent, "scale {scale}");
        }

        let clipped = physical_scissor(
            Rect::from_min_max(Pos2::new(-4.0, 7.2), Pos2::new(99.0, 12.0)),
            1.5,
            [10, 12],
            0,
        )
        .unwrap();
        assert_eq!(clipped.offset, [0, 10]);
        assert_eq!(clipped.extent, [10, 2]);
    }

    #[test]
    fn full_partial_and_free_are_applied_in_order() {
        let id = TextureId::Managed(4);
        let mut preparer = OverlayPreparer::new(OverlayLimits::default());
        let initial = TexturesDelta {
            set: vec![(
                id,
                ImageDelta::full(
                    color_image(
                        [2, 2],
                        &[Color32::RED, Color32::GREEN, Color32::BLUE, Color32::WHITE],
                    ),
                    TextureOptions::NEAREST,
                ),
            )],
            free: Vec::new(),
        };
        preparer
            .prepare(&initial, &[], 1.0, [8, 8])
            .expect("full texture update");

        let partial = TexturesDelta {
            set: vec![(
                id,
                ImageDelta::partial(
                    [1, 0],
                    color_image([1, 2], &[Color32::BLACK, Color32::YELLOW]),
                    TextureOptions::LINEAR,
                ),
            )],
            free: vec![id],
        };
        let frame = preparer
            .prepare(&partial, &[triangle(id, test_rect())], 1.0, [8, 8])
            .expect("partial update remains available to freeing frame");
        assert_eq!(frame.textures.len(), 1);
        assert_eq!(
            frame.textures[0].rgba8,
            rgba(&[Color32::RED, Color32::BLACK, Color32::BLUE, Color32::YELLOW,])
        );
        assert_eq!(
            frame.textures[0].options.magnification,
            PreparedFilter::Linear
        );
        assert_eq!(preparer.texture_count(), 0, "free applies after capture");
    }

    #[test]
    fn expands_indices_and_preserves_primitive_order() {
        let first = TextureId::Managed(0);
        let second = TextureId::User(7);
        let deltas = TexturesDelta {
            set: vec![full_white(first), full_white(second)],
            free: Vec::new(),
        };
        let mut first_mesh = mesh(first);
        first_mesh.indices = vec![2, 0, 1];
        let mut second_mesh = mesh(second);
        second_mesh.vertices[0].pos = Pos2::new(90.0, 91.0);
        second_mesh.indices = vec![0, 2, 1];
        let primitives = [
            ClippedPrimitive {
                clip_rect: Rect::from_min_max(Pos2::ZERO, Pos2::new(4.0, 4.0)),
                primitive: Primitive::Mesh(first_mesh),
            },
            ClippedPrimitive {
                clip_rect: Rect::from_min_max(Pos2::new(1.0, 1.0), Pos2::new(5.0, 5.0)),
                primitive: Primitive::Mesh(second_mesh),
            },
        ];
        let mut preparer = OverlayPreparer::new(OverlayLimits::default());
        let frame = preparer
            .prepare(&deltas, &primitives, 2.0, [20, 20])
            .unwrap();

        assert_eq!(frame.draws.len(), 2);
        assert_eq!(frame.draws[0].texture_id, PreparedTextureId::Managed(0));
        assert_eq!(frame.draws[0].vertices, 0..3);
        assert_eq!(frame.draws[1].texture_id, PreparedTextureId::User(7));
        assert_eq!(frame.draws[1].vertices, 3..6);
        assert_eq!(frame.vertices[0].position_points, [2.0, 2.0]);
        assert_eq!(frame.vertices[1].position_points, [0.0, 0.0]);
        assert_eq!(frame.vertices[3].position_points, [90.0, 91.0]);
        assert_eq!(frame.draws[1].scissor.offset, [2, 2]);
        assert_eq!(frame.draws[1].scissor.extent, [8, 8]);
        assert_eq!(
            frame
                .textures
                .iter()
                .map(|texture| texture.id)
                .collect::<Vec<_>>(),
            vec![PreparedTextureId::Managed(0), PreparedTextureId::User(7)]
        );
    }

    #[test]
    fn rejects_callbacks_missing_textures_and_bad_meshes_transactionally() {
        let mut preparer = OverlayPreparer::new(OverlayLimits::default());
        let callback = ClippedPrimitive {
            clip_rect: test_rect(),
            primitive: Primitive::Callback(PaintCallback {
                rect: test_rect(),
                callback: Arc::new(()),
            }),
        };
        assert_eq!(
            preparer.prepare(&TexturesDelta::default(), &[callback], 1.0, [8, 8]),
            Err(OverlayPrepareError::UnsupportedCallback { primitive: 0 })
        );

        let missing = triangle(TextureId::Managed(99), test_rect());
        assert_eq!(
            preparer.prepare(&TexturesDelta::default(), &[missing], 1.0, [8, 8]),
            Err(OverlayPrepareError::MissingTexture {
                texture: PreparedTextureId::Managed(99)
            })
        );

        let id = TextureId::Managed(1);
        let mut invalid = mesh(id);
        invalid.indices = vec![0, 1];
        assert_eq!(
            preparer.prepare(
                &TexturesDelta {
                    set: vec![full_white(id)],
                    free: Vec::new(),
                },
                &[ClippedPrimitive {
                    clip_rect: test_rect(),
                    primitive: Primitive::Mesh(invalid),
                }],
                1.0,
                [8, 8],
            ),
            Err(OverlayPrepareError::NonTriangularMesh {
                primitive: 0,
                index_count: 2
            })
        );
        assert_eq!(
            preparer.texture_count(),
            0,
            "failed frame did not commit set"
        );

        let mut out_of_bounds = mesh(id);
        out_of_bounds.indices = vec![0, 1, 8];
        assert_eq!(
            preparer.prepare(
                &TexturesDelta {
                    set: vec![full_white(id)],
                    free: Vec::new(),
                },
                &[ClippedPrimitive {
                    clip_rect: test_rect(),
                    primitive: Primitive::Mesh(out_of_bounds),
                }],
                1.0,
                [8, 8],
            ),
            Err(OverlayPrepareError::MeshIndexOutOfBounds {
                primitive: 0,
                index: 8,
                vertex_count: 3
            })
        );
    }

    #[test]
    fn rejects_delta_bounds_and_capacity_overflow() {
        let id = TextureId::Managed(0);
        let limits = OverlayLimits {
            max_texture_side: 2,
            max_textures: 1,
            max_texture_pixels: 4,
            max_vertices: 2,
        };
        let mut preparer = OverlayPreparer::new(limits);
        let oversized = TexturesDelta {
            set: vec![(
                id,
                ImageDelta::full(
                    ColorImage::filled([3, 1], Color32::WHITE),
                    TextureOptions::default(),
                ),
            )],
            free: Vec::new(),
        };
        assert_eq!(
            preparer.prepare(&oversized, &[], 1.0, [8, 8]),
            Err(OverlayPrepareError::TextureSize {
                texture: PreparedTextureId::Managed(0),
                size: [3, 1]
            })
        );

        preparer
            .prepare(
                &TexturesDelta {
                    set: vec![full_white(id)],
                    free: Vec::new(),
                },
                &[],
                1.0,
                [8, 8],
            )
            .unwrap();
        let bad_partial = TexturesDelta {
            set: vec![(
                id,
                ImageDelta::partial(
                    [1, 1],
                    ColorImage::filled([2, 1], Color32::BLACK),
                    TextureOptions::default(),
                ),
            )],
            free: Vec::new(),
        };
        assert_eq!(
            preparer.prepare(&bad_partial, &[], 1.0, [8, 8]),
            Err(OverlayPrepareError::TextureUpdateOutOfBounds {
                texture: PreparedTextureId::Managed(0)
            })
        );
        assert_eq!(
            preparer.prepare(
                &TexturesDelta::default(),
                &[triangle(id, test_rect())],
                1.0,
                [8, 8],
            ),
            Err(OverlayPrepareError::VertexOverflow { limit: 2 })
        );

        let mut count_limited = OverlayPreparer::new(OverlayLimits {
            max_textures: 1,
            ..OverlayLimits::default()
        });
        assert_eq!(
            count_limited.prepare(
                &TexturesDelta {
                    set: vec![
                        full_white(TextureId::Managed(0)),
                        full_white(TextureId::Managed(1)),
                    ],
                    free: Vec::new(),
                },
                &[],
                1.0,
                [8, 8],
            ),
            Err(OverlayPrepareError::TextureCountOverflow {
                requested: 2,
                limit: 1
            })
        );
        assert_eq!(count_limited.texture_count(), 0);

        let mut pixel_limited = OverlayPreparer::new(OverlayLimits {
            max_texture_pixels: 1,
            ..OverlayLimits::default()
        });
        assert_eq!(
            pixel_limited.prepare(
                &TexturesDelta {
                    set: vec![(
                        TextureId::Managed(0),
                        ImageDelta::full(
                            ColorImage::filled([2, 1], Color32::WHITE),
                            TextureOptions::default(),
                        ),
                    )],
                    free: Vec::new(),
                },
                &[],
                1.0,
                [8, 8],
            ),
            Err(OverlayPrepareError::TexturePixelOverflow { limit: 1 })
        );
        assert_eq!(pixel_limited.texture_count(), 0);
    }

    #[test]
    fn rejects_invalid_scale_and_clip() {
        let mut preparer = OverlayPreparer::new(OverlayLimits::default());
        assert_eq!(
            preparer.prepare(&TexturesDelta::default(), &[], 0.0, [1, 1]),
            Err(OverlayPrepareError::InvalidPixelsPerPoint(0.0))
        );
        let id = TextureId::Managed(0);
        let mut primitive = triangle(id, test_rect());
        primitive.clip_rect.min.x = f32::NAN;
        assert_eq!(
            preparer.prepare(
                &TexturesDelta {
                    set: vec![full_white(id)],
                    free: Vec::new(),
                },
                &[primitive],
                1.0,
                [8, 8]
            ),
            Err(OverlayPrepareError::InvalidClipRect { primitive: 0 })
        );
    }

    fn full_white(id: TextureId) -> (TextureId, ImageDelta) {
        (
            id,
            ImageDelta::full(
                ColorImage::filled([1, 1], Color32::WHITE),
                TextureOptions::default(),
            ),
        )
    }

    fn triangle(id: TextureId, clip_rect: Rect) -> ClippedPrimitive {
        ClippedPrimitive {
            clip_rect,
            primitive: Primitive::Mesh(mesh(id)),
        }
    }

    fn test_rect() -> Rect {
        Rect::from_min_max(Pos2::ZERO, Pos2::new(8.0, 8.0))
    }

    fn mesh(id: TextureId) -> Mesh {
        Mesh {
            indices: vec![0, 1, 2],
            vertices: vec![
                Vertex {
                    pos: Pos2::new(0.0, 0.0),
                    uv: Pos2::new(0.0, 0.0),
                    color: Color32::RED,
                },
                Vertex {
                    pos: Pos2::new(1.0, 1.0),
                    uv: Pos2::new(0.5, 0.5),
                    color: Color32::GREEN,
                },
                Vertex {
                    pos: Pos2::new(2.0, 2.0),
                    uv: Pos2::new(1.0, 1.0),
                    color: Color32::BLUE,
                },
            ],
            texture_id: id,
        }
    }

    fn color_image(size: [usize; 2], pixels: &[Color32]) -> ColorImage {
        ColorImage::new(size, pixels.to_vec())
    }

    fn rgba(colors: &[Color32]) -> Vec<u8> {
        colors.iter().flat_map(|color| color.to_array()).collect()
    }
}
