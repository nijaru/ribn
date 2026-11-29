//! Minimal GGUF metadata and tensor-directory reader.
//!
//! This crate owns the optional GGUF format boundary. It reads headers,
//! metadata, and tensor descriptors without loading bulk tensor data; model
//! execution remains owned by a provider and compute backend.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use ribn_foundation::{F32BlockStream, ScalarType, WeightTensorSpec};

mod iq3_s;
mod source;
mod tokenizer;
pub use source::GgufReader;
use source::Source;
pub use tokenizer::{
    ChatMessage, ChatTemplateOptions, GgufTokenizer, byte_token_symbol, token_symbol_byte,
};

const GGUF_MAGIC: u32 = 0x4655_4747;
const GGUF_VERSION: u32 = 3;
const DEFAULT_ALIGNMENT: u64 = 32;
const MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
const MAX_ARRAY_ITEMS: u64 = 1_000_000;
const MAX_METADATA_DEPTH: u32 = 16;
const MAX_TENSOR_DIMS: u32 = 16;
const MAX_TENSORS: u64 = 10_000_000;
const MAX_INITIAL_ITEMS: usize = 4096;
type DirectoryReader = io::Take<BufReader<File>>;

/// GGUF metadata value types from the on-disk format.
#[derive(Clone, Debug, PartialEq)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetadataValue {
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(value) => Some(value),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U8(value) => Some(u64::from(*value)),
            Self::U16(value) => Some(u64::from(*value)),
            Self::U32(value) => Some(u64::from(*value)),
            Self::U64(value) => Some(*value),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_i32(&self) -> Option<i32> {
        match self {
            Self::I8(value) => Some(i32::from(*value)),
            Self::I16(value) => Some(i32::from(*value)),
            Self::I32(value) => Some(*value),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(value) => Some(*value),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(value) => Some(*value),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct TensorInfo {
    name: String,
    dimensions: Vec<u64>,
    value_type: u32,
    offset: u64,
}

impl TensorInfo {
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub fn dimensions(&self) -> &[u64] {
        &self.dimensions
    }

    /// Raw GGML type ID. Keeping unknown IDs lossless avoids making this
    /// metadata reader reject newer quantization types.
    #[must_use]
    pub const fn value_type(&self) -> u32 {
        self.value_type
    }

    /// Offset relative to the beginning of aligned GGUF tensor data.
    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }

    /// # Errors
    ///
    /// Returns [`GgufError::ElementCountOverflow`] when the dimensions do not
    /// fit in a `u64` element count.
    pub fn element_count(&self) -> Result<u64, GgufError> {
        self.dimensions.iter().try_fold(1_u64, |count, dimension| {
            count
                .checked_mul(*dimension)
                .ok_or(GgufError::ElementCountOverflow)
        })
    }

    /// Encoded byte length for the supported GGML tensor types. Unknown types
    /// remain parseable but are rejected here until a backend provides their
    /// block layout.
    ///
    /// # Errors
    ///
    /// Returns an error when the tensor type is unsupported, its dimensions do
    /// not fit, or its dimensions are not valid for its quantization block.
    pub fn byte_len(&self) -> Result<u64, GgufError> {
        let (block_elements, block_bytes) = tensor_layout(self.value_type)?;
        let first_dimension = self
            .dimensions
            .first()
            .copied()
            .ok_or(GgufError::InvalidDimensionCount(0))?;
        if first_dimension % block_elements != 0 {
            return Err(GgufError::QuantizationDimensionMismatch {
                name: self.name.clone(),
                dimension: first_dimension,
                block_elements,
            });
        }
        let elements = self.element_count()?;
        if elements % block_elements != 0 {
            return Err(GgufError::QuantizationBlockMismatch {
                name: self.name.clone(),
                elements,
                block_elements,
            });
        }
        (elements / block_elements)
            .checked_mul(block_bytes)
            .ok_or(GgufError::TensorByteLengthOverflow)
    }
}

#[derive(Clone, Debug)]
pub struct GgufFile {
    source: Arc<Mutex<Source>>,
    path: PathBuf,
    version: u32,
    tensor_count: u64,
    metadata: BTreeMap<String, MetadataValue>,
    tensors: Vec<TensorInfo>,
    tensor_data_offset: u64,
    file_len: u64,
}

impl GgufFile {
    /// Open and parse the GGUF header, metadata, and tensor directory.
    ///
    /// Bulk tensor data is not read into memory. One descriptor pins the selected
    /// source for metadata and all readers, even if the path is replaced or removed.
    /// The selected file must not be modified in place while owners/readers live;
    /// this is not a copied or filesystem-enforced immutable snapshot.
    ///
    /// # Errors
    ///
    /// Returns [`GgufError`] for an invalid or unsupported GGUF file.
    pub fn open(path: impl Into<PathBuf>) -> Result<Self, GgufError> {
        let path = path.into();
        let file = File::open(&path).map_err(|error| GgufError::io(&path, &error))?;
        Self::read_from(file, path)
    }

    fn read_from(file: File, path: PathBuf) -> Result<Self, GgufError> {
        let file_metadata = file
            .metadata()
            .map_err(|error| GgufError::io(&path, &error))?;
        if !file_metadata.is_file() {
            return Err(GgufError::Io {
                path,
                message: "source is not a regular file".to_owned(),
            });
        }
        let file_len = file_metadata.len();
        let mut directory = BufReader::new(file).take(file_len);
        let reader = &mut directory;

        let magic = read_u32(reader, &path)?;
        if magic != GGUF_MAGIC {
            return Err(GgufError::InvalidMagic(magic));
        }
        let version = read_u32(reader, &path)?;
        if version != GGUF_VERSION {
            return Err(GgufError::UnsupportedVersion(version));
        }
        let tensor_count = read_count(reader, &path, "tensor", MAX_TENSORS)?;
        let metadata_count = read_count(reader, &path, "metadata", MAX_ARRAY_ITEMS)?;
        // Minimum serialized sizes, even for empty names and rank-zero tensors.
        if tensor_count * 24 + metadata_count * 13 > reader.limit() {
            return Err(GgufError::Truncated);
        }
        let mut metadata = BTreeMap::new();
        for _ in 0..metadata_count {
            let key = read_string(reader, &path)?;
            let value_type = read_u32(reader, &path)?;
            let value = read_value(reader, &path, value_type, 0)?;
            if metadata.insert(key.clone(), value).is_some() {
                return Err(GgufError::DuplicateMetadata(key));
            }
        }

        let tensors = read_tensor_directory(reader, &path, tensor_count)?;
        let alignment = match metadata.get("general.alignment") {
            Some(value) => value
                .as_u64()
                .ok_or_else(|| GgufError::MetadataTypeMismatch {
                    key: "general.alignment".to_owned(),
                })?,
            None => DEFAULT_ALIGNMENT,
        };
        if alignment == 0 || !alignment.is_power_of_two() {
            return Err(GgufError::InvalidAlignment(alignment));
        }
        let mut buffered = directory.into_inner();
        let directory_end = buffered
            .stream_position()
            .map_err(|error| GgufError::io(&path, &error))?;
        let tensor_data_offset = align(directory_end, alignment)?;
        if tensor_data_offset > file_len {
            return Err(GgufError::Truncated);
        }
        let mut names = BTreeSet::new();
        for tensor in &tensors {
            if !names.insert(tensor.name()) {
                return Err(GgufError::DuplicateTensor(tensor.name().to_owned()));
            }
            let remaining = file_len
                .checked_sub(tensor_data_offset)
                .ok_or(GgufError::Truncated)?;
            if tensor.offset() > remaining {
                return Err(GgufError::TensorOffsetOutOfBounds {
                    name: tensor.name().to_owned(),
                    offset: tensor.offset(),
                });
            }
        }

        Ok(Self {
            source: Arc::new(Mutex::new(Source {
                file: buffered.into_inner(),
                // BufReader may have read ahead of the directory.
                position: None,
            })),
            path,
            version,
            tensor_count,
            metadata,
            tensors,
            tensor_data_offset,
            file_len,
        })
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    #[must_use]
    pub const fn tensor_count(&self) -> u64 {
        self.tensor_count
    }

    #[must_use]
    pub fn metadata(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata.get(key)
    }

    #[must_use]
    pub fn metadata_map(&self) -> &BTreeMap<String, MetadataValue> {
        &self.metadata
    }

    #[must_use]
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    #[must_use]
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|tensor| tensor.name() == name)
    }

    /// Return the absolute byte range for one encoded tensor without reading
    /// its bulk data.
    ///
    /// # Errors
    ///
    /// Returns an error when the tensor is missing, unsupported, or outside the
    /// file bounds.
    pub fn tensor_data_range(&self, name: &str) -> Result<std::ops::Range<u64>, GgufError> {
        let tensor = self
            .tensor(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_owned()))?;
        let byte_len = tensor.byte_len()?;
        let start = self
            .tensor_data_offset
            .checked_add(tensor.offset())
            .ok_or(GgufError::TensorByteLengthOverflow)?;
        let end = start
            .checked_add(byte_len)
            .ok_or(GgufError::TensorByteLengthOverflow)?;
        if end > self.file_len {
            return Err(GgufError::TensorOffsetOutOfBounds {
                name: tensor.name().to_owned(),
                offset: tensor.offset(),
            });
        }
        Ok(start..end)
    }

    /// Read the complete artifact from the same source that supplied its metadata.
    /// Each reader has an independent cursor and retains the source after this
    /// metadata owner is dropped. No descriptor is opened per reader.
    #[must_use]
    pub fn reader(&self) -> GgufReader {
        GgufReader::new(Arc::clone(&self.source), 0..self.file_len)
    }

    /// Open a bounded streaming reader for one encoded tensor. This keeps bulk
    /// weights out of the metadata object and lets a backend choose its own
    /// chunking or mapping strategy.
    ///
    /// # Errors
    ///
    /// Returns an error when the tensor range is invalid. Payload I/O errors
    /// are reported by the reader.
    pub fn open_tensor(&self, name: &str) -> Result<TensorDataReader, GgufError> {
        let tensor = self
            .tensor(name)
            .ok_or_else(|| GgufError::MissingTensor(name.to_owned()))?;
        let value_type = tensor.value_type();
        let dimensions = tensor.dimensions().to_vec();
        let range = self.tensor_data_range(name)?;
        let spec = WeightTensorSpec::new(name, dimensions, ScalarType::F32)
            .map_err(|error| GgufError::InvalidTensorSpec(error.to_string()))?;
        Ok(TensorDataReader {
            path: self.path.clone(),
            reader: GgufReader::new(Arc::clone(&self.source), range),
            spec,
            value_type,
        })
    }

    #[must_use]
    pub const fn tensor_data_offset(&self) -> u64 {
        self.tensor_data_offset
    }

    /// Extract the embedded GPT-2/BPE vocabulary and merge table.
    ///
    /// The vocabulary is owned by the returned value so callers can build
    /// tokenizer lookup tables without retaining the parsed GGUF metadata.
    ///
    /// # Errors
    ///
    /// Returns [`GgufError::MissingMetadata`], [`GgufError::MetadataTypeMismatch`],
    /// or [`GgufError::InvalidTokenizer`] when tokenizer metadata is absent or
    /// internally inconsistent.
    pub fn tokenizer(&self) -> Result<GgufTokenizer, GgufError> {
        GgufTokenizer::from_metadata(&self.metadata)
    }
}

/// Sequential reader over one encoded tensor payload. The reader stops exactly
/// at the tensor's encoded byte length and cannot consume the next tensor.
///
/// All readers retain the same opened source descriptor, even after the metadata
/// owner is dropped. A checkpoint's hundreds of tensors do not need hundreds of
/// descriptors, and interleaved readers cannot disturb each other's cursor.
pub struct TensorDataReader {
    path: PathBuf,
    reader: GgufReader,
    spec: WeightTensorSpec,
    value_type: u32,
}

impl TensorDataReader {
    /// Read and dequantize the next complete block in this tensor payload.
    /// `None` means the bounded tensor range is exhausted. The GGML value type
    /// is captured when the reader is opened, so callers cannot decode a block
    /// with a type borrowed from another tensor.
    ///
    /// # Errors
    ///
    /// Returns [`GgufError::UnsupportedTensorType`] when no decoder exists,
    /// [`GgufError::TensorPayloadTruncated`] when the remaining range is not a
    /// complete block, or an I/O/dequantization error.
    pub fn read_dequantized_block(&mut self) -> Result<Option<Vec<f32>>, GgufError> {
        let (_, block_bytes) = tensor_layout(self.value_type)?;
        if self.remaining() == 0 {
            return Ok(None);
        }
        let block_bytes_u64 = block_bytes;
        if self.remaining() < block_bytes_u64 {
            return Err(GgufError::TensorPayloadTruncated {
                value_type: self.value_type,
                expected: block_bytes_u64,
                remaining: self.remaining(),
            });
        }
        let block_bytes =
            usize::try_from(block_bytes).map_err(|_| GgufError::TensorByteLengthOverflow)?;
        let mut encoded = vec![0; block_bytes];
        self.read_exact(&mut encoded)
            .map_err(|error| GgufError::io(&self.path, &error))?;
        dequantize_block(self.value_type, &encoded).map(Some)
    }

    /// The decoded F32 view, not the value type or byte length of the encoded range.
    #[must_use]
    pub fn spec(&self) -> &WeightTensorSpec {
        &self.spec
    }

    #[must_use]
    pub const fn value_type(&self) -> u32 {
        self.value_type
    }

    #[must_use]
    pub const fn remaining(&self) -> u64 {
        self.reader.remaining
    }

    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

impl F32BlockStream for TensorDataReader {
    type Error = GgufError;

    fn spec(&self) -> &WeightTensorSpec {
        self.spec()
    }

    fn next_block(&mut self) -> Result<Option<Vec<f32>>, Self::Error> {
        self.read_dequantized_block()
    }
}

impl Read for TensorDataReader {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        self.reader.read(buffer)
    }
}

/// Dequantize one complete GGML block into scalar `f32` values.
///
/// This deliberately operates on one block rather than allocating an entire
/// model tensor. Callers can stream or map a tensor and invoke it for each
/// block. The implementation covers the types present in the scalar and
/// common K-quant portions of the pinned Qwen3.8 artifact; unsupported IQ
/// variants remain explicit errors until their reference layouts are ported.
///
/// # Errors
///
/// Returns [`GgufError::UnsupportedTensorType`] for a type without a decoder,
/// or [`GgufError::InvalidTensorBlockLength`] when `encoded` is not exactly one
/// block for `value_type`.
pub fn dequantize_block(value_type: u32, encoded: &[u8]) -> Result<Vec<f32>, GgufError> {
    let (_, block_bytes) = tensor_layout(value_type)?;
    let expected = usize::try_from(block_bytes).map_err(|_| GgufError::TensorByteLengthOverflow)?;
    if encoded.len() != expected {
        return Err(GgufError::InvalidTensorBlockLength {
            value_type,
            expected,
            actual: encoded.len(),
        });
    }
    match value_type {
        0 => Ok(vec![f32::from_le_bytes([
            encoded[0], encoded[1], encoded[2], encoded[3],
        ])]),
        1 => Ok(vec![f16_to_f32(u16::from_le_bytes([
            encoded[0], encoded[1],
        ]))]),
        8 => Ok(dequantize_q8_0(encoded)),
        11 => Ok(dequantize_q3_k(encoded)),
        12 => Ok(dequantize_q4_k(encoded)),
        13 => Ok(dequantize_q5_k(encoded)),
        14 => Ok(dequantize_q6_k(encoded)),
        20 => Ok(dequantize_iq4_nl(encoded)),
        21 => Ok(iq3_s::dequantize_block(encoded)),
        23 => Ok(dequantize_iq4_xs(encoded)),
        _ => Err(GgufError::UnsupportedTensorType(value_type)),
    }
}

const QK_K: usize = 256;

fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits & 0x8000 == 0 { 1.0 } else { -1.0 };
    let exponent = (bits >> 10) & 0x1f;
    let fraction = bits & 0x03ff;
    match exponent {
        0 => sign * f32::from(fraction) * 2_f32.powi(-24),
        0x1f if fraction == 0 => sign * f32::INFINITY,
        0x1f => f32::NAN,
        exponent => {
            sign * (1.0 + f32::from(fraction) / 1024.0) * 2_f32.powi(i32::from(exponent) - 15)
        }
    }
}

fn read_f16(encoded: &[u8], offset: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([encoded[offset], encoded[offset + 1]]))
}

fn signed_scale(value: u8) -> i8 {
    value.wrapping_sub(32).cast_signed()
}

fn q4_k_scales(encoded: &[u8]) -> ([u8; 8], [u8; 8]) {
    let mut scales = [0; 8];
    let mut minima = [0; 8];
    for index in 0..4 {
        let low_scale = encoded[index] & 0x3f;
        let high_scale = (encoded[8 + index] & 0x0f) | ((encoded[index] >> 2) & 0x30);
        let low_min = encoded[4 + index] & 0x3f;
        let high_min = (encoded[8 + index] >> 4) | ((encoded[4 + index] >> 2) & 0x30);
        scales[index] = low_scale;
        scales[index + 4] = high_scale;
        minima[index] = low_min;
        minima[index + 4] = high_min;
    }
    (scales, minima)
}

fn dequantize_q8_0(encoded: &[u8]) -> Vec<f32> {
    let scale = read_f16(encoded, 0);
    (0..32)
        .map(|index| scale * f32::from(i8::from_le_bytes([encoded[2 + index]])))
        .collect()
}

fn dequantize_q4_k(encoded: &[u8]) -> Vec<f32> {
    let scale = read_f16(encoded, 0);
    let minimum_scale = read_f16(encoded, 2);
    let (scales, minima) = q4_k_scales(&encoded[4..16]);
    let mut output = Vec::with_capacity(QK_K);
    for group in 0..8 {
        let data_offset = 16 + (group / 2) * 32;
        let shift = (group % 2) * 4;
        let group_scale = scale * f32::from(scales[group]);
        let group_minimum = minimum_scale * f32::from(minima[group]);
        for index in 0..32 {
            let quantized = (encoded[data_offset + index] >> shift) & 0x0f;
            output.push(group_scale * f32::from(quantized) - group_minimum);
        }
    }
    output
}

fn dequantize_q5_k(encoded: &[u8]) -> Vec<f32> {
    let scale = read_f16(encoded, 0);
    let minimum_scale = read_f16(encoded, 2);
    let (scales, minima) = q4_k_scales(&encoded[4..16]);
    let high_bits = &encoded[16..48];
    let low_bits = &encoded[48..];
    let mut output = Vec::with_capacity(QK_K);
    for group in 0..8 {
        let data_offset = (group / 2) * 32;
        let shift = (group % 2) * 4;
        let group_scale = scale * f32::from(scales[group]);
        let group_minimum = minimum_scale * f32::from(minima[group]);
        for index in 0..32 {
            let low = (low_bits[data_offset + index] >> shift) & 0x0f;
            let high = (high_bits[index] >> group) & 1;
            output.push(group_scale * f32::from(low | (high << 4)) - group_minimum);
        }
    }
    output
}

fn dequantize_q6_k(encoded: &[u8]) -> Vec<f32> {
    let low_bits = &encoded[..128];
    let high_bits = &encoded[128..192];
    let scales = &encoded[192..208];
    let scale = read_f16(encoded, 208);
    let mut output = Vec::with_capacity(QK_K);
    for group in 0..8 {
        let chunk = group / 4;
        let variant = group % 4;
        let low_offset = chunk * 64 + (variant % 2) * 32;
        let low_shift = if variant < 2 { 0 } else { 4 };
        let high_offset = chunk * 32;
        let high_shift = variant % 4;
        for half in 0..2 {
            let scale_index = group * 2 + half;
            let group_scale = scale * f32::from(i8::from_le_bytes([scales[scale_index]]));
            for index in 0..16 {
                let position = half * 16 + index;
                let low = (low_bits[low_offset + position] >> low_shift) & 0x0f;
                let high = (high_bits[high_offset + position] >> (high_shift * 2)) & 0x03;
                let quantized = i16::from(low | (high << 4)) - 32;
                output.push(group_scale * f32::from(quantized));
            }
        }
    }
    output
}

fn dequantize_q3_k(encoded: &[u8]) -> Vec<f32> {
    let high_bits = &encoded[..32];
    let low_bits = &encoded[32..96];
    let packed_scales = &encoded[96..108];
    let scale = read_f16(encoded, 108);
    let mut scales = [0_i8; 16];
    for index in 0..8 {
        let low_scale = (packed_scales[index] & 0x0f)
            | (((packed_scales[8 + index % 4] >> ((index / 4) * 2)) & 0x03) << 4);
        let high_slot = index + 8;
        let high_scale = (packed_scales[index] >> 4)
            | (((packed_scales[8 + high_slot % 4] >> ((high_slot / 4) * 2)) & 0x03) << 4);
        scales[index] = signed_scale(low_scale);
        scales[index + 8] = signed_scale(high_scale);
    }
    let mut output = Vec::with_capacity(QK_K);
    for (group, &packed_scale) in scales.iter().enumerate() {
        let chunk = group / 8;
        let variant = (group / 2) % 4;
        let half = group % 2;
        let low_offset = chunk * 32 + half * 16;
        let high_offset = half * 16;
        let group_scale = scale * f32::from(packed_scale);
        for index in 0..16 {
            let low = (low_bits[low_offset + index] >> (variant * 2)) & 0x03;
            let high = ((high_bits[high_offset + index] >> (group / 2)) & 1) ^ 1;
            let quantized = i16::from(low) - i16::from(high) * 4;
            output.push(group_scale * f32::from(quantized));
        }
    }
    output
}

fn dequantize_iq4_nl(encoded: &[u8]) -> Vec<f32> {
    const K_VALUES: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let scale = read_f16(encoded, 0);
    let mut output = Vec::with_capacity(32);
    for index in 0..16 {
        let byte = encoded[2 + index];
        output.push(scale * f32::from(K_VALUES[usize::from(byte & 0x0f)]));
    }
    for index in 0..16 {
        let byte = encoded[2 + index];
        output.push(scale * f32::from(K_VALUES[usize::from(byte >> 4)]));
    }
    output
}

fn dequantize_iq4_xs(encoded: &[u8]) -> Vec<f32> {
    const K_VALUES: [i8; 16] = [
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    ];
    let scale = read_f16(encoded, 0);
    let high_scales = u16::from_le_bytes([encoded[2], encoded[3]]);
    let low_scales = &encoded[4..8];
    let quantized = &encoded[8..];
    let mut output = Vec::with_capacity(QK_K);
    for group in 0..8 {
        let low = (low_scales[group / 2] >> ((group % 2) * 4)) & 0x0f;
        let high = u8::try_from((high_scales >> (group * 2)) & 0x03)
            .expect("IQ4_XS high scale fits in two bits");
        let group_scale = scale * f32::from(signed_scale(low | (high << 4)));
        let data_offset = group * 16;
        for index in 0..16 {
            let byte = quantized[data_offset + index];
            output.push(group_scale * f32::from(K_VALUES[usize::from(byte & 0x0f)]));
        }
        for index in 0..16 {
            let byte = quantized[data_offset + index];
            output.push(group_scale * f32::from(K_VALUES[usize::from(byte >> 4)]));
        }
    }
    output
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum GgufError {
    Io {
        path: PathBuf,
        message: String,
    },
    InvalidMagic(u32),
    UnsupportedVersion(u32),
    UnexpectedEof,
    InvalidUtf8,
    InvalidValueType(u32),
    InvalidBool(u8),
    InvalidLength {
        kind: &'static str,
        value: u64,
    },
    CountOverflow(&'static str),
    ArrayNestingTooDeep,
    DuplicateMetadata(String),
    DuplicateTensor(String),
    InvalidDimensionCount(u32),
    InvalidAlignment(u64),
    Truncated,
    TensorOffsetOutOfBounds {
        name: String,
        offset: u64,
    },
    MissingMetadata(String),
    MetadataTypeMismatch {
        key: String,
    },
    UnsupportedArchitecture(String),
    InvalidModelConfiguration(&'static str),
    InvalidTokenizer(&'static str),
    TokenizerEncoding {
        detail: String,
    },
    InvalidTensorBlockLength {
        value_type: u32,
        expected: usize,
        actual: usize,
    },
    TensorPayloadTruncated {
        value_type: u32,
        expected: u64,
        remaining: u64,
    },
    MissingTensor(String),
    InvalidTensorSpec(String),
    InvalidWeightBinding(String),
    UnsupportedPromptFormat(&'static str),
    UnsupportedTensorType(u32),
    ElementCountOverflow,
    TensorByteLengthOverflow,
    QuantizationBlockMismatch {
        name: String,
        elements: u64,
        block_elements: u64,
    },
    QuantizationDimensionMismatch {
        name: String,
        dimension: u64,
        block_elements: u64,
    },
}

impl GgufError {
    fn io(path: &Path, error: &io::Error) -> Self {
        if error.kind() == io::ErrorKind::UnexpectedEof {
            Self::UnexpectedEof
        } else {
            Self::Io {
                path: path.to_path_buf(),
                message: error.to_string(),
            }
        }
    }
}

impl std::fmt::Display for GgufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io { path, message } => {
                write!(f, "could not read GGUF {}: {message}", path.display())
            }
            Self::InvalidMagic(value) => write!(f, "invalid GGUF magic 0x{value:08x}"),
            Self::UnsupportedVersion(value) => write!(f, "unsupported GGUF version {value}"),
            Self::UnexpectedEof => f.write_str("truncated GGUF value"),
            Self::InvalidUtf8 => f.write_str("GGUF string is not valid UTF-8"),
            Self::InvalidValueType(value) => write!(f, "invalid GGUF metadata value type {value}"),
            Self::InvalidBool(value) => write!(f, "invalid GGUF boolean value {value}"),
            Self::InvalidLength { kind, value } => {
                write!(f, "GGUF {kind} length {value} exceeds the parser bound")
            }
            Self::CountOverflow(kind) => write!(f, "GGUF {kind} count does not fit this platform"),
            Self::ArrayNestingTooDeep => f.write_str("GGUF metadata array nesting is too deep"),
            Self::DuplicateMetadata(key) => write!(f, "duplicate GGUF metadata key {key:?}"),
            Self::DuplicateTensor(name) => write!(f, "duplicate GGUF tensor name {name:?}"),
            Self::InvalidDimensionCount(value) => {
                write!(f, "invalid GGUF tensor dimension count {value}")
            }
            Self::InvalidAlignment(value) => {
                write!(f, "invalid GGUF tensor-data alignment {value}")
            }
            Self::Truncated => f.write_str("GGUF tensor directory points past the file"),
            Self::TensorOffsetOutOfBounds { name, offset } => {
                write!(f, "GGUF tensor {name:?} has out-of-bounds offset {offset}")
            }
            Self::MissingMetadata(key) => write!(f, "missing GGUF metadata key {key:?}"),
            Self::MetadataTypeMismatch { key } => {
                write!(f, "GGUF metadata key {key:?} has an unexpected type")
            }
            Self::UnsupportedArchitecture(architecture) => {
                write!(f, "unsupported GGUF architecture {architecture:?}")
            }
            Self::InvalidModelConfiguration(reason) => {
                write!(f, "invalid model configuration: {reason}")
            }
            Self::InvalidTokenizer(reason) => {
                write!(f, "invalid GGUF tokenizer metadata: {reason}")
            }
            Self::TokenizerEncoding { detail } => {
                write!(f, "GGUF tokenizer encoding failed: {detail}")
            }
            Self::InvalidTensorBlockLength {
                value_type,
                expected,
                actual,
            } => write!(
                f,
                "GGML tensor type {value_type} requires {expected} bytes per block, got {actual}"
            ),
            Self::TensorPayloadTruncated {
                value_type,
                expected,
                remaining,
            } => write!(
                f,
                "GGML tensor type {value_type} needs {expected} bytes for the next block, but only {remaining} remain"
            ),
            Self::MissingTensor(name) => write!(f, "GGUF tensor {name:?} was not found"),
            Self::InvalidTensorSpec(reason) => {
                write!(f, "invalid GGUF tensor stream specification: {reason}")
            }
            Self::InvalidWeightBinding(reason) => {
                write!(f, "invalid GGUF weight binding: {reason}")
            }
            Self::UnsupportedPromptFormat(reason) => {
                write!(f, "unsupported prompt format: {reason}")
            }
            Self::UnsupportedTensorType(value) => {
                write!(f, "unsupported GGML tensor type {value}")
            }
            Self::ElementCountOverflow => f.write_str("GGUF tensor element count overflowed"),
            Self::TensorByteLengthOverflow => f.write_str("GGUF tensor byte length overflowed"),
            Self::QuantizationBlockMismatch {
                name,
                elements,
                block_elements,
            } => write!(
                f,
                "GGUF tensor {name:?} has {elements} elements, not divisible by block size {block_elements}"
            ),
            Self::QuantizationDimensionMismatch {
                name,
                dimension,
                block_elements,
            } => write!(
                f,
                "GGUF tensor {name:?} first dimension {dimension} is not divisible by block size {block_elements}"
            ),
        }
    }
}

impl std::error::Error for GgufError {}

fn required_string(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<String, GgufError> {
    metadata
        .get(key)
        .ok_or_else(|| GgufError::MissingMetadata(key.to_owned()))?
        .as_str()
        .map(ToOwned::to_owned)
        .ok_or_else(|| GgufError::MetadataTypeMismatch {
            key: key.to_owned(),
        })
}

fn required_string_array(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<Vec<String>, GgufError> {
    let values = metadata
        .get(key)
        .ok_or_else(|| GgufError::MissingMetadata(key.to_owned()))?;
    let MetadataValue::Array(values) = values else {
        return Err(GgufError::MetadataTypeMismatch {
            key: key.to_owned(),
        });
    };
    values
        .iter()
        .map(|value| {
            value
                .as_str()
                .map(ToOwned::to_owned)
                .ok_or_else(|| GgufError::MetadataTypeMismatch {
                    key: key.to_owned(),
                })
        })
        .collect()
}

fn required_i32_array(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<Vec<i32>, GgufError> {
    let values = metadata
        .get(key)
        .ok_or_else(|| GgufError::MissingMetadata(key.to_owned()))?;
    let MetadataValue::Array(values) = values else {
        return Err(GgufError::MetadataTypeMismatch {
            key: key.to_owned(),
        });
    };
    values
        .iter()
        .map(|value| {
            value
                .as_i32()
                .ok_or_else(|| GgufError::MetadataTypeMismatch {
                    key: key.to_owned(),
                })
        })
        .collect()
}

fn optional_u32(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<Option<u32>, GgufError> {
    metadata
        .get(key)
        .map(|value| {
            value
                .as_u64()
                .ok_or_else(|| GgufError::MetadataTypeMismatch {
                    key: key.to_owned(),
                })
                .and_then(|value| {
                    u32::try_from(value).map_err(|_| GgufError::MetadataTypeMismatch {
                        key: key.to_owned(),
                    })
                })
        })
        .transpose()
}

fn optional_u32_array(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<Vec<u32>, GgufError> {
    let Some(value) = metadata.get(key) else {
        return Ok(Vec::new());
    };
    let MetadataValue::Array(values) = value else {
        return Err(GgufError::MetadataTypeMismatch {
            key: key.to_owned(),
        });
    };
    values
        .iter()
        .map(|value| {
            value
                .as_u64()
                .ok_or_else(|| GgufError::MetadataTypeMismatch {
                    key: key.to_owned(),
                })
                .and_then(|value| {
                    u32::try_from(value).map_err(|_| GgufError::MetadataTypeMismatch {
                        key: key.to_owned(),
                    })
                })
        })
        .collect()
}

fn required_u64(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<u64, GgufError> {
    metadata
        .get(key)
        .ok_or_else(|| GgufError::MissingMetadata(key.to_owned()))?
        .as_u64()
        .ok_or_else(|| GgufError::MetadataTypeMismatch {
            key: key.to_owned(),
        })
}

fn required_u32(
    metadata: &BTreeMap<String, MetadataValue>,
    key: &'static str,
) -> Result<u32, GgufError> {
    let value = required_u64(metadata, key)?;
    u32::try_from(value).map_err(|_| GgufError::MetadataTypeMismatch {
        key: key.to_owned(),
    })
}

fn tensor_layout(value_type: u32) -> Result<(u64, u64), GgufError> {
    match value_type {
        0 | 26 => Ok((1, 4)),
        1 | 25 | 30 => Ok((1, 2)),
        2 | 20 => Ok((32, 18)),
        3 => Ok((32, 20)),
        6 => Ok((32, 22)),
        7 => Ok((32, 24)),
        8 => Ok((32, 34)),
        9 => Ok((32, 36)),
        10 => Ok((256, 84)),
        11 | 21 => Ok((256, 110)),
        12 => Ok((256, 144)),
        13 => Ok((256, 176)),
        14 => Ok((256, 210)),
        15 => Ok((256, 292)),
        16 | 35 => Ok((256, 66)),
        17 => Ok((256, 74)),
        18 => Ok((256, 98)),
        19 => Ok((256, 50)),
        22 => Ok((256, 82)),
        23 => Ok((256, 136)),
        24 => Ok((1, 1)),
        27 | 28 => Ok((1, 8)),
        29 => Ok((256, 56)),
        34 => Ok((256, 54)),
        39 => Ok((32, 17)),
        40 => Ok((64, 36)),
        41 => Ok((128, 18)),
        42 => Ok((64, 18)),
        other => Err(GgufError::UnsupportedTensorType(other)),
    }
}

fn read_tensor_directory(
    reader: &mut DirectoryReader,
    path: &Path,
    tensor_count: u64,
) -> Result<Vec<TensorInfo>, GgufError> {
    let mut tensors = Vec::with_capacity(
        usize::try_from(tensor_count)
            .map_err(|_| GgufError::CountOverflow("tensor"))?
            .min(MAX_INITIAL_ITEMS),
    );
    for _ in 0..tensor_count {
        let name = read_string(reader, path)?;
        let dimension_count = read_u32(reader, path)?;
        if dimension_count > MAX_TENSOR_DIMS {
            return Err(GgufError::InvalidDimensionCount(dimension_count));
        }
        let mut dimensions = Vec::with_capacity(
            usize::try_from(dimension_count)
                .map_err(|_| GgufError::CountOverflow("tensor dimension"))?,
        );
        for _ in 0..dimension_count {
            dimensions.push(read_u64(reader, path)?);
        }
        let value_type = read_u32(reader, path)?;
        let offset = read_u64(reader, path)?;
        tensors.push(TensorInfo {
            name,
            dimensions,
            value_type,
            offset,
        });
    }
    Ok(tensors)
}

fn read_value(
    reader: &mut DirectoryReader,
    path: &Path,
    value_type: u32,
    depth: u32,
) -> Result<MetadataValue, GgufError> {
    if depth > MAX_METADATA_DEPTH {
        return Err(GgufError::ArrayNestingTooDeep);
    }
    match value_type {
        0 => Ok(MetadataValue::U8(read_u8(reader, path)?)),
        1 => Ok(MetadataValue::I8(read_u8(reader, path)?.cast_signed())),
        2 => Ok(MetadataValue::U16(read_u16(reader, path)?)),
        3 => Ok(MetadataValue::I16(read_u16(reader, path)?.cast_signed())),
        4 => Ok(MetadataValue::U32(read_u32(reader, path)?)),
        5 => Ok(MetadataValue::I32(read_u32(reader, path)?.cast_signed())),
        6 => Ok(MetadataValue::F32(f32::from_bits(read_u32(reader, path)?))),
        7 => {
            let value = read_u8(reader, path)?;
            match value {
                0 => Ok(MetadataValue::Bool(false)),
                1 => Ok(MetadataValue::Bool(true)),
                _ => Err(GgufError::InvalidBool(value)),
            }
        }
        8 => Ok(MetadataValue::String(read_string(reader, path)?)),
        9 => {
            let element_type = read_u32(reader, path)?;
            let count = read_count(reader, path, "array", MAX_ARRAY_ITEMS)?;
            let min_element_bytes = match element_type {
                0 | 1 | 7 => 1,
                2 | 3 => 2,
                4..=6 => 4,
                8 | 10..=12 => 8,
                9 => 12,
                other => return Err(GgufError::InvalidValueType(other)),
            };
            if count * min_element_bytes > reader.limit() {
                return Err(GgufError::Truncated);
            }
            let mut values = Vec::with_capacity(
                usize::try_from(count)
                    .map_err(|_| GgufError::CountOverflow("array"))?
                    .min(MAX_INITIAL_ITEMS),
            );
            for _ in 0..count {
                values.push(read_value(reader, path, element_type, depth + 1)?);
            }
            Ok(MetadataValue::Array(values))
        }
        10 => Ok(MetadataValue::U64(read_u64(reader, path)?)),
        11 => Ok(MetadataValue::I64(read_u64(reader, path)?.cast_signed())),
        12 => Ok(MetadataValue::F64(f64::from_bits(read_u64(reader, path)?))),
        other => Err(GgufError::InvalidValueType(other)),
    }
}

fn read_count<R: Read>(
    reader: &mut R,
    path: &Path,
    kind: &'static str,
    max: u64,
) -> Result<u64, GgufError> {
    let count = read_u64(reader, path)?;
    if count > max {
        return Err(GgufError::InvalidLength { kind, value: count });
    }
    Ok(count)
}

fn read_string(reader: &mut DirectoryReader, path: &Path) -> Result<String, GgufError> {
    let length = read_u64(reader, path)?;
    if length > MAX_STRING_BYTES {
        return Err(GgufError::InvalidLength {
            kind: "string",
            value: length,
        });
    }
    if length > reader.limit() {
        return Err(GgufError::Truncated);
    }
    let length = usize::try_from(length).map_err(|_| GgufError::CountOverflow("string"))?;
    let mut bytes = vec![0; length];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| GgufError::io(path, &error))?;
    String::from_utf8(bytes).map_err(|_| GgufError::InvalidUtf8)
}

fn read_u8<R: Read>(reader: &mut R, path: &Path) -> Result<u8, GgufError> {
    let mut bytes = [0; 1];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| GgufError::io(path, &error))?;
    Ok(bytes[0])
}

fn read_u16<R: Read>(reader: &mut R, path: &Path) -> Result<u16, GgufError> {
    let mut bytes = [0; 2];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| GgufError::io(path, &error))?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32<R: Read>(reader: &mut R, path: &Path) -> Result<u32, GgufError> {
    let mut bytes = [0; 4];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| GgufError::io(path, &error))?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64<R: Read>(reader: &mut R, path: &Path) -> Result<u64, GgufError> {
    let mut bytes = [0; 8];
    reader
        .read_exact(&mut bytes)
        .map_err(|error| GgufError::io(path, &error))?;
    Ok(u64::from_le_bytes(bytes))
}

fn align(value: u64, alignment: u64) -> Result<u64, GgufError> {
    let remainder = value % alignment;
    if remainder == 0 {
        Ok(value)
    } else {
        value
            .checked_add(alignment - remainder)
            .ok_or(GgufError::Truncated)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_fixture(bytes: &[u8]) -> Result<GgufFile, GgufError> {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "engine-gguf-{}-parse-{id}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, bytes).expect("write fixture");
        let result = GgufFile::open(&path);
        std::fs::remove_file(path).expect("remove fixture path");
        result
    }

    fn push_u32(bytes: &mut Vec<u8>, value: u32) {
        bytes.extend(value.to_le_bytes());
    }

    fn push_u64(bytes: &mut Vec<u8>, value: u64) {
        bytes.extend(value.to_le_bytes());
    }

    fn push_string(bytes: &mut Vec<u8>, value: &str) {
        push_u64(bytes, value.len() as u64);
        bytes.extend(value.as_bytes());
    }

    fn fixture() -> Vec<u8> {
        let mut bytes = Vec::new();
        push_u32(&mut bytes, GGUF_MAGIC);
        push_u32(&mut bytes, GGUF_VERSION);
        push_u64(&mut bytes, 1);
        push_u64(&mut bytes, 3);

        push_string(&mut bytes, "general.architecture");
        push_u32(&mut bytes, 8);
        push_string(&mut bytes, "qwen3");
        push_string(&mut bytes, "general.alignment");
        push_u32(&mut bytes, 4);
        push_u32(&mut bytes, 32);
        push_string(&mut bytes, "test.array");
        push_u32(&mut bytes, 9);
        push_u32(&mut bytes, 4);
        push_u64(&mut bytes, 2);
        push_u32(&mut bytes, 1);
        push_u32(&mut bytes, 0);

        push_string(&mut bytes, "token_embd.weight");
        push_u32(&mut bytes, 2);
        push_u64(&mut bytes, 4);
        push_u64(&mut bytes, 8);
        push_u32(&mut bytes, 1);
        push_u64(&mut bytes, 0);
        bytes.resize(bytes.len() + 256, 0);
        bytes
    }

    fn header(tensors: u64, metadata: u64) -> Vec<u8> {
        let mut bytes = Vec::new();
        push_u32(&mut bytes, GGUF_MAGIC);
        push_u32(&mut bytes, GGUF_VERSION);
        push_u64(&mut bytes, tensors);
        push_u64(&mut bytes, metadata);
        bytes
    }

    #[test]
    fn directory_counts_must_fit_the_backing_file() {
        assert!(matches!(
            parse_fixture(&header(MAX_TENSORS, 0)),
            Err(GgufError::Truncated)
        ));
        assert!(matches!(
            parse_fixture(&header(0, MAX_ARRAY_ITEMS)),
            Err(GgufError::Truncated)
        ));

        let mut bytes = header(0, 1);
        push_string(&mut bytes, "array");
        push_u32(&mut bytes, 9);
        push_u32(&mut bytes, 4);
        push_u64(&mut bytes, MAX_ARRAY_ITEMS);
        assert!(matches!(parse_fixture(&bytes), Err(GgufError::Truncated)));
    }

    #[test]
    fn string_lengths_must_fit_the_backing_file() {
        let mut bytes = header(0, 1);
        push_string(&mut bytes, "string");
        push_u32(&mut bytes, 8);
        push_u64(&mut bytes, MAX_STRING_BYTES);
        assert!(matches!(parse_fixture(&bytes), Err(GgufError::Truncated)));
    }

    #[test]
    fn duplicate_tensor_names_are_rejected() {
        let mut bytes = header(2, 0);
        for offset in [0, 32] {
            push_string(&mut bytes, "dup");
            push_u32(&mut bytes, 1);
            push_u64(&mut bytes, 1);
            push_u32(&mut bytes, 0);
            push_u64(&mut bytes, offset);
        }
        bytes.resize(128, 0);
        assert!(
            matches!(parse_fixture(&bytes), Err(GgufError::DuplicateTensor(name)) if name == "dup")
        );
    }

    #[test]
    fn non_unsigned_alignment_is_rejected() {
        let mut bytes = header(0, 1);
        push_string(&mut bytes, "general.alignment");
        push_u32(&mut bytes, 5);
        push_u32(&mut bytes, 32);
        bytes.resize(64, 0);
        assert!(
            matches!(parse_fixture(&bytes), Err(GgufError::MetadataTypeMismatch { key })
            if key == "general.alignment")
        );
    }

    #[test]
    fn model_configuration_error_is_architecture_neutral() {
        assert_eq!(
            GgufError::InvalidModelConfiguration("invalid context").to_string(),
            "invalid model configuration: invalid context"
        );
    }

    #[test]
    fn source_directory_is_rejected_as_a_non_regular_file() {
        assert!(matches!(GgufFile::open(std::env::temp_dir()),
            Err(GgufError::Io { message, .. }) if message == "source is not a regular file"));
    }

    #[test]
    fn tensor_read_reports_file_truncation_as_an_error() {
        let path =
            std::env::temp_dir().join(format!("engine-gguf-{}-truncate.gguf", std::process::id()));
        std::fs::write(&path, fixture()).unwrap();
        let parsed = GgufFile::open(&path).unwrap();
        let mut tensor = parsed.open_tensor("token_embd.weight").unwrap();
        let start = parsed.tensor_data_range("token_embd.weight").unwrap().start;
        File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_len(start + 1)
            .unwrap();
        std::fs::remove_file(path).unwrap();

        let mut buffer = [0; 64];
        assert_eq!(tensor.read(&mut buffer).unwrap(), 1);
        assert_eq!(
            tensor.read(&mut buffer).unwrap_err().kind(),
            io::ErrorKind::UnexpectedEof
        );
    }

    #[test]
    fn parses_metadata_and_tensor_directory_without_loading_tensor_data() {
        let parsed = parse_fixture(&fixture()).expect("valid fixture");
        assert_eq!(parsed.version(), 3);
        assert_eq!(parsed.tensor_count(), 1);
        assert_eq!(
            parsed
                .metadata("general.architecture")
                .and_then(MetadataValue::as_str),
            Some("qwen3")
        );
        assert_eq!(
            parsed
                .metadata("general.alignment")
                .and_then(MetadataValue::as_u64),
            Some(32)
        );
        assert_eq!(parsed.tensors()[0].name(), "token_embd.weight");
        assert_eq!(parsed.tensors()[0].dimensions(), &[4, 8]);
        assert_eq!(parsed.tensors()[0].value_type(), 1);
        assert_eq!(parsed.tensors()[0].offset(), 0);
        let range = parsed
            .tensor_data_range("token_embd.weight")
            .expect("tensor range");
        assert_eq!(range.end - range.start, 64);
    }

    /// Count only this test's source, not unrelated concurrently running tests.
    #[cfg(target_os = "linux")]
    fn source_descriptors(path: &Path) -> usize {
        let path = std::fs::canonicalize(path).expect("canonical source path");
        std::fs::read_dir("/proc/self/fd")
            .expect("enumerate process descriptors")
            .filter_map(|entry| std::fs::read_link(entry.ok()?.path()).ok())
            .filter(|target| target == &path)
            .count()
    }

    /// A checkpoint has hundreds of tensors and a caller may open a reader for
    /// each before reading any. Holding a descriptor per reader exhausted this
    /// process's 1024-descriptor limit on a real 27B artifact, so opening a
    /// reader must not cost another descriptor, whether unread, active or exhausted.
    #[cfg(target_os = "linux")]
    #[test]
    fn tensor_readers_share_one_source_descriptor() {
        let path = std::env::temp_dir().join(format!("engine-gguf-{}-fd.gguf", std::process::id()));
        std::fs::write(&path, fixture()).expect("write fixture");
        let parsed = GgufFile::open(&path).expect("open fixture");
        assert_eq!(source_descriptors(&path), 1);

        let mut readers = (0..512)
            .map(|_| parsed.open_tensor("token_embd.weight").expect("reader"))
            .collect::<Vec<_>>();
        assert_eq!(source_descriptors(&path), 1);

        // Partially reading every tensor must not open a descriptor per reader.
        for reader in &mut readers {
            reader.read_exact(&mut [0; 1]).expect("partial payload");
        }
        assert_eq!(source_descriptors(&path), 1);
        // Exhausting a reader still needs no additional descriptor.
        let mut payload = Vec::new();
        readers[0].read_to_end(&mut payload).expect("read payload");
        assert_eq!(payload.len(), 63);
        assert_eq!(source_descriptors(&path), 1);

        // Chunked reads over a fresh reader return the same bytes.
        let mut chunked = Vec::new();
        let mut reader = parsed.open_tensor("token_embd.weight").expect("reader");
        let mut chunk = [0_u8; 7];
        loop {
            let read = reader.read(&mut chunk).expect("chunked read");
            if read == 0 {
                break;
            }
            chunked.extend_from_slice(&chunk[..read]);
        }
        assert_eq!(&chunked[1..], payload);
        drop(parsed);
        assert_eq!(source_descriptors(&path), 1);
        drop(readers);
        drop(reader);
        assert_eq!(source_descriptors(&path), 0);
        std::fs::remove_file(path).expect("remove fixture");
    }

    #[test]
    fn streams_only_the_selected_tensor_payload() {
        let mut bytes = fixture();
        let data_start = (bytes.len() - 256).next_multiple_of(32);
        // Consecutive F16 significands give distinct values in stream order.
        let encoded: Vec<_> = (0x3c00_u16..0x3c20).flat_map(u16::to_le_bytes).collect();
        bytes[data_start..data_start + encoded.len()].copy_from_slice(&encoded);
        let parsed = parse_fixture(&bytes).expect("open fixture");
        let mut reader = parsed
            .open_tensor("token_embd.weight")
            .expect("tensor reader");
        let mut payload = Vec::new();
        reader.read_to_end(&mut payload).expect("tensor payload");
        assert_eq!(payload, encoded);
        assert_eq!(reader.remaining(), 0);
        assert_eq!(reader.read(&mut [0; 1]).expect("bounded read"), 0);

        let mut block_reader = parsed
            .open_tensor("token_embd.weight")
            .expect("tensor block reader");
        let spec = F32BlockStream::spec(&block_reader);
        assert_eq!(spec.dimensions(), [4, 8]);
        assert_eq!(spec.dtype(), &ScalarType::F32);
        assert_eq!(spec.byte_size(), Some(128));
        assert_eq!(block_reader.remaining(), 64);
        for i in 0..32_u16 {
            let block = block_reader
                .next_block()
                .expect("dequantized block")
                .expect("block present");
            assert_eq!(block.len(), 1);
            let expected = 1.0 + f32::from(i) / 1024.0;
            assert_eq!(block[0].to_bits(), expected.to_bits());
        }
        assert_eq!(block_reader.remaining(), 0);
        assert!(
            block_reader
                .next_block()
                .expect("exhausted stream")
                .is_none()
        );
    }

    // Distinct bytes expose wrong offsets that all-zero payloads would hide.
    fn nonuniform_fixture() -> (Vec<u8>, Vec<u8>) {
        let mut bytes = fixture();
        let data_start = (bytes.len() - 256).next_multiple_of(32);
        let payload = (0_u8..64).map(|value| value * 3 + 1).collect::<Vec<_>>();
        bytes[data_start..data_start + payload.len()].copy_from_slice(&payload);
        (bytes, payload)
    }

    #[test]
    fn readers_stay_on_selected_source_after_path_replacement() {
        let path =
            std::env::temp_dir().join(format!("engine-gguf-{}-replace.gguf", std::process::id()));
        let incoming = path.with_extension("incoming");
        let (original, expected) = nonuniform_fixture();
        std::fs::write(&path, &original).unwrap();
        let selected = GgufFile::open(&path).unwrap();
        let mut early = selected.open_tensor("token_embd.weight").unwrap();
        let mut prefix = [0; 13];
        early.read_exact(&mut prefix).unwrap();
        assert_eq!(prefix.as_slice(), &expected[..13]);

        let mut replacement = original;
        let offset = replacement
            .windows(5)
            .position(|value| value == b"qwen3")
            .unwrap();
        replacement[offset..offset + 5].copy_from_slice(b"llama");
        let range = selected.tensor_data_range("token_embd.weight").unwrap();
        replacement[usize::try_from(range.start).unwrap()..usize::try_from(range.end).unwrap()]
            .fill(0xDD);
        std::fs::write(&incoming, replacement).unwrap();
        std::fs::rename(incoming, &path).unwrap();
        assert_eq!(
            selected
                .metadata("general.architecture")
                .and_then(MetadataValue::as_str),
            Some("qwen3")
        );
        assert_eq!(
            GgufFile::open(&path)
                .unwrap()
                .metadata("general.architecture")
                .and_then(MetadataValue::as_str),
            Some("llama")
        );
        let mut late = selected.open_tensor("token_embd.weight").unwrap();
        let mut late_prefix = [0; 5];
        late.read_exact(&mut late_prefix).unwrap();
        assert_eq!(late_prefix.as_slice(), &expected[..5]);
        drop(selected);
        // Readers must retain the original source, even after neither the source
        // nor the replacement is reachable by the pathname.
        std::fs::remove_file(path).unwrap();
        let mut tail = Vec::new();
        early.read_to_end(&mut tail).unwrap();
        assert_eq!(tail, expected[13..]);
        let mut complete = Vec::new();
        late.read_to_end(&mut complete).unwrap();
        assert_eq!(complete, expected[5..]);
        assert_eq!(late.read(&mut [0; 1]).unwrap(), 0);
    }

    #[test]
    fn interleaved_and_threaded_readers_keep_independent_bounded_cursors() {
        let (bytes, payload) = nonuniform_fixture();
        let file = parse_fixture(&bytes).unwrap();
        let mut whole = file.reader();
        let mut a = file.open_tensor("token_embd.weight").unwrap();
        let mut b = file.open_tensor("token_embd.weight").unwrap();
        let mut header = [0; 17];
        let mut a_prefix = [0; 7];
        let mut b_prefix = [0; 23];
        whole.read_exact(&mut header).unwrap();
        a.read_exact(&mut a_prefix).unwrap();
        b.read_exact(&mut b_prefix).unwrap();
        let mut whole_tail = Vec::new();
        whole.read_to_end(&mut whole_tail).unwrap();
        let readers = [a, b, file.open_tensor("token_embd.weight").unwrap()];
        drop(file);
        assert_eq!(header.as_slice(), &bytes[..17]);
        assert_eq!(whole_tail, bytes[17..]);
        assert_eq!(a_prefix.as_slice(), &payload[..7]);
        assert_eq!(b_prefix.as_slice(), &payload[..23]);
        std::thread::scope(|scope| {
            let tasks = readers
                .into_iter()
                .zip([1, 3, 7])
                .map(|(mut reader, chunk_size)| {
                    scope.spawn(move || {
                        let mut result = Vec::new();
                        let mut chunk = [0; 7];
                        loop {
                            let count = reader.read(&mut chunk[..chunk_size]).unwrap();
                            if count == 0 {
                                break;
                            }
                            result.extend_from_slice(&chunk[..count]);
                        }
                        assert_eq!(reader.remaining(), 0);
                        result
                    })
                })
                .collect::<Vec<_>>();
            for (task, offset) in tasks.into_iter().zip([7, 23, 0]) {
                assert_eq!(task.join().unwrap(), payload[offset..]);
            }
        });
    }

    #[test]
    fn dequantizes_supported_scalar_and_quantized_blocks() {
        let mut f32_block = [0_u8; 4];
        f32_block.copy_from_slice(&1.5_f32.to_le_bytes());
        assert_eq!(
            dequantize_block(0, &f32_block).expect("F32")[0].to_bits(),
            1.5_f32.to_bits()
        );

        let f16_block = 0x3c00_u16.to_le_bytes();
        assert_eq!(
            dequantize_block(1, &f16_block).expect("F16")[0].to_bits(),
            1.0_f32.to_bits()
        );

        let mut q8 = [0_u8; 34];
        q8[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q8[2] = 0x80;
        q8[3] = 0x7f;
        let decoded = dequantize_block(8, &q8).expect("Q8_0");
        assert_eq!(decoded[0].to_bits(), (-128.0_f32).to_bits());
        assert_eq!(decoded[1].to_bits(), 127.0_f32.to_bits());
        assert_eq!(decoded.len(), 32);

        let mut q4 = [0_u8; 144];
        q4[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q4[4..8].fill(1);
        q4[16] = 0x10;
        let decoded = dequantize_block(12, &q4).expect("Q4_K");
        assert_eq!(decoded[0].to_bits(), 0.0_f32.to_bits());
        assert_eq!(decoded[32].to_bits(), 1.0_f32.to_bits());
        assert_eq!(decoded.len(), 256);

        let mut q5 = [0_u8; 176];
        q5[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        q5[4..8].fill(1);
        q5[16] = 1;
        q5[48] = 0x10;
        let decoded = dequantize_block(13, &q5).expect("Q5_K");
        assert_eq!(decoded[0].to_bits(), 16.0_f32.to_bits());
        assert_eq!(decoded[32].to_bits(), 1.0_f32.to_bits());
        assert_eq!(decoded.len(), 256);

        let mut q6 = [0_u8; 210];
        q6[192..208].fill(1);
        q6[208..210].copy_from_slice(&0x3c00_u16.to_le_bytes());
        let decoded = dequantize_block(14, &q6).expect("Q6_K");
        assert!(
            decoded
                .iter()
                .all(|value| value.to_bits() == (-32.0_f32).to_bits())
        );

        let mut q3 = [0_u8; 110];
        q3[108..110].copy_from_slice(&0x3c00_u16.to_le_bytes());
        let decoded = dequantize_block(11, &q3).expect("Q3_K");
        assert!(
            decoded
                .iter()
                .all(|value| value.to_bits() == 128.0_f32.to_bits())
        );

        let mut iq4_nl = [0_u8; 18];
        iq4_nl[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        iq4_nl[2] = 0x08;
        let decoded = dequantize_block(20, &iq4_nl).expect("IQ4_NL");
        assert_eq!(decoded[0].to_bits(), 1.0_f32.to_bits());
        assert_eq!(decoded[16].to_bits(), (-127.0_f32).to_bits());
        assert_eq!(decoded.len(), 32);

        let mut iq4_xs = [0_u8; 136];
        iq4_xs[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        iq4_xs[8] = 0x08;
        let decoded = dequantize_block(23, &iq4_xs).expect("IQ4_XS");
        assert_eq!(decoded[0].to_bits(), (-32.0_f32).to_bits());
        assert_eq!(decoded.len(), 256);

        let mut iq3_s = [0_u8; 110];
        iq3_s[..2].copy_from_slice(&0x3c00_u16.to_le_bytes());
        let decoded = dequantize_block(21, &iq3_s).expect("IQ3_S");
        assert!(
            decoded
                .iter()
                .all(|value| value.to_bits() == 1.0_f32.to_bits())
        );
        assert_eq!(decoded.len(), 256);
    }

    #[test]
    fn rejects_invalid_dequantization_blocks() {
        let error = dequantize_block(12, &[0; 143]).expect_err("short block");
        assert!(matches!(
            error,
            GgufError::InvalidTensorBlockLength {
                value_type: 12,
                expected: 144,
                actual: 143
            }
        ));
        assert!(matches!(
            dequantize_block(22, &[0; 82]),
            Err(GgufError::UnsupportedTensorType(22))
        ));
    }

    #[test]
    fn computes_quantized_tensor_block_sizes() {
        let tensor = TensorInfo {
            name: "q4".to_owned(),
            dimensions: vec![256],
            value_type: 12,
            offset: 0,
        };
        assert_eq!(tensor.element_count().expect("element count"), 256);
        assert_eq!(tensor.byte_len().expect("Q4_K byte length"), 144);
        let split_rows = TensorInfo {
            name: "q4-split-rows".to_owned(),
            dimensions: vec![128, 2],
            value_type: 12,
            offset: 0,
        };
        assert!(matches!(
            split_rows.byte_len(),
            Err(GgufError::QuantizationDimensionMismatch {
                dimension: 128,
                block_elements: 256,
                ..
            })
        ));

        let iq_tensor = TensorInfo {
            name: "iq4_xs".to_owned(),
            dimensions: vec![256],
            value_type: 23,
            offset: 0,
        };
        assert_eq!(iq_tensor.byte_len().expect("IQ4_XS byte length"), 136);

        let iq3_s_tensor = TensorInfo {
            name: "iq3_s".to_owned(),
            dimensions: vec![256],
            value_type: 21,
            offset: 0,
        };
        assert_eq!(iq3_s_tensor.byte_len().expect("IQ3_S byte length"), 110);
    }

    #[test]
    fn rejects_invalid_magic_and_duplicate_metadata() {
        let mut invalid = fixture();
        invalid[0] = 0;
        assert!(matches!(
            parse_fixture(&invalid),
            Err(GgufError::InvalidMagic(_))
        ));

        let mut duplicate = fixture();
        duplicate[16..24].copy_from_slice(&4u64.to_le_bytes());
        let mut duplicate_entry = Vec::new();
        push_string(&mut duplicate_entry, "general.architecture");
        push_u32(&mut duplicate_entry, 8);
        push_string(&mut duplicate_entry, "other");
        let marker = b"token_embd.weight";
        let position = duplicate
            .windows(marker.len())
            .position(|window| window == marker)
            .expect("tensor marker")
            .checked_sub(8)
            .expect("tensor name length");
        duplicate.splice(position..position, duplicate_entry);
        assert!(matches!(
            parse_fixture(&duplicate),
            Err(GgufError::DuplicateMetadata(key)) if key == "general.architecture"
        ));
    }
}
