//! SafeTensors-native weight provider, local Hugging Face snapshot confinement, and `WeightStore`.

mod iq4;
pub use iq4::IQ4_LEVELS;

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::Read;
#[cfg(not(unix))]
use std::io::{Seek, SeekFrom};
use std::ops::Range;
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;
#[cfg(not(unix))]
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::dtype::{DType, WeightFormat, checked_numel};
use crate::error::{Result, RibnError};

const MAX_SAFETENSORS_HEADER_BYTES: usize = 100_000_000;
const SNAPSHOTS_DIR: &str = "snapshots";
const BLOBS_DIR: &str = "blobs";
const REPOSITORY_PREFIX: &str = "models--";

/// Placement decision at load time, not a measurement of physical residency.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResidencyClass {
    /// Materialize the payload for backend binding (CUDA upload, Metal shared or CPU).
    PinnedDevice,
    /// Host row lookup, never staged for device upload.
    HostLookup,
}

/// Metadata describing a single named tensor exposed by a [`TensorProvider`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorMeta {
    pub name: String,
    pub shape: Vec<usize>,
    pub format: WeightFormat,
    pub byte_len: usize,
}

/// Source of named weight payloads and tensor-relative byte ranges.
pub trait TensorProvider: Send + Sync {
    fn list_tensors(&self) -> &[TensorMeta];
    fn read_tensor_into(&self, name: &str, dst: &mut [u8]) -> Result<()>;
    fn mmap_tensor(&self, name: &str) -> Result<Option<&[u8]>>;

    /// Read a bounded range relative to the tensor. Never fall back to a
    /// full tensor read for a lookup: the table may exceed working memory.
    fn read_range(&self, name: &str, offset: usize, dst: &mut [u8]) -> Result<()> {
        let source = self.mmap_tensor(name)?.ok_or_else(|| {
            RibnError::InvalidConfig(format!("provider has no range access for {name}"))
        })?;
        let end = offset
            .checked_add(dst.len())
            .ok_or_else(|| RibnError::InvalidArgument("tensor range overflow".into()))?;
        dst.copy_from_slice(
            source
                .get(offset..end)
                .ok_or_else(|| RibnError::InvalidArgument("tensor range out of bounds".into()))?,
        );
        Ok(())
    }
}

/// Confined local Hugging Face package resolver preventing path traversal outside a package
/// directory or its canonical Hugging Face cache `blobs/` store.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackageConfinement {
    root: PathBuf,
    allowed_blobs: Option<PathBuf>,
    allowed_shared_blobs: Option<PathBuf>,
}

impl PackageConfinement {
    /// Open and canonicalize a local model directory or HF cache snapshot directory.
    pub fn open(root: impl AsRef<Path>) -> Result<Self> {
        let canonical = fs::canonicalize(root.as_ref())?;
        if !canonical.is_dir() {
            return Err(RibnError::InvalidArgument(format!(
                "package root is not a directory: {}",
                canonical.display()
            )));
        }

        let allowed_blobs = canonical
            .parent()
            .filter(|p| p.file_name() == Some(OsStr::new(SNAPSHOTS_DIR)))
            .and_then(Path::parent)
            .filter(|repo| {
                repo.file_name()
                    .and_then(OsStr::to_str)
                    .is_some_and(|n| n.starts_with(REPOSITORY_PREFIX))
            })
            .map(|repo| repo.join(BLOBS_DIR))
            .filter(|b| fs::symlink_metadata(b).is_ok_and(|m| m.is_dir()))
            .and_then(|b| fs::canonicalize(b).ok());

        let allowed_shared_blobs = allowed_blobs
            .as_ref()
            .and_then(|b| b.parent())
            .and_then(Path::parent)
            .map(|hub| hub.join(BLOBS_DIR))
            .filter(|b| fs::symlink_metadata(b).is_ok_and(|m| m.is_dir()))
            .and_then(|b| fs::canonicalize(b).ok());

        Ok(Self {
            root: canonical,
            allowed_blobs,
            allowed_shared_blobs,
        })
    }

    /// Resolve a relative member path inside this package, rejecting traversal or outside symlinks.
    pub fn resolve_member(&self, relative: impl AsRef<Path>) -> Result<PathBuf> {
        let rel = relative.as_ref();
        if rel.is_absolute()
            || rel.components().any(|c| {
                matches!(
                    c,
                    Component::ParentDir | Component::RootDir | Component::Prefix(_)
                )
            })
        {
            return Err(RibnError::InvalidArgument(format!(
                "invalid relative package member path: {}",
                rel.display()
            )));
        }
        let joined = self.root.join(rel);
        let canonical = fs::canonicalize(&joined)?;
        if !canonical.is_file() {
            return Err(RibnError::InvalidArgument(format!(
                "package member is not a regular file: {}",
                canonical.display()
            )));
        }
        let allowed = canonical.starts_with(&self.root)
            || self
                .allowed_blobs
                .as_ref()
                .is_some_and(|b| canonical.starts_with(b))
            || self
                .allowed_shared_blobs
                .as_ref()
                .is_some_and(|b| canonical.starts_with(b));
        if !allowed {
            return Err(RibnError::InvalidArgument(format!(
                "package member escapes confinement: {}",
                rel.display()
            )));
        }
        Ok(canonical)
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }
}

enum SafeTensorsBacking {
    Bytes(Arc<[u8]>),
    /// Shard file. Unix reads go through `read_at` (offset-independent, so the
    /// parallel loader needs no lock); other platforms serialize on the mutex.
    #[cfg(unix)]
    File(File),
    #[cfg(not(unix))]
    File(Mutex<File>),
}

struct SafeTensorEntry {
    shard_index: usize,
    data_range: Range<usize>,
}

/// Validated `SafeTensors` [`TensorProvider`] supporting single-file, sharded, and in-memory
/// archives with bounded header parsing (`<= 100 MB`) and descriptor-backed reads.
pub struct SafeTensorsProvider {
    shards: Vec<SafeTensorsBacking>,
    metas: Vec<TensorMeta>,
    entries: BTreeMap<String, SafeTensorEntry>,
}

impl SafeTensorsProvider {
    /// Open and validate one or more `SafeTensors` shard files.
    pub fn open_files(paths: &[PathBuf]) -> Result<Self> {
        if paths.is_empty() {
            return Err(RibnError::InvalidArgument(
                "SafeTensorsProvider requires at least one file".into(),
            ));
        }
        let mut shards = Vec::with_capacity(paths.len());
        let mut metas = Vec::new();
        let mut entries = BTreeMap::new();

        for (shard_index, path) in paths.iter().enumerate() {
            let mut file = File::open(path)?;
            let file_len = usize::try_from(file.metadata()?.len())
                .map_err(|_| RibnError::TensorFormat("file exceeds host usize".into()))?;
            let (header_len, header_bytes) = read_validated_header_from_file(&mut file, file_len)?;
            let data_offset = 8 + header_len;
            parse_header_entries(
                &header_bytes,
                data_offset,
                file_len,
                shard_index,
                &mut metas,
                &mut entries,
            )?;
            #[cfg(unix)]
            shards.push(SafeTensorsBacking::File(file));
            #[cfg(not(unix))]
            shards.push(SafeTensorsBacking::File(Mutex::new(file)));
        }

        Ok(Self {
            shards,
            metas,
            entries,
        })
    }

    /// Construct a validated [`SafeTensorsProvider`] from in-memory bytes (enables zero-copy
    /// `mmap_tensor`).
    pub fn from_bytes(bytes: impl Into<Arc<[u8]>>) -> Result<Self> {
        let bytes = bytes.into();
        if bytes.len() < 8 {
            return Err(RibnError::TensorFormat(
                "safetensors header too short".into(),
            ));
        }
        let header_len = parse_header_len(&bytes[..8], bytes.len())?;
        let data_offset = 8 + header_len;
        let mut metas = Vec::new();
        let mut entries = BTreeMap::new();
        parse_header_entries(
            &bytes[8..data_offset],
            data_offset,
            bytes.len(),
            0,
            &mut metas,
            &mut entries,
        )?;
        Ok(Self {
            shards: vec![SafeTensorsBacking::Bytes(bytes)],
            metas,
            entries,
        })
    }
}

impl TensorProvider for SafeTensorsProvider {
    fn list_tensors(&self) -> &[TensorMeta] {
        &self.metas
    }

    fn read_tensor_into(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| RibnError::NotFound(format!("tensor not found: {name}")))?;
        let expected = entry.data_range.len();
        if dst.len() != expected {
            return Err(RibnError::InvalidArgument(format!(
                "tensor {name} byte length mismatch: dst={}, expected={expected}",
                dst.len()
            )));
        }
        self.read_range(name, 0, dst)
    }

    fn read_range(&self, name: &str, offset: usize, dst: &mut [u8]) -> Result<()> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| RibnError::NotFound(format!("tensor not found: {name}")))?;
        if offset > entry.data_range.len() || dst.len() > entry.data_range.len() - offset {
            return Err(RibnError::InvalidArgument(format!(
                "tensor range out of bounds: {name}"
            )));
        }
        let start = entry.data_range.start + offset;
        match &self.shards[entry.shard_index] {
            SafeTensorsBacking::Bytes(buf) => {
                dst.copy_from_slice(&buf[start..start + dst.len()]);
                Ok(())
            }
            #[cfg(unix)]
            SafeTensorsBacking::File(file) => {
                use std::os::unix::fs::FileExt;
                let mut done = 0usize;
                while done < dst.len() {
                    match file.read_at(&mut dst[done..], start as u64 + done as u64) {
                        Ok(0) => {
                            return Err(RibnError::Execution(
                                "unexpected EOF reading safetensors shard".into(),
                            ));
                        }
                        Ok(n) => done += n,
                        Err(err) if err.kind() == std::io::ErrorKind::Interrupted => {}
                        Err(err) => return Err(err.into()),
                    }
                }
                Ok(())
            }
            #[cfg(not(unix))]
            SafeTensorsBacking::File(file_mutex) => {
                let mut file = file_mutex
                    .lock()
                    .map_err(|_| RibnError::Execution("safetensors file lock poisoned".into()))?;
                file.seek(SeekFrom::Start(start as u64))?;
                file.read_exact(dst)?;
                Ok(())
            }
        }
    }

    fn mmap_tensor(&self, name: &str) -> Result<Option<&[u8]>> {
        let entry = self
            .entries
            .get(name)
            .ok_or_else(|| RibnError::NotFound(format!("tensor not found: {name}")))?;
        match &self.shards[entry.shard_index] {
            SafeTensorsBacking::Bytes(buf) => Ok(Some(&buf[entry.data_range.clone()])),
            SafeTensorsBacking::File(_) => Ok(None),
        }
    }
}

fn parse_header_len(prefix: &[u8], total_len: usize) -> Result<usize> {
    let raw = u64::from_le_bytes(
        prefix
            .try_into()
            .map_err(|_| RibnError::TensorFormat("invalid header length prefix".into()))?,
    );
    let header_len = usize::try_from(raw)
        .map_err(|_| RibnError::TensorFormat("header length exceeds usize".into()))?;
    if header_len == 0 || header_len > MAX_SAFETENSORS_HEADER_BYTES {
        return Err(RibnError::TensorFormat(format!(
            "safetensors header length {header_len} out of bounds (1..={MAX_SAFETENSORS_HEADER_BYTES})"
        )));
    }
    if 8usize
        .checked_add(header_len)
        .is_none_or(|end| end > total_len)
    {
        return Err(RibnError::TensorFormat(
            "safetensors header extends past end of file".into(),
        ));
    }
    Ok(header_len)
}

fn read_validated_header_from_file(file: &mut File, file_len: usize) -> Result<(usize, Vec<u8>)> {
    if file_len < 8 {
        return Err(RibnError::TensorFormat(
            "safetensors header too short".into(),
        ));
    }
    let mut prefix = [0u8; 8];
    file.read_exact(&mut prefix)?;
    let header_len = parse_header_len(&prefix, file_len)?;
    let mut header = vec![0u8; header_len];
    file.read_exact(&mut header)?;
    Ok((header_len, header))
}

#[derive(Deserialize)]
struct RawTensorHeader {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

fn parse_dtype_str(s: &str) -> Result<DType> {
    match s {
        "BF16" => Ok(DType::Bf16),
        "F16" => Ok(DType::Fp16),
        "F32" => Ok(DType::Fp32),
        "F8_E4M3" => Ok(DType::Fp8E4M3),
        "F8_E5M2" => Ok(DType::Fp8E5M2),
        other => Err(RibnError::TensorFormat(format!(
            "unsupported safetensors dtype string: {other}"
        ))),
    }
}

fn parse_header_entries(
    header_bytes: &[u8],
    data_offset: usize,
    total_len: usize,
    shard_index: usize,
    metas: &mut Vec<TensorMeta>,
    entries: &mut BTreeMap<String, SafeTensorEntry>,
) -> Result<()> {
    let raw_map: BTreeMap<String, serde_json::Value> = serde_json::from_slice(header_bytes)
        .map_err(|e| RibnError::TensorFormat(format!("invalid safetensors JSON header: {e}")))?;
    let payload_len = total_len - data_offset;

    for (name, value) in raw_map {
        if name == "__metadata__" {
            continue;
        }
        if entries.contains_key(&name) {
            return Err(RibnError::TensorFormat(format!(
                "duplicate tensor name across shards: {name}"
            )));
        }
        let info: RawTensorHeader = serde_json::from_value(value)
            .map_err(|e| RibnError::TensorFormat(format!("malformed tensor entry {name}: {e}")))?;
        let [start, end] = info.data_offsets;
        if start > end || end > payload_len {
            return Err(RibnError::TensorFormat(format!(
                "tensor {name} data_offsets [{start}, {end}] out of payload bounds {payload_len}"
            )));
        }
        let dtype = parse_dtype_str(&info.dtype)?;
        let numel = checked_numel(&info.shape)?;
        let format = WeightFormat::Dense(dtype);
        let expected_bytes = format.payload_bytes(numel)?;
        if end - start != expected_bytes {
            return Err(RibnError::TensorFormat(format!(
                "tensor {name} byte span {} != expected {expected_bytes}",
                end - start
            )));
        }
        metas.push(TensorMeta {
            name: name.clone(),
            shape: info.shape,
            format,
            byte_len: expected_bytes,
        });
        entries.insert(
            name,
            SafeTensorEntry {
                shard_index,
                data_range: (data_offset + start)..(data_offset + end),
            },
        );
    }
    Ok(())
}

/// Materialized weight entry stored inside a [`WeightStore`].
#[derive(Clone, Debug)]
pub struct StoredWeight {
    pub name: String,
    pub shape: Vec<usize>,
    pub format: WeightFormat,
    pub data: Arc<[u8]>,
    pub scales: Option<Arc<[u8]>>,
}

/// An immutable row source. Clones retain the opened provider, not a copy of its payload.
#[derive(Clone)]
pub struct HostTable {
    source: RowSource,
    name: String,
    rows: usize,
    row_bytes: usize,
}

#[derive(Clone)]
enum RowSource {
    Dense(Arc<dyn TensorProvider>, DType),
    Iq4Nl(Arc<iq4::Shard>),
}

impl HostTable {
    fn new(provider: Arc<dyn TensorProvider>, meta: &TensorMeta) -> Result<Self> {
        let ([rows, cols], WeightFormat::Dense(dtype)) = (meta.shape.as_slice(), meta.format)
        else {
            return Err(RibnError::TensorFormat(format!(
                "host lookup {} requires a dense matrix",
                meta.name
            )));
        };
        let row_bytes = cols
            .checked_mul(dtype.byte_size())
            .ok_or_else(|| RibnError::TensorFormat("row width overflow".into()))?;
        if *rows == 0 || row_bytes == 0 || rows.checked_mul(row_bytes) != Some(meta.byte_len) {
            return Err(RibnError::TensorFormat(format!(
                "invalid host lookup dimensions for {}",
                meta.name
            )));
        }
        Ok(Self {
            source: RowSource::Dense(provider, dtype),
            name: meta.name.clone(),
            rows: *rows,
            row_bytes,
        })
    }

    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    /// None for block-quantized rows.
    #[must_use]
    pub const fn dense_dtype(&self) -> Option<DType> {
        match &self.source {
            RowSource::Dense(_, dtype) => Some(*dtype),
            RowSource::Iq4Nl(_) => None,
        }
    }

    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Read exactly one encoded row; no implicit conversion or staging.
    pub fn read_row(&self, row: usize, dst: &mut [u8]) -> Result<()> {
        if row >= self.rows || dst.len() != self.row_bytes {
            return Err(RibnError::InvalidArgument(format!(
                "invalid row or destination for {}",
                self.name
            )));
        }
        let offset = row * self.row_bytes;
        match &self.source {
            RowSource::Dense(provider, _) => provider.read_range(&self.name, offset, dst),
            RowSource::Iq4Nl(shard) => shard.read(offset, dst),
        }
    }
}

/// Disjoint device staging and provider-backed host tables. Only staged
/// weights can be taken by a device resolver.
#[derive(Clone, Default)]
pub struct WeightStore {
    tensors: BTreeMap<String, StoredWeight>,
    tables: BTreeMap<String, HostTable>,
    total_bytes: usize,
    lookup_bytes: usize,
}

impl WeightStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a tensor into the store.
    pub fn insert(&mut self, weight: StoredWeight) -> Result<()> {
        let bytes = weight.data.len() + weight.scales.as_ref().map_or(0, |s| s.len());
        if self.tensors.contains_key(&weight.name) || self.tables.contains_key(&weight.name) {
            return Err(RibnError::InvalidArgument(format!(
                "weight already present in WeightStore: {}",
                weight.name
            )));
        }
        self.total_bytes = self
            .total_bytes
            .checked_add(bytes)
            .ok_or_else(|| RibnError::OutOfMemory("WeightStore byte total overflow".into()))?;
        self.tensors.insert(weight.name.clone(), weight);
        Ok(())
    }

    /// Attach a row source without making it available for device binding.
    pub fn insert_host_table(&mut self, table: HostTable) -> Result<()> {
        if self.tables.contains_key(&table.name) || self.tensors.contains_key(&table.name) {
            return Err(RibnError::InvalidArgument(format!(
                "duplicate weight: {}",
                table.name
            )));
        }
        let bytes = table.rows * table.row_bytes;
        self.total_bytes = self
            .total_bytes
            .checked_add(bytes)
            .ok_or_else(|| RibnError::OutOfMemory("weight total overflow".into()))?;
        self.lookup_bytes += bytes;
        self.tables.insert(table.name.clone(), table);
        Ok(())
    }

    /// Load all tensors from a [`TensorProvider`] using a caller-provided residency classifier.
    pub fn load_from_provider(
        provider: impl TensorProvider + 'static,
        classify: impl FnMut(&TensorMeta) -> ResidencyClass,
    ) -> Result<Self> {
        Self::load_impl(provider, classify, None)
    }

    /// Load only the named tensors. Checkpoint files routinely carry towers the
    /// serving arch never binds (e.g. Gemma 4 vision/audio); skipping them at
    /// load time avoids reading gigabytes that would only be dropped.
    ///
    /// # Errors
    /// Propagates provider read failures and duplicate/invalid tensor entries.
    pub fn load_from_provider_filtered(
        provider: impl TensorProvider + 'static,
        classify: impl FnMut(&TensorMeta) -> ResidencyClass,
        keep: &std::collections::HashSet<String>,
    ) -> Result<Self> {
        Self::load_impl(provider, classify, Some(keep))
    }

    fn load_impl(
        provider: impl TensorProvider + 'static,
        mut classify: impl FnMut(&TensorMeta) -> ResidencyClass,
        keep: Option<&std::collections::HashSet<String>>,
    ) -> Result<Self> {
        let provider: Arc<dyn TensorProvider> = Arc::new(provider);
        let mut store = Self::new();
        let mut metas = Vec::new();
        for meta in provider
            .list_tensors()
            .iter()
            .filter(|meta| keep.is_none_or(|k| k.contains(&meta.name)))
        {
            match classify(meta) {
                ResidencyClass::PinnedDevice => metas.push(meta),
                ResidencyClass::HostLookup => {
                    let table = HostTable::new(Arc::clone(&provider), meta)?;
                    store.insert_host_table(table)?;
                }
            }
        }
        let fetch = |meta: &TensorMeta| -> Result<StoredWeight> {
            let data: Arc<[u8]> = if let Some(slice) = provider.mmap_tensor(&meta.name)? {
                Arc::from(slice)
            } else {
                let mut buf = vec![0u8; meta.byte_len];
                provider.read_tensor_into(&meta.name, &mut buf)?;
                Arc::from(buf)
            };
            Ok(StoredWeight {
                name: meta.name.clone(),
                shape: meta.shape.clone(),
                format: meta.format,
                data,
                scales: None,
            })
        };
        // Shard reads dominate cold start; fan them out across cores. The Unix
        // `read_at` path is offset-independent, so chunks proceed in parallel.
        // Chunks are byte-balanced, not count-balanced: tensor sizes vary by
        // orders of magnitude (embeddings vs norms), so count chunks leave
        // one worker reading the largest tensors while the others idle.
        let workers = std::thread::available_parallelism()
            .map_or(1, std::num::NonZero::get)
            .min(16)
            .min(metas.len());
        if workers <= 1 {
            for meta in metas {
                store.insert(fetch(meta)?)?;
            }
            return Ok(store);
        }
        let total_bytes = metas
            .iter()
            .try_fold(0usize, |n, m| n.checked_add(m.byte_len))
            .ok_or_else(|| RibnError::OutOfMemory("staging size overflow".into()))?;
        let target = total_bytes.div_ceil(workers);
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        let mut start = 0usize;
        let mut acc = 0usize;
        for (idx, meta) in metas.iter().enumerate() {
            acc += meta.byte_len;
            if acc >= target && idx + 1 < metas.len() && ranges.len() + 1 < workers {
                ranges.push((start, idx + 1));
                start = idx + 1;
                acc = 0;
            }
        }
        ranges.push((start, metas.len()));
        let mut loaded: Vec<Result<StoredWeight>> = Vec::with_capacity(metas.len());
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for &(offset, end) in &ranges {
                let part = &metas[offset..end];
                let fetch_ref = &fetch;
                handles
                    .push(scope.spawn(move || {
                        part.iter().map(|meta| fetch_ref(meta)).collect::<Vec<_>>()
                    }));
            }
            for handle in handles {
                match handle.join() {
                    Ok(part) => loaded.extend(part),
                    Err(panic) => std::panic::resume_unwind(panic),
                }
            }
        });
        for weight in loaded {
            store.insert(weight?)?;
        }
        Ok(store)
    }

    #[must_use]
    pub fn host_table(&self, name: &str) -> Option<&HostTable> {
        self.tables.get(name)
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&StoredWeight> {
        self.tensors.get(name)
    }

    /// Remove and return the named tensor, decrementing `total_bytes`.
    ///
    /// Returns `None` if no tensor with `name` is present. Callers that have
    /// copied a tensor to device storage can use this to free the host copy
    /// without retaining the whole store.
    pub fn take(&mut self, name: &str) -> Option<StoredWeight> {
        let weight = self.tensors.remove(name)?;
        let bytes = weight.data.len() + weight.scales.as_ref().map_or(0, |s| s.len());
        self.total_bytes -= bytes;
        Some(weight)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len() + self.tables.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty() && self.tables.is_empty()
    }

    #[must_use]
    /// Logical payload including host tables; not a measurement of resident memory.
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Total bytes matching a given [`ResidencyClass`].
    #[must_use]
    pub fn bytes_for_residency(&self, class: ResidencyClass) -> usize {
        match class {
            ResidencyClass::PinnedDevice => self.total_bytes - self.lookup_bytes,
            ResidencyClass::HostLookup => self.lookup_bytes,
        }
    }
}
