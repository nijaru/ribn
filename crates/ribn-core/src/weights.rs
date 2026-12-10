//! SafeTensors-native weight provider, local Hugging Face snapshot confinement, and `WeightStore`.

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

/// Memory residency tier for model weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResidencyClass {
    /// Attention, norms, routers, shared experts (always in VRAM / Metal shared).
    PinnedDevice,
    /// Sparse per-token host tables (e.g., Qwen4 20B N-gram table, Gemma 4 PLE).
    HostLookup,
    /// Routed `MoE` experts (100% VRAM in datacenter; optional host-RAM spill in local mode).
    TieredExpert,
}

/// Metadata describing a single named tensor exposed by a [`TensorProvider`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorMeta {
    pub name: String,
    pub shape: Vec<usize>,
    pub format: WeightFormat,
    pub byte_len: usize,
}

/// Format-agnostic source of model weight tensors (`SafeTensors` today; future `.ribn`/S3/IPC).
pub trait TensorProvider: Send + Sync {
    fn list_tensors(&self) -> &[TensorMeta];
    fn read_tensor_into(&self, name: &str, dst: &mut [u8]) -> Result<()>;
    fn mmap_tensor(&self, name: &str) -> Result<Option<&[u8]>>;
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
        match &self.shards[entry.shard_index] {
            SafeTensorsBacking::Bytes(buf) => {
                dst.copy_from_slice(&buf[entry.data_range.clone()]);
                Ok(())
            }
            #[cfg(unix)]
            SafeTensorsBacking::File(file) => {
                use std::os::unix::fs::FileExt;
                let mut done = 0usize;
                while done < dst.len() {
                    match file.read_at(
                        &mut dst[done..],
                        entry.data_range.start as u64 + done as u64,
                    ) {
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
                file.seek(SeekFrom::Start(entry.data_range.start as u64))?;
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
    pub residency: ResidencyClass,
    pub data: Arc<[u8]>,
    pub scales: Option<Arc<[u8]>>,
}

/// In-memory / host-accessible weight store indexed by tensor name.
///
/// Backends may wrap or mirror `PinnedDevice` tensors on device while keeping `HostLookup` tables
/// resident in host RAM.
#[derive(Clone, Debug, Default)]
pub struct WeightStore {
    tensors: BTreeMap<String, StoredWeight>,
    total_bytes: usize,
}

impl WeightStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert a tensor into the store.
    pub fn insert(&mut self, weight: StoredWeight) -> Result<()> {
        let bytes = weight.data.len() + weight.scales.as_ref().map_or(0, |s| s.len());
        if self.tensors.contains_key(&weight.name) {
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

    /// Load all tensors from a [`TensorProvider`] using a caller-provided residency classifier.
    pub fn load_from_provider(
        provider: &dyn TensorProvider,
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
        provider: &dyn TensorProvider,
        classify: impl FnMut(&TensorMeta) -> ResidencyClass,
        keep: &std::collections::HashSet<String>,
    ) -> Result<Self> {
        Self::load_impl(provider, classify, Some(keep))
    }

    fn load_impl(
        provider: &dyn TensorProvider,
        mut classify: impl FnMut(&TensorMeta) -> ResidencyClass,
        keep: Option<&std::collections::HashSet<String>>,
    ) -> Result<Self> {
        let metas: Vec<&TensorMeta> = provider
            .list_tensors()
            .iter()
            .filter(|meta| keep.is_none_or(|keep| keep.contains(&meta.name)))
            .collect();
        let residencies: Vec<ResidencyClass> = metas.iter().map(|meta| classify(meta)).collect();
        let fetch = |meta: &TensorMeta, residency: ResidencyClass| -> Result<StoredWeight> {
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
                residency,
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
        let mut store = Self::new();
        if workers <= 1 {
            for (meta, residency) in metas.iter().zip(residencies) {
                store.insert(fetch(meta, residency)?)?;
            }
            return Ok(store);
        }
        let total_bytes: usize = metas.iter().map(|meta| meta.byte_len).sum();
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
                let part_res = &residencies[offset..end];
                let fetch_ref = &fetch;
                handles.push(scope.spawn(move || {
                    part.iter()
                        .zip(part_res)
                        .map(|(meta, residency)| fetch_ref(meta, *residency))
                        .collect::<Vec<_>>()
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
        self.total_bytes = self.total_bytes.saturating_sub(bytes);
        Some(weight)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        self.total_bytes
    }

    /// Total bytes matching a given [`ResidencyClass`].
    #[must_use]
    pub fn bytes_for_residency(&self, class: ResidencyClass) -> usize {
        self.tensors
            .values()
            .filter(|w| w.residency == class)
            .map(|w| w.data.len() + w.scales.as_ref().map_or(0, |s| s.len()))
            .sum()
    }
}
