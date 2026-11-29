//! Local Hugging Face-style model-package resolver used for architecture pressure tests.
//!
//! A package owns model/package metadata and resolves weight files. It does not
//! decide model semantics, execution backend, placement, scheduling, tokenizer
//! implementation, or processor behavior. Network download/cache/auth are also
//! intentionally outside this first local-directory pressure test.

mod shared_blobs;

use shared_blobs::SharedBlobs;

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::ffi::OsStr;
use std::fmt;
use std::fs;
use std::io::{self, Read};
use std::path::{Component, Path, PathBuf};

use ribn_safetensors::{ArtifactTensor, SafeTensorArtifact};
use serde_json::Value;

const MAX_CONFIG_BYTES: u64 = 4 * 1024 * 1024;
const MAX_INDEX_BYTES: u64 = 32 * 1024 * 1024;
const CONFIG_FILE: &str = "config.json";
const SINGLE_WEIGHTS: &str = "model.safetensors";
const WEIGHT_INDEX: &str = "model.safetensors.index.json";
const SNAPSHOTS_DIR: &str = "snapshots";
const BLOBS_DIR: &str = "blobs";
const REPOSITORY_PREFIX: &str = "models--";

/// Where a local package's members may be resolved from.
///
/// A plain package directory confines every member to that directory. A Hugging
/// Face cache snapshot directory additionally authorizes that repository's
/// immutable `blobs` directory, because a cache snapshot is a symlink farm whose
/// entries point at content-addressed blobs beside the `snapshots` directory.
/// The v1 cache-wide shared store is also recognized at `<repository-parent>/blobs`,
/// but only with its exact layout marker and canonical `<hh>/<64-hex-Xet-ID>`
/// regular files. No other hub paths are authorized. This permits cache-wide blob
/// data, not arbitrary host files; it does not establish repository membership,
/// content authenticity or tenant isolation. The root must still be
/// `<repository>/snapshots/<revision>` under a `models--` repository with `blobs`.
///
/// Only the directories are trusted here, not the file names. A member still has
/// to be reached through a relative path inside the package root and to name an
/// existing regular file, so a snapshot cannot redirect the loader at arbitrary
/// host files.
#[derive(Clone, Debug, Eq, PartialEq)]
enum MemberPolicy {
    Directory(PathBuf),
    Snapshot {
        snapshot: PathBuf,
        blobs: PathBuf,
        shared: Option<SharedBlobs>,
    },
}

impl MemberPolicy {
    fn classify(root: PathBuf) -> Self {
        let trusted_blobs = root
            .parent()
            .filter(|snapshots| snapshots.file_name() == Some(OsStr::new(SNAPSHOTS_DIR)))
            .and_then(Path::parent)
            .filter(|repository| {
                repository
                    .file_name()
                    .and_then(OsStr::to_str)
                    .is_some_and(|name| name.starts_with(REPOSITORY_PREFIX))
            })
            .map(|repository| repository.join(BLOBS_DIR))
            .filter(|blobs| fs::symlink_metadata(blobs).is_ok_and(|metadata| metadata.is_dir()));
        match trusted_blobs {
            Some(blobs) => {
                // Only the sibling store at the canonical repository ancestry.
                // Never search ancestors or canonicalize an external symlink root.
                let shared = blobs
                    .parent()
                    .and_then(Path::parent)
                    .and_then(|hub| SharedBlobs::discover(hub.join(BLOBS_DIR)));
                Self::Snapshot {
                    snapshot: root,
                    blobs,
                    shared,
                }
            }
            None => Self::Directory(root),
        }
    }

    fn root(&self) -> &Path {
        match self {
            Self::Directory(root) => root,
            Self::Snapshot { snapshot, .. } => snapshot,
        }
    }

    fn allows(&self, canonical: &Path) -> bool {
        match self {
            Self::Directory(root) => canonical.starts_with(root),
            Self::Snapshot {
                snapshot,
                blobs,
                shared,
            } => {
                canonical.starts_with(snapshot)
                    || canonical.starts_with(blobs)
                    || shared
                        .as_ref()
                        .is_some_and(|store| store.contains(canonical))
            }
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WeightLayout {
    Single {
        path: PathBuf,
    },
    Sharded {
        index_path: PathBuf,
        shards: Vec<PathBuf>,
        parameter_count: usize,
    },
}

/// Resolved local package. The JSON config is preserved for a model integration
/// to interpret; this layer does not turn architecture names into runtime types.
pub struct LocalModelPackage {
    root: PathBuf,
    members: MemberPolicy,
    config_path: PathBuf,
    config: Value,
    weights: Weights,
}

enum Weights {
    Single(PathBuf),
    Sharded {
        index_path: PathBuf,
        weight_map: BTreeMap<String, PathBuf>,
        shards: Vec<PathBuf>,
    },
}

/// Lazy reusable view over the `SafeTensors` files resolved by one local package.
///
/// The first tensor requested from a shard opens and validates that artifact; later
/// tensors from the same shard reuse the retained file and metadata without
/// retaining encoded payloads in heap. Models choose their read buffers and own
/// decoding/materialization. Package config/index and unopened shards must remain
/// unchanged throughout loading; this is not an atomic package snapshot.
pub struct LocalWeightSet<'a> {
    weights: &'a Weights,
    artifacts: BTreeMap<PathBuf, SafeTensorArtifact>,
    recent: VecDeque<PathBuf>,
    residency: ResidencyPolicy,
}

/// How many opened `SafeTensors` shards a [`LocalWeightSet`] keeps resident.
///
/// Artifacts retain metadata and one descriptor, not the payload. Eviction precedes
/// opening an incoming shard, even when that open fails. Owning readers/clones keep
/// their selected sources alive independently of eviction. Counts cover cache
/// entries, not caller-retained descriptors, metadata bytes, decoded weights or read
/// and upload buffers. They are not a whole-loader byte bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ResidencyPolicy {
    /// Keep every shard opened so far for the set's lifetime.
    Retain,
    /// Keep at most `max_open_shards` artifacts, evicting the least recently used.
    Resident { max_open_shards: usize },
}

impl LocalModelPackage {
    /// Resolve a local Hugging Face-style model directory.
    ///
    /// `config.json` is required. Weights may be one `model.safetensors` file or
    /// a `model.safetensors.index.json` whose `weight_map` names local shards.
    /// When both weight forms exist, the explicit shard index wins.
    ///
    /// # Errors
    /// Returns a structured package error for missing/invalid config, unsupported
    /// weight layout, malformed shard index, missing shards, or shard paths that
    /// escape the package root.
    pub fn open(root: impl Into<PathBuf>) -> Result<Self, PackageError> {
        let root = root.into();
        let canonical_root = fs::canonicalize(&root).map_err(|error| PackageError::Io {
            path: root.clone(),
            message: error.to_string(),
        })?;
        if !canonical_root.is_dir() {
            return Err(PackageError::NotDirectory(canonical_root));
        }
        let members = MemberPolicy::classify(canonical_root.clone());

        let config_path = resolve_member(&members, Path::new(CONFIG_FILE), false)?;
        let config_bytes = read_bounded(&config_path, MAX_CONFIG_BYTES)?;
        let config: Value =
            serde_json::from_slice(&config_bytes).map_err(|error| PackageError::InvalidJson {
                path: config_path.clone(),
                message: error.to_string(),
            })?;
        if !config.is_object() {
            return Err(PackageError::InvalidConfig(
                "config.json must contain a JSON object",
            ));
        }

        let weights = match optional_member(&members, Path::new(WEIGHT_INDEX), true)? {
            Some(index_path) => Weights::from_index(&members, index_path)?,
            None => match optional_member(&members, Path::new(SINGLE_WEIGHTS), true)? {
                Some(path) => Weights::Single(path),
                None => return Err(PackageError::MissingWeights(canonical_root)),
            },
        };

        Ok(Self {
            root: canonical_root,
            members,
            config_path,
            config,
            weights,
        })
    }

    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    #[must_use]
    pub fn config_path(&self) -> &Path {
        &self.config_path
    }

    #[must_use]
    pub const fn config(&self) -> &Value {
        &self.config
    }

    #[must_use]
    pub fn weight_layout(&self) -> WeightLayout {
        match &self.weights {
            Weights::Single(path) => WeightLayout::Single { path: path.clone() },
            Weights::Sharded {
                index_path,
                weight_map,
                shards,
            } => WeightLayout::Sharded {
                index_path: index_path.clone(),
                shards: shards.clone(),
                parameter_count: weight_map.len(),
            },
        }
    }

    /// Resolve the shard that may contain one logical checkpoint parameter.
    /// For an unsharded package every name maps to the single weight artifact;
    /// actual tensor-name validation remains a SafeTensors/model concern.
    #[must_use]
    pub fn weight_file(&self, parameter: &str) -> Option<&Path> {
        match &self.weights {
            Weights::Single(path) => Some(path),
            Weights::Sharded { weight_map, .. } => weight_map.get(parameter).map(PathBuf::as_path),
        }
    }

    /// Create a lazy reusable weight-set view that retains every opened shard.
    ///
    /// Prefer this for loading multiple parameters. Each unique shard is opened at
    /// most once for the lifetime of the returned set, while unused shards stay
    /// unopened.
    #[must_use]
    pub fn weight_set(&self) -> LocalWeightSet<'_> {
        LocalWeightSet {
            weights: &self.weights,
            artifacts: BTreeMap::new(),
            recent: VecDeque::new(),
            residency: ResidencyPolicy::Retain,
        }
    }

    /// Create a lazy reusable weight-set view that keeps at most
    /// `max_open_shards` shard files resident.
    ///
    /// Limits cached metadata/open descriptors, not payload bytes. Revisiting an
    /// evicted shard reopens its pathname and revalidates its header. Owning
    /// readers/clones may outlive cache eviction.
    ///
    /// # Errors
    /// Returns [`PackageError::InvalidConfig`] when `max_open_shards` is zero.
    pub fn weight_set_resident(
        &self,
        max_open_shards: usize,
    ) -> Result<LocalWeightSet<'_>, PackageError> {
        if max_open_shards == 0 {
            return Err(PackageError::InvalidConfig(
                "a resident weight set must keep at least one shard open",
            ));
        }
        Ok(LocalWeightSet {
            weights: &self.weights,
            artifacts: BTreeMap::new(),
            recent: VecDeque::new(),
            residency: ResidencyPolicy::Resident { max_open_shards },
        })
    }

    /// Open the `SafeTensors` shard associated with one `parameter`.
    ///
    /// This one-shot helper is useful for inspection. Model loaders reading many
    /// tensors should use [`Self::weight_set`] so repeated parameters in one shard
    /// reuse the selected source and metadata.
    ///
    /// # Errors
    /// Returns [`PackageError::UnknownParameter`] for a name absent from a
    /// sharded index, or an artifact error when the resolved shard is invalid.
    pub fn open_weights_for(&self, parameter: &str) -> Result<SafeTensorArtifact, PackageError> {
        let path = self
            .weight_file(parameter)
            .ok_or_else(|| PackageError::UnknownParameter(parameter.to_owned()))?;
        open_artifact(path)
    }

    /// Resolve another file within the package without assigning semantics
    /// to tokenizer, processor, generation, chat-template, or modality metadata.
    ///
    /// # Errors
    /// Rejects absolute/parent paths and symlink escapes. A missing file returns
    /// [`PackageError::MissingPackageFile`].
    pub fn package_file(&self, relative: impl AsRef<Path>) -> Result<PathBuf, PackageError> {
        resolve_member(&self.members, relative.as_ref(), false)
    }
}

impl LocalWeightSet<'_> {
    /// Number of `SafeTensors` shards currently resident.
    #[must_use]
    pub fn opened_shard_count(&self) -> usize {
        self.artifacts.len()
    }

    /// Encoded bytes held in application heap by cached artifacts, excluding
    /// metadata, caller buffers and OS page cache. File-backed artifacts return zero.
    #[must_use]
    pub fn resident_payload_bytes(&self) -> usize {
        self.artifacts
            .values()
            .map(SafeTensorArtifact::resident_payload_bytes)
            .sum()
    }

    #[must_use]
    pub const fn residency(&self) -> ResidencyPolicy {
        self.residency
    }

    /// Resolve and borrow the `SafeTensors` artifact containing one parameter.
    ///
    /// This exposes format-level access for model integrations that need to try
    /// architecture-specific parameter aliases while keeping shard ownership and
    /// reuse in the package layer.
    ///
    /// # Errors
    /// Returns [`PackageError::UnknownParameter`] for a name absent from a sharded
    /// index, or an artifact error when the resolved shard is invalid.
    pub fn artifact(&mut self, parameter: &str) -> Result<&SafeTensorArtifact, PackageError> {
        let path = self
            .weight_path(parameter)
            .ok_or_else(|| PackageError::UnknownParameter(parameter.to_owned()))?
            .to_owned();
        if !self.artifacts.contains_key(&path) {
            self.make_room_for_shard();
            let artifact = open_artifact(&path)?;
            self.artifacts.insert(path.clone(), artifact);
        }
        self.touch(&path);
        self.artifacts
            .get(&path)
            .ok_or(PackageError::UnknownParameter(parameter.to_owned()))
    }

    /// Resolve and borrow one parameter tensor, lazily opening its shard once.
    ///
    /// Model integrations remain responsible for interpreting the parameter name,
    /// validating model-specific shape requirements, and preparing backend storage.
    ///
    /// # Errors
    /// Returns [`PackageError::UnknownParameter`] for a name absent from a sharded
    /// index, or an artifact error when the shard/tensor is invalid.
    pub fn tensor(&mut self, parameter: &str) -> Result<ArtifactTensor<'_>, PackageError> {
        let path = self
            .weight_path(parameter)
            .ok_or_else(|| PackageError::UnknownParameter(parameter.to_owned()))?
            .to_owned();
        self.artifact(parameter)?
            .tensor(parameter)
            .map_err(|error| PackageError::Artifact {
                path,
                message: error.to_string(),
            })
    }

    fn weight_path(&self, parameter: &str) -> Option<&Path> {
        match self.weights {
            Weights::Single(path) => Some(path),
            Weights::Sharded { weight_map, .. } => weight_map.get(parameter).map(PathBuf::as_path),
        }
    }

    /// Mark one shard as most recently used.
    fn touch(&mut self, path: &Path) {
        if let Some(position) = self.recent.iter().position(|recent| recent == path) {
            self.recent.remove(position);
        }
        self.recent.push_back(path.to_owned());
    }

    /// Free residency for one incoming shard under the configured policy.
    fn make_room_for_shard(&mut self) {
        let ResidencyPolicy::Resident { max_open_shards } = self.residency else {
            return;
        };
        while self.artifacts.len() >= max_open_shards {
            let Some(oldest) = self.recent.pop_front() else {
                return;
            };
            self.artifacts.remove(&oldest);
        }
    }
}

fn open_artifact(path: &Path) -> Result<SafeTensorArtifact, PackageError> {
    SafeTensorArtifact::open(path).map_err(|error| PackageError::Artifact {
        path: path.to_owned(),
        message: error.to_string(),
    })
}

impl Weights {
    fn from_index(members: &MemberPolicy, index_path: PathBuf) -> Result<Self, PackageError> {
        let bytes = read_bounded(&index_path, MAX_INDEX_BYTES)?;
        let index: Value =
            serde_json::from_slice(&bytes).map_err(|error| PackageError::InvalidJson {
                path: index_path.clone(),
                message: error.to_string(),
            })?;
        let weight_map = index.get("weight_map").and_then(Value::as_object).ok_or(
            PackageError::InvalidWeightIndex(
                "weight index must contain an object-valued weight_map",
            ),
        )?;
        if weight_map.is_empty() {
            return Err(PackageError::InvalidWeightIndex(
                "weight_map must contain at least one parameter",
            ));
        }

        let mut resolved = BTreeMap::new();
        let mut shards = BTreeSet::new();
        for (parameter, value) in weight_map {
            if parameter.trim().is_empty() {
                return Err(PackageError::InvalidWeightIndex(
                    "weight_map contains an empty parameter name",
                ));
            }
            let shard = value.as_str().ok_or(PackageError::InvalidWeightIndex(
                "weight_map shard values must be strings",
            ))?;
            let path = resolve_member(members, Path::new(shard), true)?;
            shards.insert(path.clone());
            resolved.insert(parameter.clone(), path);
        }
        Ok(Self::Sharded {
            index_path,
            weight_map: resolved,
            shards: shards.into_iter().collect(),
        })
    }
}

/// Resolve a member path, rejecting escapes and non-files.
fn resolve_member(
    members: &MemberPolicy,
    relative: &Path,
    shard: bool,
) -> Result<PathBuf, PackageError> {
    optional_member(members, relative, shard)?.ok_or_else(|| {
        let path = members.root().join(relative);
        let message = "file does not exist".to_owned();
        if shard {
            PackageError::MissingShard { path, message }
        } else {
            PackageError::MissingPackageFile { path, message }
        }
    })
}

/// Resolve a member that may legitimately be absent. An existing but broken
/// member, including a dangling link, is a package error.
fn optional_member(
    members: &MemberPolicy,
    relative: &Path,
    shard: bool,
) -> Result<Option<PathBuf>, PackageError> {
    if relative.as_os_str().is_empty()
        || relative.is_absolute()
        || relative.components().any(|component| {
            matches!(
                component,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        return Err(unsafe_member_path(relative, shard));
    }
    let joined = members.root().join(relative);
    let canonical = match fs::canonicalize(&joined) {
        Ok(path) => path,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            match fs::symlink_metadata(&joined) {
                Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
                Err(error) => return Err(package_io(&joined, &error)),
                Ok(_) => return Err(package_io(&joined, &error)),
            }
        }
        Err(error) => return Err(package_io(&joined, &error)),
    };
    if !members.allows(&canonical) {
        return Err(unsafe_member_path(relative, shard));
    }
    if !fs::metadata(&canonical)
        .map_err(|error| package_io(&canonical, &error))?
        .is_file()
    {
        return Err(PackageError::Io {
            path: canonical,
            message: "not a regular file".to_owned(),
        });
    }
    Ok(Some(canonical))
}

fn package_io(path: &Path, error: &io::Error) -> PackageError {
    PackageError::Io {
        path: path.to_owned(),
        message: error.to_string(),
    }
}

fn read_bounded(path: &Path, limit: u64) -> Result<Vec<u8>, PackageError> {
    let file = fs::File::open(path).map_err(|error| package_io(path, &error))?;
    let too_large = || PackageError::MetadataTooLarge {
        path: path.to_owned(),
        limit,
    };
    if file
        .metadata()
        .map_err(|error| package_io(path, &error))?
        .len()
        > limit
    {
        return Err(too_large());
    }
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| package_io(path, &error))?;
    if bytes.len() as u64 > limit {
        return Err(too_large());
    }
    Ok(bytes)
}

fn unsafe_member_path(relative: &Path, shard: bool) -> PackageError {
    if shard {
        PackageError::UnsafeShardPath(relative.to_owned())
    } else {
        PackageError::UnsafePackagePath(relative.to_owned())
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PackageError {
    Io { path: PathBuf, message: String },
    NotDirectory(PathBuf),
    MetadataTooLarge { path: PathBuf, limit: u64 },
    InvalidJson { path: PathBuf, message: String },
    InvalidConfig(&'static str),
    MissingWeights(PathBuf),
    InvalidWeightIndex(&'static str),
    MissingShard { path: PathBuf, message: String },
    UnsafeShardPath(PathBuf),
    MissingPackageFile { path: PathBuf, message: String },
    UnsafePackagePath(PathBuf),
    UnknownParameter(String),
    Artifact { path: PathBuf, message: String },
}

impl fmt::Display for PackageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { path, message } => write!(f, "could not read {}: {message}", path.display()),
            Self::NotDirectory(path) => {
                write!(f, "{} is not a model-package directory", path.display())
            }
            Self::MetadataTooLarge { path, limit } => {
                write!(f, "metadata file {} exceeds {limit} bytes", path.display())
            }
            Self::InvalidJson { path, message } => {
                write!(f, "invalid JSON in {}: {message}", path.display())
            }
            Self::InvalidConfig(message) => write!(f, "invalid model config: {message}"),
            Self::MissingWeights(root) => write!(
                f,
                "model package {} has neither model.safetensors nor model.safetensors.index.json",
                root.display()
            ),
            Self::InvalidWeightIndex(message) => {
                write!(f, "invalid SafeTensors weight index: {message}")
            }
            Self::MissingShard { path, message } => {
                write!(
                    f,
                    "model weight shard {} is unavailable: {message}",
                    path.display()
                )
            }
            Self::UnsafeShardPath(path) => write!(
                f,
                "weight index shard path {} escapes the model package",
                path.display()
            ),
            Self::MissingPackageFile { path, message } => {
                write!(
                    f,
                    "model package file {} is unavailable: {message}",
                    path.display()
                )
            }
            Self::UnsafePackagePath(path) => {
                write!(
                    f,
                    "package path {} escapes the model package",
                    path.display()
                )
            }
            Self::UnknownParameter(name) => {
                write!(f, "weight index has no parameter {name:?}")
            }
            Self::Artifact { path, message } => {
                write!(f, "invalid weight artifact {}: {message}", path.display())
            }
        }
    }
}

impl std::error::Error for PackageError {}

#[cfg(test)]
mod tests {
    use std::env;
    use std::fmt::Write as _;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;

    const CONFIG_BYTES: &[u8] = br#"{"architectures":["FixtureEncoder"],"hidden_size":3}"#;

    static NEXT_DIR: AtomicU64 = AtomicU64::new(1);

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            let id = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!("ribn-hf-{}-{id}", process::id()));
            fs::create_dir(&path).expect("test directory");
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn safetensors_fixture(name: &str, values: &[f32], shape: &[usize]) -> Vec<u8> {
        let mut data = Vec::new();
        for value in values {
            data.extend_from_slice(&value.to_le_bytes());
        }
        let shape = shape
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join(",");
        let mut header = format!(
            r#"{{"{name}":{{"dtype":"F32","shape":[{shape}],"data_offsets":[0,{}]}}}}"#,
            data.len()
        )
        .into_bytes();
        while header.len() % 8 != 0 {
            header.push(b' ');
        }
        let mut artifact = Vec::new();
        artifact.extend_from_slice(
            &u64::try_from(header.len())
                .expect("fixture header length")
                .to_le_bytes(),
        );
        artifact.extend_from_slice(&header);
        artifact.extend_from_slice(&data);
        artifact
    }

    fn write_config(root: &Path) {
        fs::write(root.join(CONFIG_FILE), CONFIG_BYTES).expect("config");
    }

    /// Build a Hugging Face cache repository the way `huggingface_hub` lays it out:
    /// content-addressed blobs beside a snapshot directory of symlinks.
    ///
    /// Each member is `(blob name, snapshot name, bytes)`. Returns the snapshot a
    /// caller would pass to [`LocalModelPackage::open`] and the canonical blobs
    /// directory that its members are expected to resolve into.
    #[cfg(unix)]
    fn cache_repository(
        root: &Path,
        revision: &str,
        members: &[(&str, &str, Vec<u8>)],
    ) -> (PathBuf, PathBuf) {
        let repository = root.join("models--acme--fixture");
        let blobs = repository.join(BLOBS_DIR);
        let snapshot = repository.join(SNAPSHOTS_DIR).join(revision);
        fs::create_dir_all(&blobs).expect("blobs directory");
        fs::create_dir_all(&snapshot).expect("snapshot directory");
        for (blob, name, bytes) in members {
            fs::write(blobs.join(blob), bytes).expect("blob");
            symlink(
                Path::new("..").join("..").join(BLOBS_DIR).join(blob),
                snapshot.join(name),
            )
            .expect("snapshot symlink");
        }
        (snapshot, fs::canonicalize(&blobs).expect("canonical blobs"))
    }

    #[test]
    fn resolves_unsharded_package_without_interpreting_model_semantics() {
        let dir = TestDir::new();
        write_config(dir.path());
        fs::write(
            dir.path().join(SINGLE_WEIGHTS),
            safetensors_fixture("embeddings.weight", &[1.0, 2.0, 3.0], &[1, 3]),
        )
        .expect("weights");
        fs::write(dir.path().join("tokenizer.json"), b"{}\n").expect("tokenizer metadata");

        let package = LocalModelPackage::open(dir.path()).expect("package");
        assert_eq!(
            package.config()["architectures"][0],
            Value::String("FixtureEncoder".to_owned())
        );
        assert!(matches!(
            package.weight_layout(),
            WeightLayout::Single { .. }
        ));
        let artifact = package
            .open_weights_for("embeddings.weight")
            .expect("artifact");
        assert_eq!(
            artifact
                .tensor("embeddings.weight")
                .expect("tensor")
                .shape(),
            [1, 3]
        );
        let mut weights = package.weight_set();
        assert_eq!(weights.opened_shard_count(), 0);
        assert_eq!(
            weights
                .tensor("embeddings.weight")
                .expect("cached tensor")
                .shape(),
            [1, 3]
        );
        assert_eq!(weights.opened_shard_count(), 1);
        assert!(weights.tensor("embeddings.weight").is_ok());
        assert_eq!(weights.opened_shard_count(), 1);
        assert!(
            package
                .package_file("tokenizer.json")
                .expect("tokenizer")
                .is_file()
        );
    }

    #[test]
    fn resolves_sharded_weight_index_and_parameter_ownership() {
        let dir = TestDir::new();
        write_config(dir.path());
        let first = "model-00001-of-00002.safetensors";
        let second = "model-00002-of-00002.safetensors";
        fs::write(
            dir.path().join(first),
            safetensors_fixture("embeddings.weight", &[1.0, 2.0, 3.0], &[1, 3]),
        )
        .expect("first shard");
        fs::write(
            dir.path().join(second),
            safetensors_fixture("projection.weight", &[4.0, 5.0, 6.0], &[1, 3]),
        )
        .expect("second shard");
        fs::write(
            dir.path().join(WEIGHT_INDEX),
            format!(
                r#"{{"metadata":{{"total_size":24}},"weight_map":{{"embeddings.weight":"{first}","projection.weight":"{second}"}}}}"#
            ),
        )
        .expect("index");

        let package = LocalModelPackage::open(dir.path()).expect("package");
        let WeightLayout::Sharded {
            shards,
            parameter_count,
            ..
        } = package.weight_layout()
        else {
            panic!("expected sharded weights");
        };
        assert_eq!(shards.len(), 2);
        assert_eq!(parameter_count, 2);
        assert_eq!(
            package
                .weight_file("projection.weight")
                .and_then(Path::file_name)
                .and_then(|name| name.to_str()),
            Some(second)
        );
        let artifact = package
            .open_weights_for("projection.weight")
            .expect("projection shard");
        assert!(artifact.tensor("projection.weight").is_ok());
        assert!(matches!(
            package.open_weights_for("missing.weight"),
            Err(PackageError::UnknownParameter(name)) if name == "missing.weight"
        ));

        let mut weights = package.weight_set();
        assert_eq!(weights.opened_shard_count(), 0);
        assert!(weights.tensor("projection.weight").is_ok());
        assert_eq!(weights.opened_shard_count(), 1);
        assert!(weights.tensor("projection.weight").is_ok());
        assert_eq!(weights.opened_shard_count(), 1);
        assert!(weights.tensor("embeddings.weight").is_ok());
        assert_eq!(weights.opened_shard_count(), 2);
        assert!(matches!(
            weights.tensor("missing.weight"),
            Err(PackageError::UnknownParameter(name)) if name == "missing.weight"
        ));
    }

    #[test]
    fn rejects_weight_index_paths_that_escape_package() {
        let dir = TestDir::new();
        write_config(dir.path());
        fs::write(
            dir.path().join(WEIGHT_INDEX),
            br#"{"weight_map":{"weight":"../outside.safetensors"}}"#,
        )
        .expect("index");
        assert!(matches!(
            LocalModelPackage::open(dir.path()),
            Err(PackageError::UnsafeShardPath(path)) if path.as_path() == Path::new("../outside.safetensors")
        ));
    }

    #[cfg(unix)]
    #[test]
    fn resolves_symlinked_cache_snapshot_through_repository_blobs() {
        let dir = TestDir::new();
        let (snapshot, blobs) = cache_repository(
            dir.path(),
            "8f9a1c2d",
            &[
                ("blob-config", CONFIG_FILE, CONFIG_BYTES.to_vec()),
                (
                    "blob-weights",
                    SINGLE_WEIGHTS,
                    safetensors_fixture("embeddings.weight", &[1.0, 2.0, 3.0], &[1, 3]),
                ),
                ("blob-tokenizer", "tokenizer.json", b"{}\n".to_vec()),
            ],
        );

        let package = LocalModelPackage::open(&snapshot).expect("snapshot package");
        assert_eq!(package.root(), fs::canonicalize(&snapshot).expect("root"));
        assert_eq!(package.config_path(), blobs.join("blob-config"));
        assert!(matches!(
            package.weight_layout(),
            WeightLayout::Single { path } if path == blobs.join("blob-weights")
        ));
        let artifact = package
            .open_weights_for("embeddings.weight")
            .expect("artifact through the snapshot link");
        assert!(artifact.tensor("embeddings.weight").is_ok());
        assert_eq!(
            package.package_file("tokenizer.json").expect("tokenizer"),
            blobs.join("blob-tokenizer")
        );
    }

    #[cfg(unix)]
    #[test]
    fn resolves_sharded_cache_snapshot_through_repository_blobs() {
        let dir = TestDir::new();
        let first = "model-00001-of-00002.safetensors";
        let second = "model-00002-of-00002.safetensors";
        let index = format!(
            r#"{{"metadata":{{"total_size":24}},"weight_map":{{"embeddings.weight":"{first}","projection.weight":"{second}"}}}}"#
        );
        let (snapshot, blobs) = cache_repository(
            dir.path(),
            "8f9a1c2d",
            &[
                ("blob-config", CONFIG_FILE, CONFIG_BYTES.to_vec()),
                ("blob-index", WEIGHT_INDEX, index.into_bytes()),
                (
                    "blob-first",
                    first,
                    safetensors_fixture("embeddings.weight", &[1.0, 2.0, 3.0], &[1, 3]),
                ),
                (
                    "blob-second",
                    second,
                    safetensors_fixture("projection.weight", &[4.0, 5.0, 6.0], &[1, 3]),
                ),
            ],
        );

        let package = LocalModelPackage::open(&snapshot).expect("sharded snapshot package");
        let WeightLayout::Sharded {
            shards,
            parameter_count,
            ..
        } = package.weight_layout()
        else {
            panic!("expected sharded weights");
        };
        assert_eq!(parameter_count, 2);
        assert_eq!(
            shards,
            vec![blobs.join("blob-first"), blobs.join("blob-second")]
        );
        let mut weights = package.weight_set();
        assert!(weights.tensor("embeddings.weight").is_ok());
        assert!(weights.tensor("projection.weight").is_ok());
        assert_eq!(weights.opened_shard_count(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn cache_snapshot_policy_still_rejects_links_outside_the_repository() {
        let dir = TestDir::new();
        let outside = dir.path().join("outside.safetensors");
        fs::write(
            &outside,
            safetensors_fixture("embeddings.weight", &[1.0, 2.0, 3.0], &[1, 3]),
        )
        .expect("outside artifact");
        let (snapshot, _) = cache_repository(
            dir.path(),
            "8f9a1c2d",
            &[
                ("blob-config", CONFIG_FILE, CONFIG_BYTES.to_vec()),
                (
                    "blob-weights",
                    SINGLE_WEIGHTS,
                    safetensors_fixture("embeddings.weight", &[1.0, 2.0, 3.0], &[1, 3]),
                ),
            ],
        );
        fs::write(dir.path().join("secret.json"), b"{}\n").expect("outside file");
        symlink(
            dir.path().join("secret.json"),
            snapshot.join("tokenizer.json"),
        )
        .expect("escaping package link");

        let package = LocalModelPackage::open(&snapshot).expect("snapshot package");
        assert!(matches!(
            package.package_file("tokenizer.json"),
            Err(PackageError::UnsafePackagePath(path)) if path.as_path() == Path::new("tokenizer.json")
        ));

        // A weight member that escapes the repository is rejected while opening,
        // so a package never exposes an authorized handle to an outside file.
        let escaped = cache_repository(
            dir.path(),
            "0badc0de",
            &[("blob-config", CONFIG_FILE, CONFIG_BYTES.to_vec())],
        )
        .0;
        symlink(&outside, escaped.join(SINGLE_WEIGHTS)).expect("escaping weight link");
        assert!(matches!(
            LocalModelPackage::open(&escaped),
            Err(PackageError::UnsafeShardPath(path)) if path.as_path() == Path::new(SINGLE_WEIGHTS)
        ));
    }

    #[cfg(unix)]
    #[test]
    fn snapshot_shaped_directories_that_are_not_cache_repositories_stay_confined() {
        let dir = TestDir::new();
        let outside = dir.path().join("outside.safetensors");
        fs::write(
            &outside,
            safetensors_fixture("embeddings.weight", &[1.0, 2.0, 3.0], &[1, 3]),
        )
        .expect("outside artifact");

        // Same directory shape as a cache snapshot, but the repository directory
        // is not a `models--` cache entry, so only the directory itself is trusted.
        let snapshot = dir.path().join("plain/snapshots/8f9a1c2d");
        fs::create_dir_all(dir.path().join("plain/blobs")).expect("sibling blobs");
        fs::create_dir_all(&snapshot).expect("snapshot directory");
        write_config(&snapshot);
        symlink(&outside, snapshot.join(SINGLE_WEIGHTS)).expect("escaping weight link");

        assert!(matches!(
            LocalModelPackage::open(&snapshot),
            Err(PackageError::UnsafeShardPath(path)) if path.as_path() == Path::new(SINGLE_WEIGHTS)
        ));
    }

    /// Cache-entry counts and owning readers remain distinct; eviction never
    /// invalidates an existing reader or makes its descriptor reusable. Reading across three shards
    /// under a bound of one must not accumulate three artifacts.
    #[test]
    fn bounded_residency_keeps_one_shard_open_across_a_sharded_model() {
        let dir = TestDir::new();
        write_config(dir.path());
        let shards = [
            ("model-00001-of-00003.safetensors", "first.weight"),
            ("model-00002-of-00003.safetensors", "second.weight"),
            ("model-00003-of-00003.safetensors", "third.weight"),
        ];
        let mut map = String::new();
        for (position, (file, parameter)) in shards.iter().enumerate() {
            fs::write(
                dir.path().join(file),
                safetensors_fixture(parameter, &[1.0, 2.0, 3.0], &[1, 3]),
            )
            .expect("shard");
            if position > 0 {
                map.push(',');
            }
            let _ = write!(map, r#""{parameter}":"{file}""#);
        }
        fs::write(
            dir.path().join(WEIGHT_INDEX),
            format!(r#"{{"weight_map":{{{map}}}}}"#),
        )
        .expect("index");

        let package = LocalModelPackage::open(dir.path()).expect("package");
        let mut retained = package.weight_set();
        for (_, parameter) in shards {
            assert!(retained.tensor(parameter).is_ok());
        }
        assert_eq!(retained.residency(), ResidencyPolicy::Retain);
        assert_eq!(retained.opened_shard_count(), 3);
        assert_eq!(retained.resident_payload_bytes(), 0);
        drop(retained);

        let mut bounded = package.weight_set_resident(1).expect("bounded set");
        assert_eq!(
            bounded.residency(),
            ResidencyPolicy::Resident { max_open_shards: 1 }
        );
        for (_, parameter) in shards {
            assert!(bounded.tensor(parameter).is_ok());
            assert_eq!(bounded.opened_shard_count(), 1, "residency stays bounded");
        }
        assert_eq!(bounded.resident_payload_bytes(), 0);
        // Revisiting the evicted shard revalidates its header without growing residency.
        assert!(bounded.tensor("first.weight").is_ok());
        assert_eq!(bounded.opened_shard_count(), 1);
        assert_eq!(bounded.resident_payload_bytes(), 0);

        // An incoming shard must not overlap this cache's old backing, even
        // when opening/validation fails. A caller-held clone remains valid.
        let clone = bounded.artifact("first.weight").unwrap().clone();
        fs::write(dir.path().join(shards[1].0), b"invalid artifact").unwrap();
        assert!(bounded.tensor("second.weight").is_err());
        assert_eq!(bounded.opened_shard_count(), 0);
        assert_eq!(bounded.resident_payload_bytes(), 0);
        let mut payload = Vec::new();
        std::io::Read::read_to_end(
            &mut clone.tensor("first.weight").unwrap().reader(),
            &mut payload,
        )
        .unwrap();
        assert_eq!(
            payload,
            [1.0_f32, 2.0, 3.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>()
        );
        assert!(bounded.tensor("first.weight").is_ok());

        assert!(matches!(
            package.weight_set_resident(0),
            Err(PackageError::InvalidConfig(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn resolves_single_and_sharded_snapshots_through_versioned_shared_blobs() {
        for sharded in [false, true] {
            let dir = TestDir::new();
            let mut entries = vec![
                ("config-etag", CONFIG_FILE, CONFIG_BYTES.to_vec()),
                ("tokenizer-etag", "tokenizer.json", b"{}\n".to_vec()),
            ];
            let first = if sharded {
                "part-1.safetensors"
            } else {
                SINGLE_WEIGHTS
            };
            entries.push((
                "weights-etag",
                first,
                safetensors_fixture("embeddings.weight", &[1.0, 2.0, 3.0], &[1, 3]),
            ));
            if sharded {
                entries.push((
                    "second-etag",
                    "part-2.safetensors",
                    safetensors_fixture("projection.weight", &[4.0, 5.0, 6.0], &[1, 3]),
                ));
                entries.push(("index-etag", WEIGHT_INDEX,
                    br#"{"weight_map":{"embeddings.weight":"part-1.safetensors","projection.weight":"part-2.safetensors"}}"#.to_vec()));
            }
            let (snapshot, repository_blobs) = cache_repository(dir.path(), "revision", &entries);
            let shared = dir.path().join("blobs");
            fs::create_dir_all(shared.join("00")).unwrap();
            fs::write(shared.join(".huggingface-shared-blobs"), b"1\n").unwrap();
            let mut canonical_members = BTreeMap::new();
            for (i, (etag, member, data)) in entries.iter().enumerate() {
                // ETag/LFS names and Xet object IDs are deliberately unrelated.
                let object = shared.join("00").join(format!("{i:064x}"));
                fs::write(&object, data).unwrap();
                fs::remove_file(repository_blobs.join(etag)).unwrap();
                symlink(&object, repository_blobs.join(etag)).unwrap();
                canonical_members.insert(*member, fs::canonicalize(object).unwrap());
            }
            let package = LocalModelPackage::open(&snapshot).unwrap();
            assert_eq!(
                package.config(),
                &serde_json::from_slice::<Value>(CONFIG_BYTES).unwrap()
            );
            assert_eq!(package.config_path(), canonical_members[CONFIG_FILE]);
            assert_eq!(
                package.package_file("tokenizer.json").unwrap(),
                canonical_members["tokenizer.json"]
            );
            let artifact = package.open_weights_for("embeddings.weight").unwrap();
            assert_eq!(
                artifact.tensor("embeddings.weight").unwrap().shape(),
                [1, 3]
            );
            if sharded {
                assert_eq!(
                    package
                        .open_weights_for("projection.weight")
                        .unwrap()
                        .tensor("projection.weight")
                        .unwrap()
                        .shape(),
                    [1, 3]
                );
            }
            // Unmarked/unsupported stores are never a reason to widen the root.
            for marker in [b"".as_slice(), b"1", b"2\n", b"1\njunk"] {
                fs::write(shared.join(".huggingface-shared-blobs"), marker).unwrap();
                assert!(matches!(
                    LocalModelPackage::open(&snapshot),
                    Err(PackageError::UnsafePackagePath(_))
                ));
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn shared_blob_policy_rejects_spoofed_stores_and_non_blob_targets() {
        let dir = TestDir::new();
        let root = dir.path().join("blobs");
        fs::create_dir_all(root.join("00")).unwrap();
        let marker = root.join(".huggingface-shared-blobs");
        fs::write(&marker, b"1\n").unwrap();
        let valid = root.join("00").join("0".repeat(64));
        fs::write(&valid, b"data").unwrap();
        let canonical_root = fs::canonicalize(&root).unwrap();
        let store = SharedBlobs::discover(canonical_root.clone()).unwrap();
        assert!(store.contains(&fs::canonicalize(&valid).unwrap()));
        for relative in [
            format!("00/{}", "0".repeat(63)),
            format!("00/{}", "A".repeat(64)),
            format!("01/{}", "0".repeat(64)),
            format!("00/{}.refs", "0".repeat(64)),
            format!("00/{}.lock", "0".repeat(64)),
            format!("00/nested/{}", "0".repeat(64)),
            "unrelated.json".to_owned(),
        ] {
            let candidate = root.join(relative);
            fs::create_dir_all(candidate.parent().unwrap()).unwrap();
            fs::write(&candidate, b"not an authorized blob").unwrap();
            assert!(!store.contains(&fs::canonicalize(candidate).unwrap()));
        }
        let outside = dir.path().join("outside");
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join(format!("11{}", "0".repeat(62))), b"host file").unwrap();
        symlink(&outside, root.join("11")).unwrap();
        let escape = root.join("11").join(format!("11{}", "0".repeat(62)));
        assert!(!store.contains(&fs::canonicalize(escape).unwrap()));
        fs::create_dir_all(root.join("02").join(format!("02{}", "0".repeat(62)))).unwrap();
        assert!(
            !store.contains(
                &canonical_root
                    .join("02")
                    .join(format!("02{}", "0".repeat(62)))
            )
        );
        let alias = dir.path().join("store-link");
        symlink(&root, &alias).unwrap();
        assert!(SharedBlobs::discover(alias).is_none());
        fs::remove_file(&marker).unwrap();
        assert!(SharedBlobs::discover(canonical_root.clone()).is_none());
        let external_marker = outside.join("marker");
        fs::write(&external_marker, b"1\n").unwrap();
        symlink(&external_marker, &marker).unwrap();
        assert!(SharedBlobs::discover(canonical_root.clone()).is_none());
        fs::remove_file(&marker).unwrap();
        fs::create_dir(marker).unwrap();
        assert!(SharedBlobs::discover(canonical_root).is_none());
    }

    #[test]
    fn metadata_files_are_bounded_before_parsing() {
        for (name, max) in [
            (CONFIG_FILE, MAX_CONFIG_BYTES),
            (WEIGHT_INDEX, MAX_INDEX_BYTES),
        ] {
            let dir = TestDir::new();
            write_config(dir.path());
            let file = dir.path().join(name);
            fs::File::create(file).unwrap().set_len(max + 1).unwrap();
            assert!(matches!(LocalModelPackage::open(dir.path()),
                Err(PackageError::MetadataTooLarge { path, limit }) if path.ends_with(name) && limit == max));
        }
    }

    #[test]
    fn an_existing_index_directory_is_an_error_even_with_single_file_weights() {
        let dir = TestDir::new();
        write_config(dir.path());
        fs::write(dir.path().join(SINGLE_WEIGHTS), b"unused").unwrap();
        fs::create_dir(dir.path().join(WEIGHT_INDEX)).unwrap();
        assert!(matches!(LocalModelPackage::open(dir.path()),
            Err(PackageError::Io { path, message }) if path.ends_with(WEIGHT_INDEX) && message == "not a regular file"));
    }

    #[cfg(unix)]
    #[test]
    fn an_existing_broken_index_link_does_not_fall_back_to_single_weights() {
        let dir = TestDir::new();
        write_config(dir.path());
        fs::write(dir.path().join(SINGLE_WEIGHTS), b"unused").unwrap();
        let index = dir.path().join(WEIGHT_INDEX);
        for target in ["absent", WEIGHT_INDEX] {
            symlink(target, &index).unwrap();
            assert!(matches!(LocalModelPackage::open(dir.path()),
                Err(PackageError::Io { path, .. }) if path.ends_with(WEIGHT_INDEX)));
            fs::remove_file(&index).unwrap();
        }
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_repository_blobs_directory_does_not_enable_shared_blobs() {
        let hub = TestDir::new();
        let repository = hub.path().join("models--test");
        let snapshot = repository.join("snapshots/rev");
        fs::create_dir_all(&snapshot).unwrap();
        let shared_root = hub.path().join("blobs");
        fs::create_dir_all(shared_root.join("00")).unwrap();
        fs::write(shared_root.join(".huggingface-shared-blobs"), b"1\n").unwrap();
        let blob = shared_root.join("00").join("0".repeat(64));
        fs::write(&blob, CONFIG_BYTES).unwrap();
        symlink(&shared_root, repository.join("blobs")).unwrap();
        symlink(&blob, snapshot.join(CONFIG_FILE)).unwrap();
        fs::write(snapshot.join(SINGLE_WEIGHTS), b"unused").unwrap();
        assert!(matches!(LocalModelPackage::open(snapshot),
            Err(PackageError::UnsafePackagePath(path)) if path == Path::new(CONFIG_FILE)));
    }
}
