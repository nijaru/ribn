//! Device execution for the encoder.
//!
//! One encoder owns its prepared weights and a CUDA stream. A request is submitted
//! as an owned [`EncoderSubmission`]: the device buffers it needs stay alive with
//! it, and its recorded completion event is the single ordering point covering
//! every kernel and copy of that request. A submission therefore outlives any
//! borrow of the encoder and can be handed to a consumer that must respect that
//! producer dependency before it reads or reuses the storage.
//!
//! Projections are dense GEMMs and run on cuBLAS. The remaining per-row and
//! elementwise work runs on `engine-nvidia`'s encoder primitives.
//!
//! Which shapes this encoder can execute, and how many device bytes each of them
//! holds, are host decisions in [`crate::request`]; this module materializes them
//! rather than re-deriving them.

use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use cudarc::cublas::sys::cublasOperation_t;
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig};
use cudarc::driver::{CudaContext, CudaEvent, CudaSlice, CudaStream, DeviceRepr, result, sys};
use engine_nvidia::{CudaEncoderKernelError, CudaEncoderOps};
use ribn_foundation::PoolLease;
use ribn_hf::LocalModelPackage;

use crate::config::{BertConfig, ConfigError};
use crate::request::{EncoderConstraint, EncoderPreparation, EncoderRequest, EncoderShape};
use crate::weights::{Dense as HostDense, HostWeights, LayerNorm as HostLayerNorm, WeightError};

/// Requests one accepted range may contain when the deployment does not say.
///
/// This is deployment policy, not a model property: it caps how much of one batch
/// the encoder enqueues at once. The shared pool remains the byte bound, and the
/// runtime shrinks the accepted range further when it cannot reserve the envelopes.
pub const DEFAULT_MAX_BATCH_ITEMS: usize = 16;

/// Encoder results for one request.
#[derive(Clone, Debug, PartialEq)]
pub struct EncoderOutput {
    /// `[sequence, hidden]` row-major hidden states after the last layer.
    pub last_hidden_state: Vec<f32>,
    /// Pooled `[hidden]` vector from the first position.
    pub pooled: Vec<f32>,
}

/// Why an encoder request could not be prepared or executed.
#[derive(Debug)]
pub enum EncoderError {
    Config(ConfigError),
    Weights(WeightError),
    Package(String),
    Kernels(CudaEncoderKernelError),
    Driver(String),
    /// The request itself can never run on this encoder, whatever is released.
    InvalidRequest(EncoderConstraint),
    /// The device failed and completion could not be established, so the encoder
    /// keeps quarantined work and refuses new submissions until it can.
    Faulted(String),
    /// Explicit shutdown has begun; direct submissions are no longer allowed.
    Closed,
}

impl fmt::Display for EncoderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(error) => write!(f, "encoder configuration: {error}"),
            Self::Weights(error) => write!(f, "encoder parameters: {error}"),
            Self::Package(message) => write!(f, "encoder package: {message}"),
            Self::Kernels(error) => write!(f, "encoder kernels: {error}"),
            Self::Driver(message) => write!(f, "encoder driver: {message}"),
            Self::InvalidRequest(constraint) => write!(f, "encoder request: {constraint}"),
            Self::Closed => f.write_str("encoder admission is closed"),
            Self::Faulted(message) => write!(
                f,
                "encoder is faulted and retains quarantined device work: {message}"
            ),
        }
    }
}

impl std::error::Error for EncoderError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Config(error) => Some(error),
            Self::Weights(error) => Some(error),
            Self::Kernels(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ConfigError> for EncoderError {
    fn from(error: ConfigError) -> Self {
        Self::Config(error)
    }
}

impl From<WeightError> for EncoderError {
    fn from(error: WeightError) -> Self {
        Self::Weights(error)
    }
}

impl From<CudaEncoderKernelError> for EncoderError {
    fn from(error: CudaEncoderKernelError) -> Self {
        Self::Kernels(error)
    }
}

impl From<EncoderConstraint> for EncoderError {
    fn from(constraint: EncoderConstraint) -> Self {
        Self::InvalidRequest(constraint)
    }
}

/// A prepared BERT encoder on one CUDA device.
pub struct CudaBertEncoder {
    requests: EncoderPreparation,
    max_batch_items: usize,
    prepared: Arc<Prepared>,
    retirement: EncoderRetirement,
}

impl CudaBertEncoder {
    /// Resolve a package, validate its configuration and prepare its weights.
    ///
    /// # Errors
    /// Returns [`EncoderError`] for an unusable configuration, a missing or
    /// mis-shaped parameter, or a CUDA/NVRTC/cuBLAS failure.
    pub fn load(package_root: impl AsRef<Path>, device_index: usize) -> Result<Self, EncoderError> {
        let package = LocalModelPackage::open(package_root.as_ref())
            .map_err(|error| EncoderError::Package(error.to_string()))?;
        let config = BertConfig::from_json(package.config())?;
        let host = HostWeights::load(&package, &config)?;
        Self::from_host(config, &host, device_index)
    }

    /// Prepare an already-loaded host parameter set on the device.
    ///
    /// # Errors
    /// Returns [`EncoderError`] for a configuration/parameter mismatch or a CUDA,
    /// NVRTC or cuBLAS failure.
    pub fn from_host(
        config: BertConfig,
        host: &HostWeights,
        device_index: usize,
    ) -> Result<Self, EncoderError> {
        host.validate(&config)?;
        let requests = EncoderPreparation::new(config, CudaEncoderOps::MAX_ATTENTION_SEQUENCE)?;
        let context = CudaContext::new(device_index)
            .map_err(|error| EncoderError::Driver(error.to_string()))?;
        // SAFETY: this context handle and stream are private. All allocation,
        // use (including cuBLAS and readback), and frees are ordered on this
        // one stream. No buffer or stream escapes the encoder/result API.
        // Untracked alloc has no fallible tracking-event creation after malloc.
        unsafe { context.disable_event_tracking() };
        let stream = context
            .new_stream()
            .map_err(|error| EncoderError::Driver(error.to_string()))?;
        let ops = CudaEncoderOps::from_context(&context, Arc::clone(&stream))?;
        let blas = CudaBlas::new(Arc::clone(&stream))
            .map_err(|error| EncoderError::Driver(error.to_string()))?;
        let upload = |values: &[f32]| -> Result<CudaSlice<f32>, EncoderError> {
            stream
                .clone_htod(values)
                .map_err(|error| EncoderError::Driver(error.to_string()))
        };
        let upload_dense = |dense: &HostDense| -> Result<DeviceDense, EncoderError> {
            Ok(DeviceDense {
                input: dense.input,
                output: dense.output,
                weight: upload(&dense.weight)?,
                bias: upload(&dense.bias)?,
            })
        };
        let upload_norm = |norm: &HostLayerNorm| -> Result<DeviceLayerNorm, EncoderError> {
            Ok(DeviceLayerNorm {
                weight: upload(&norm.weight)?,
                bias: upload(&norm.bias)?,
            })
        };
        let weights = DeviceWeights {
            word_embeddings: upload(&host.word_embeddings)?,
            position_embeddings: upload(&host.position_embeddings)?,
            token_type_embeddings: upload(&host.token_type_embeddings)?,
            embedding_norm: upload_norm(&host.embedding_norm)?,
            layers: host
                .layers
                .iter()
                .map(|layer| -> Result<DeviceLayer, EncoderError> {
                    Ok(DeviceLayer {
                        query: upload_dense(&layer.query)?,
                        key: upload_dense(&layer.key)?,
                        value: upload_dense(&layer.value)?,
                        attention_output: upload_dense(&layer.attention_output)?,
                        attention_norm: upload_norm(&layer.attention_norm)?,
                        intermediate: upload_dense(&layer.intermediate)?,
                        output: upload_dense(&layer.output)?,
                        output_norm: upload_norm(&layer.output_norm)?,
                    })
                })
                .collect::<Result<Vec<_>, EncoderError>>()?,
            pooler: upload_dense(&host.pooler)?,
        };
        stream
            .synchronize()
            .map_err(|error| EncoderError::Driver(error.to_string()))?;
        Ok(Self {
            requests,
            max_batch_items: DEFAULT_MAX_BATCH_ITEMS,
            retirement: EncoderRetirement(Arc::new(RetirementOwner {
                stream,
                stream_op: Mutex::new(()),
                state: Mutex::new(Retirement::default()),
            })),
            prepared: Arc::new(Prepared { ops, blas, weights }),
        })
    }

    /// Set how many requests one accepted range may contain.
    ///
    /// Zero is not usable: the batching runtime refuses an executor that cannot run
    /// one item.
    #[must_use]
    pub fn with_max_batch_items(mut self, items: usize) -> Self {
        self.max_batch_items = items;
        self
    }

    #[must_use]
    pub const fn config(&self) -> &BertConfig {
        self.requests.config()
    }

    /// Host-prepared shapes and the effective model/backend sequence limit.
    #[must_use]
    pub const fn preparation(&self) -> &EncoderPreparation {
        &self.requests
    }

    /// Requests one accepted range may contain.
    #[must_use]
    pub const fn max_batch_items(&self) -> usize {
        self.max_batch_items
    }

    /// The stream every submission of this encoder runs on.
    #[must_use]
    fn stream(&self) -> &Arc<CudaStream> {
        self.prepared.ops.stream()
    }

    /// Bytes one request of `sequence` positions holds on the device until released.
    ///
    /// This is the request's real envelope: staging plus every activation the
    /// forward pass keeps alive. It is what a shared pool must cover before the work
    /// is admitted, and [`EncoderSubmission::device_bytes`] reports the same
    /// quantity from the allocations that actually exist.
    ///
    /// # Errors
    /// Returns [`EncoderError`] for a sequence this encoder cannot execute.
    pub fn request_bytes(&self, sequence: usize) -> Result<u64, EncoderError> {
        Ok(self.requests.shape(sequence)?.device_bytes())
    }

    /// Enqueue one request and return its owned device state.
    ///
    /// The returned submission owns every device buffer the request uses, the
    /// prepared resources they were launched against, and a completion event
    /// recorded after the last of them. Nothing is read back here, so the caller
    /// decides when to wait.
    ///
    /// A failure that leaves device work running keeps that storage in the encoder's
    /// retirement list, because no caller may free storage it cannot prove complete.
    /// The caller that holds a shared-pool reservation should use
    /// the internal `enqueue` path instead, so the charge covering that storage travels with
    /// it.
    ///
    /// # Errors
    /// Returns [`EncoderError`] for an invalid request, a CUDA/cuBLAS failure, or a
    /// faulted encoder.
    pub fn submit(&self, request: &EncoderRequest) -> Result<EncoderSubmission, EncoderError> {
        match self.enqueue(request) {
            Ok(submission) => Ok(submission),
            Err(failure) => Err(self.retire_failure(failure, None)),
        }
    }

    /// Enqueue one request, reporting what the attempt left behind on failure.
    ///
    /// The caller owns the reservation covering this request's storage, so it — not
    /// this method — pairs the two when the failure returned storage that may still
    /// be running.
    pub(crate) fn enqueue(
        &self,
        request: &EncoderRequest,
    ) -> Result<EncoderSubmission, EnqueueFailure> {
        // The guard is released on every return before the caller can retire
        // partial storage and attempt a drain.
        let _stream_guard = self.retirement.lock_stream();
        {
            let retirement = self.retirement();
            if retirement.closed {
                return Err(EnqueueFailure::refused(EncoderError::Closed));
            }
            if let Some(fault) = &retirement.fault {
                return Err(EnqueueFailure::refused(EncoderError::Faulted(
                    fault.clone(),
                )));
            }
        }
        let shape = self.requests.shape_of(request).map_err(|constraint| {
            EnqueueFailure::refused(EncoderError::InvalidRequest(constraint))
        })?;
        let stream = self.stream();
        let mut workspace = PartialWorkspace::default();
        if let Err(error) = workspace.allocate(stream, shape) {
            return Err(if workspace.tokens.is_some() {
                EnqueueFailure::partial(error, RequestStorage::Partial(workspace))
            } else {
                EnqueueFailure::refused(error)
            });
        }
        let mut submission = workspace.finish(
            Arc::clone(&self.prepared),
            shape,
            self.config().layer_norm_eps,
        );
        // Every buffer has an owner before any upload or clear can fail.
        if let Err(error) = submission
            .initialize(request)
            .and_then(|()| submission.run())
        {
            return Err(EnqueueFailure::partial(
                error,
                RequestStorage::Submission(submission),
            ));
        }
        #[cfg(test)]
        if tests::take_injected_enqueue_failure() {
            // A real device only reaches this path on an OOM or a device fault, which a
            // qualification run cannot schedule; the injection keeps the retirement
            // path itself testable on device.
            return Err(EnqueueFailure::partial(
                EncoderError::Driver("injected post-enqueue failure".to_owned()),
                RequestStorage::Submission(submission),
            ));
        }
        match stream.record_event(None) {
            Ok(event) => {
                submission.completion = Some(event);
                Ok(submission)
            }
            Err(error) => Err(EnqueueFailure::partial(
                EncoderError::Driver(error.to_string()),
                RequestStorage::Submission(submission),
            )),
        }
    }

    /// Keep storage a failed enqueue may still be running, with its reservation.
    ///
    /// A proven drain is the only thing that releases either, so this drains
    /// opportunistically and records a fault when it cannot. The caller gets its own
    /// error back unchanged.
    pub(crate) fn retire_failure(
        &self,
        failure: EnqueueFailure,
        lease: Option<PoolLease>,
    ) -> EncoderError {
        let EnqueueFailure { error, storage } = failure;
        if let Some(storage) = storage {
            self.retirement.quarantine(*storage, lease);
            let _ = self.drain_retirement();
        }
        error
    }

    /// Close direct admission and drain executor-owned retirement. Consumer
    /// outputs can outlive the encoder and are not taken back by shutdown.
    ///
    /// # Errors
    /// Returns the drain error and retains pending work for retry. Direct
    /// admission stays closed even if the drain fails.
    pub fn shutdown(&mut self) -> Result<(), EncoderError> {
        self.retirement().closed = true;
        self.drain_retirement().map(|_| ())
    }

    /// Wait for pending retirement on this encoder's stream.
    ///
    /// # Errors
    /// Returns the device error that prevented retirement; unresolved charges
    /// stay with the shared owner.
    pub fn drain_retirement(&self) -> Result<usize, EncoderError> {
        self.retirement.drain()
    }

    /// Keep a retry handle for this stream's retirement, even after the encoder
    /// and its results are dropped.
    #[must_use]
    pub fn retirement_handle(&self) -> EncoderRetirement {
        self.retirement.clone()
    }

    /// Requests whose device work is still held by this encoder.
    #[must_use]
    pub fn quarantined_requests(&self) -> usize {
        let retirement = self.retirement();
        retirement.quarantined.len() + retirement.free_pending.len()
    }

    /// Device bytes this encoder still holds for work that may not have completed.
    #[must_use]
    pub fn quarantined_bytes(&self) -> u64 {
        let retirement = self.retirement();
        retirement
            .quarantined
            .iter()
            .map(|entry| entry.storage.device_bytes())
            .chain(retirement.free_pending.iter().map(|entry| entry.bytes))
            .sum()
    }

    /// Shared-pool bytes this encoder still holds for quarantined work.
    ///
    /// A quarantined request keeps the reservation that was granted for it, so this
    /// equals its device bytes whenever a shared pool granted one. It is zero on the
    /// standalone submission path, which has no pool to account to.
    #[must_use]
    pub fn quarantined_charge(&self) -> u64 {
        let retirement = self.retirement();
        retirement
            .quarantined
            .iter()
            .map(|entry| entry.lease.as_ref())
            .chain(
                retirement
                    .free_pending
                    .iter()
                    .map(|entry| entry.lease.as_ref()),
            )
            .flatten()
            .fold(0_u64, |total, lease| total.saturating_add(lease.bytes()))
    }

    /// Whether the device failed and this encoder still holds quarantined work.
    #[must_use]
    pub fn is_faulted(&self) -> bool {
        self.retirement().fault.is_some()
    }

    /// The fault that stopped this encoder from accepting work, when it has one.
    #[must_use]
    pub fn fault(&self) -> Option<String> {
        self.retirement().fault.clone()
    }

    #[cfg(test)]
    fn quarantine(&self, submission: EncoderSubmission, lease: Option<PoolLease>) {
        self.retirement
            .quarantine(RequestStorage::Submission(submission), lease);
    }

    fn retirement(&self) -> std::sync::MutexGuard<'_, Retirement> {
        self.retirement.state()
    }

    /// Run one request to completion and read its results.
    ///
    /// # Errors
    /// Returns [`EncoderError`] for an invalid request, an execution failure, or a
    /// readback failure.
    pub fn encode(&self, request: &EncoderRequest) -> Result<EncoderOutput, EncoderError> {
        let submission = self.submit(request)?;
        submission.synchronize()?;
        submission.read()
    }
}

/// Owner of pending BERT buffer releases on one CUDA stream. A handle can
/// outlive submission and readback and can retry retirement after encoder shutdown.
#[derive(Clone)]
pub struct EncoderRetirement(Arc<RetirementOwner>);

impl EncoderRetirement {
    /// Establish completion of every quarantined request and release what is proven
    /// done.
    ///
    /// The encoder first drains the producer stream, then submits checked frees
    /// and drains again before releasing any charge. A failed synchronization
    /// keeps the retirement stage for retry. A failed free call is ambiguous:
    /// the encoder stays faulted and does not free that pointer a second time.
    ///
    /// # Errors
    /// Returns the device error that prevented completion.
    pub fn drain(&self) -> Result<usize, EncoderError> {
        let stream_guard = self.lock_stream();
        let mut retirement = self.state();
        if let Some(failure) = &retirement.free_failure {
            return Err(EncoderError::Faulted(failure.clone()));
        }
        if retirement.quarantined.is_empty() && retirement.free_pending.is_empty() {
            return Ok(0);
        }
        // Keep both the stream operations and the quarantine set stable
        // between proving producer completion and submitting frees.
        let stream = &self.0.stream;
        let attempt: Result<(), EncoderError> = (|| {
            if !retirement.quarantined.is_empty() {
                #[cfg(test)]
                if tests::take_injected_drain_failure() {
                    return Err(EncoderError::Driver(
                        "injected producer drain failure".into(),
                    ));
                }
                stream
                    .synchronize()
                    .map_err(|e| EncoderError::Driver(e.to_string()))?;
                for entry in std::mem::take(&mut retirement.quarantined) {
                    let bytes = entry.storage.device_bytes();
                    retirement.free_pending.push(PendingFree {
                        pointers: entry.storage.into_device_ptrs().into_iter(),
                        bytes,
                        lease: entry.lease,
                    });
                }
            }
            // Bind again after converting slices. Cudarc's event/stream teardown
            // may have recorded an error; no raw pointer is consumed by this check.
            stream
                .context()
                .bind_to_thread()
                .map_err(|e| EncoderError::Driver(e.to_string()))?;
            for entry in &mut retirement.free_pending {
                for ptr in entry.pointers.by_ref().flatten() {
                    // SAFETY: producer completion on the sole stream was confirmed
                    // before extracting these private buffers. `into_device_ptrs`
                    // consumed their slice owners. This is the only free attempt.
                    let free = unsafe {
                        if stream.context().has_async_alloc() {
                            result::free_async(ptr, stream.cu_stream())
                        } else {
                            result::free_sync(ptr)
                        }
                    };
                    if let Err(error) = free {
                        let message = format!("BERT allocation free could not be proven: {error}");
                        retirement.free_failure = Some(message.clone());
                        return Err(EncoderError::Driver(message));
                    }
                }
            }
            #[cfg(test)]
            if tests::take_injected_free_wait_failure() {
                return Err(EncoderError::Driver(
                    "injected post-free drain failure".into(),
                ));
            }
            stream
                .synchronize()
                .map_err(|e| EncoderError::Driver(e.to_string()))
        })();
        if let Err(error) = attempt {
            retirement.fault = Some(error.to_string());
            return Err(error);
        }
        let released = std::mem::take(&mut retirement.free_pending);
        retirement.fault = None;
        drop(retirement);
        drop(stream_guard);
        let drained = released.len();
        // Returning leases publishes sibling readiness outside both locks.
        drop(released);
        Ok(drained)
    }

    fn quarantine(&self, storage: RequestStorage, lease: Option<PoolLease>) {
        self.state()
            .quarantined
            .push(Quarantined { storage, lease });
    }

    fn state(&self) -> std::sync::MutexGuard<'_, Retirement> {
        self.0.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn lock_stream(&self) -> std::sync::MutexGuard<'_, ()> {
        self.0
            .stream_op
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

struct RetirementOwner {
    stream: Arc<CudaStream>,
    /// Acquire before `state` for operations that need both locks.
    stream_op: Mutex<()>,
    state: Mutex<Retirement>,
}

impl Drop for RetirementOwner {
    fn drop(&mut self) {
        let retirement = self.state.get_mut().unwrap_or_else(PoisonError::into_inner);
        if !retirement.quarantined.is_empty() || !retirement.free_pending.is_empty() {
            // A last owner cannot certify an unresolved CUDA drain. Keep the
            // allocations, their stream/context, and charges for process lifetime.
            std::mem::forget((Arc::clone(&self.stream), std::mem::take(retirement)));
        }
    }
}

/// Device work the encoder may still hold after a failed or uncommittable
/// submission.
///
/// Release waits on a proven stream drain, not on the fact that an error was
/// reported: the storage may still be running, and the reservoir covering it is not
/// free until the device has reached the stream-ordered free of that storage.
#[derive(Default)]
struct Retirement {
    quarantined: Vec<Quarantined>,
    free_pending: Vec<PendingFree>,
    free_failure: Option<String>,
    closed: bool,
    /// Set when a drain failed; new submissions are refused until one succeeds.
    fault: Option<String>,
}

struct PendingFree {
    /// The iterator consumes a pointer before its free attempt, so an ambiguous
    /// failure cannot cause a double free on retry.
    pointers: std::array::IntoIter<Option<sys::CUdeviceptr>, 12>,
    bytes: u64,
    lease: Option<PoolLease>,
}

/// One quarantined request: its device storage and the charge covering it.
///
/// The charge is absent only on the standalone submission path, which has no shared
/// pool to account to. Whenever a reservation exists, the two stay here together.
struct Quarantined {
    storage: RequestStorage,
    lease: Option<PoolLease>,
}

enum RequestStorage {
    Partial(PartialWorkspace),
    Submission(EncoderSubmission),
}

impl RequestStorage {
    fn device_bytes(&self) -> u64 {
        match self {
            Self::Partial(workspace) => workspace.device_bytes(),
            Self::Submission(submission) => submission.device_bytes(),
        }
    }

    fn into_device_ptrs(self) -> [Option<sys::CUdeviceptr>; 12] {
        match self {
            Self::Partial(workspace) => workspace.into_device_ptrs(),
            Self::Submission(submission) => submission.into_device_ptrs().map(Some),
        }
    }
}

/// Why one request could not be enqueued, and what the encoder still owns.
pub(crate) struct EnqueueFailure {
    error: EncoderError,
    /// Device storage the failed attempt already created. It may still be running,
    /// so its owner must keep it — with the reservation covering it — until a proven
    /// drain. Boxed because a submission owns a whole activation workspace and this
    /// travels as an error.
    storage: Option<Box<RequestStorage>>,
}

impl EnqueueFailure {
    /// A failure before any request buffer was allocated.
    fn refused(error: EncoderError) -> Self {
        Self {
            error,
            storage: None,
        }
    }

    /// A failure after allocating any request buffer.
    fn partial(error: EncoderError, storage: RequestStorage) -> Self {
        Self {
            error,
            storage: Some(Box::new(storage)),
        }
    }

    /// Whether the attempt created device storage that is still owned.
    #[must_use]
    pub(crate) const fn owns_storage(&self) -> bool {
        self.storage.is_some()
    }
}

/// Prepared device state shared by every submission of one encoder.
///
/// A submission outlives any borrow of its encoder, because it is handed to a
/// consumer that may read it long after the submitting call returned. The kernel
/// functions, cuBLAS handle and weights it launches against are therefore shared
/// rather than borrowed, and it keeps them alive for as long as it owns storage.
struct Prepared {
    ops: CudaEncoderOps,
    blas: CudaBlas,
    weights: DeviceWeights,
}

impl Prepared {
    /// Dense projection `weight · input + bias` for `rows` rows.
    ///
    /// The checkpoint stores `weight` row-major as `[output, input]`, which is
    /// column-major `[input, output]`: the projection is therefore a `k = input`
    /// product against the transpose of that view, producing `[output, rows]`
    /// column-major, which is `[rows, output]` row-major.
    fn project(
        &self,
        dense: &DeviceDense,
        input: &CudaSlice<f32>,
        rows: usize,
        output: &mut CudaSlice<f32>,
    ) -> Result<(), EncoderError> {
        let (m, n, k) = (dense.output, rows, dense.input);
        let config = GemmConfig {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: i32::try_from(m).map_err(|_| EncoderError::Driver("width".to_owned()))?,
            n: i32::try_from(n).map_err(|_| EncoderError::Driver("rows".to_owned()))?,
            k: i32::try_from(k).map_err(|_| EncoderError::Driver("inner".to_owned()))?,
            alpha: 1.0,
            lda: i32::try_from(k).map_err(|_| EncoderError::Driver("inner".to_owned()))?,
            ldb: i32::try_from(k).map_err(|_| EncoderError::Driver("inner".to_owned()))?,
            beta: 0.0,
            ldc: i32::try_from(m).map_err(|_| EncoderError::Driver("width".to_owned()))?,
        };
        // Safety: every slice belongs to this encoder's stream and context, and the
        // strides above describe exactly the buffers' element counts.
        unsafe {
            self.blas
                .gemm(config, &dense.weight, input, output)
                .map_err(|error| EncoderError::Driver(error.to_string()))?;
        }
        self.ops.add_row_bias(output, &dense.bias)?;
        Ok(())
    }
}

/// Allocations accumulated before any upload or initialization.
#[derive(Default)]
struct PartialWorkspace {
    tokens: Option<CudaSlice<u32>>,
    types: Option<CudaSlice<u32>>,
    mask: Option<CudaSlice<i32>>,
    floats: [Option<CudaSlice<f32>>; 9],
}

impl PartialWorkspace {
    fn allocate(
        &mut self,
        stream: &Arc<CudaStream>,
        shape: EncoderShape,
    ) -> Result<(), EncoderError> {
        let seq = shape.sequence();
        self.tokens = Some(allocate(stream, seq)?);
        self.types = Some(allocate(stream, seq)?);
        self.mask = Some(allocate(stream, seq)?);
        let hidden = shape.hidden_values();
        for (slot, len) in self.floats.iter_mut().zip([
            hidden,
            hidden,
            hidden,
            hidden,
            hidden,
            hidden,
            shape.intermediate_values(),
            shape.hidden(),
            shape.hidden(),
        ]) {
            *slot = Some(allocate(stream, len)?);
        }
        Ok(())
    }

    fn finish(
        self,
        prepared: Arc<Prepared>,
        shape: EncoderShape,
        layer_norm_eps: f32,
    ) -> EncoderSubmission {
        let allocated =
            |slot: Option<CudaSlice<f32>>| slot.expect("workspace allocation succeeded");
        let [
            hidden,
            query,
            key,
            value,
            context,
            projection,
            intermediate,
            first_row,
            pooled,
        ] = self.floats.map(allocated);
        EncoderSubmission {
            layer_norm_eps,
            prepared,
            shape,
            tokens: self.tokens.expect("workspace allocation succeeded"),
            types: self.types.expect("workspace allocation succeeded"),
            mask: self.mask.expect("workspace allocation succeeded"),
            hidden,
            query,
            key,
            value,
            context,
            projection,
            intermediate,
            first_row,
            pooled,
            completion: None,
            retirement: None,
        }
    }

    fn device_bytes(&self) -> u64 {
        let ids = self.tokens.as_ref().map_or(0, CudaSlice::len)
            + self.types.as_ref().map_or(0, CudaSlice::len)
            + self.mask.as_ref().map_or(0, CudaSlice::len);
        let floats: usize = self.floats.iter().flatten().map(CudaSlice::len).sum();
        // Shape validation bounds the whole allocation, and all buffer elements
        // (token IDs, mask and activations) are 32 bits.
        ((ids + floats) * size_of::<u32>()) as u64
    }

    fn into_device_ptrs(self) -> [Option<sys::CUdeviceptr>; 12] {
        let [
            hidden,
            query,
            key,
            value,
            context,
            projection,
            intermediate,
            first_row,
            pooled,
        ] = self.floats.map(|slot| slot.map(CudaSlice::leak));
        [
            self.tokens.map(CudaSlice::leak),
            self.types.map(CudaSlice::leak),
            self.mask.map(CudaSlice::leak),
            hidden,
            query,
            key,
            value,
            context,
            projection,
            intermediate,
            first_row,
            pooled,
        ]
    }
}

/// One request's device state, owned until the submission is dropped.
pub struct EncoderSubmission {
    layer_norm_eps: f32,
    prepared: Arc<Prepared>,
    shape: EncoderShape,
    tokens: CudaSlice<u32>,
    types: CudaSlice<u32>,
    mask: CudaSlice<i32>,
    hidden: CudaSlice<f32>,
    query: CudaSlice<f32>,
    key: CudaSlice<f32>,
    value: CudaSlice<f32>,
    context: CudaSlice<f32>,
    projection: CudaSlice<f32>,
    intermediate: CudaSlice<f32>,
    first_row: CudaSlice<f32>,
    pooled: CudaSlice<f32>,
    completion: Option<CudaEvent>,
    retirement: Option<EncoderRetirement>,
}

impl EncoderSubmission {
    pub(crate) fn attach_retirement(&mut self, owner: EncoderRetirement) {
        self.retirement = Some(owner);
    }

    pub(crate) fn retire_pooled(mut self, lease: PoolLease) {
        // Move the owner out before handing over the submission, so pending
        // retirement never holds a reference to itself.
        let owner = self
            .retirement
            .take()
            .expect("pooled output has a retirement owner");
        owner.quarantine(RequestStorage::Submission(self), Some(lease));
        let _ = owner.drain();
    }

    /// Transfer exclusive ownership of the workspace pointers after proving
    /// completion. No field remains that can enqueue accesses to the buffers.
    fn into_device_ptrs(self) -> [sys::CUdeviceptr; 12] {
        let Self {
            layer_norm_eps: _,
            prepared: _,
            shape: _,
            completion: _,
            retirement: _,
            tokens,
            types,
            mask,
            hidden,
            query,
            key,
            value,
            context,
            projection,
            intermediate,
            first_row,
            pooled,
        } = self;
        [
            tokens.leak(),
            types.leak(),
            mask.leak(),
            hidden.leak(),
            query.leak(),
            key.leak(),
            value.leak(),
            context.leak(),
            projection.leak(),
            intermediate.leak(),
            first_row.leak(),
            pooled.leak(),
        ]
    }

    /// The concrete shape this submission was launched with.
    #[must_use]
    pub const fn shape(&self) -> EncoderShape {
        self.shape
    }

    /// Bytes this submission actually holds on the device.
    ///
    /// Counted from the buffers that exist rather than from the prediction, so a
    /// device test can prove that the envelope a pool was charged for equals the
    /// storage it covers.
    #[must_use]
    pub fn device_bytes(&self) -> u64 {
        let floats = self.hidden.len()
            + self.query.len()
            + self.key.len()
            + self.value.len()
            + self.context.len()
            + self.projection.len()
            + self.intermediate.len()
            + self.first_row.len()
            + self.pooled.len();
        let ids = self.tokens.len() + self.types.len() + self.mask.len();
        let bytes = floats.checked_mul(size_of::<f32>()).and_then(|bytes| {
            ids.checked_mul(size_of::<u32>())
                .and_then(|ids| bytes.checked_add(ids))
        });
        u64::try_from(bytes.unwrap_or(usize::MAX)).unwrap_or(u64::MAX)
    }

    /// Whether every kernel and copy of this submission has completed.
    ///
    /// # Errors
    /// Returns [`EncoderError::Driver`] for a device fault rather than reporting a
    /// fault as "still running".
    pub fn is_complete(&self) -> Result<bool, EncoderError> {
        let Some(event) = &self.completion else {
            return Ok(false);
        };
        match unsafe { cudarc::driver::result::event::query(event.cu_event()) } {
            Ok(()) => Ok(true),
            Err(error) if error.0 == cudarc::driver::sys::CUresult::CUDA_ERROR_NOT_READY => {
                Ok(false)
            }
            Err(error) => Err(EncoderError::Driver(error.to_string())),
        }
    }

    /// Block until this submission's device work and copies have completed.
    ///
    /// # Errors
    /// Returns [`EncoderError::Driver`] when the device wait fails.
    pub fn synchronize(&self) -> Result<(), EncoderError> {
        match &self.completion {
            Some(event) => event.synchronize(),
            None => self.prepared.ops.stream().synchronize(),
        }
        .map_err(|error| EncoderError::Driver(error.to_string()))
    }

    /// Read this submission's results.
    ///
    /// The caller must have established completion first ([`Self::is_complete`] or
    /// [`Self::synchronize`]); a read that races the device would return storage the
    /// device may still be writing.
    ///
    /// # Errors
    /// Returns [`EncoderError::Driver`] when a copy fails.
    pub fn read(&self) -> Result<EncoderOutput, EncoderError> {
        let stream = self.prepared.ops.stream();
        let hidden = stream
            .clone_dtoh(&self.hidden)
            .map_err(|error| EncoderError::Driver(error.to_string()))?;
        let pooled = stream
            .clone_dtoh(&self.pooled)
            .map_err(|error| EncoderError::Driver(error.to_string()))?;
        Ok(EncoderOutput {
            last_hidden_state: hidden,
            pooled,
        })
    }

    fn initialize(&mut self, request: &EncoderRequest) -> Result<(), EncoderError> {
        let stream = self.prepared.ops.stream();
        let driver = |error: result::DriverError| EncoderError::Driver(error.to_string());
        stream
            .memcpy_htod(&request.token_ids, &mut self.tokens)
            .map_err(driver)?;
        #[cfg(test)]
        if tests::take_injected_upload_failure() {
            return Err(EncoderError::Driver(
                "injected upload failure after token copy".into(),
            ));
        }
        stream
            .memcpy_htod(&request.token_type_ids, &mut self.types)
            .map_err(driver)?;
        stream
            .memcpy_htod(&request.attention_mask, &mut self.mask)
            .map_err(driver)?;
        for buffer in [
            &mut self.hidden,
            &mut self.query,
            &mut self.key,
            &mut self.value,
            &mut self.context,
            &mut self.projection,
            &mut self.intermediate,
            &mut self.first_row,
            &mut self.pooled,
        ] {
            stream.memset_zeros(buffer).map_err(driver)?;
        }
        Ok(())
    }

    /// Enqueue the whole forward pass on this encoder's stream.
    fn run(&mut self) -> Result<(), EncoderError> {
        let prepared = Arc::clone(&self.prepared);
        let shape = self.shape;
        let ops = &prepared.ops;

        ops.embedding_sum(
            &self.tokens,
            &self.types,
            &prepared.weights.word_embeddings,
            &prepared.weights.position_embeddings,
            &prepared.weights.token_type_embeddings,
            shape.hidden(),
            &mut self.hidden,
        )?;
        ops.layer_norm_rows(
            &self.hidden,
            &prepared.weights.embedding_norm.weight,
            &prepared.weights.embedding_norm.bias,
            shape.hidden(),
            self.layer_norm_eps,
            &mut self.query,
        )?;
        std::mem::swap(&mut self.hidden, &mut self.query);

        for layer in &prepared.weights.layers {
            prepared.project(
                &layer.query,
                &self.hidden,
                shape.sequence(),
                &mut self.query,
            )?;
            prepared.project(&layer.key, &self.hidden, shape.sequence(), &mut self.key)?;
            prepared.project(
                &layer.value,
                &self.hidden,
                shape.sequence(),
                &mut self.value,
            )?;
            ops.attention_context(
                &self.query,
                &self.key,
                &self.value,
                &self.mask,
                shape.hidden(),
                shape.heads(),
                &mut self.context,
            )?;
            prepared.project(
                &layer.attention_output,
                &self.context,
                shape.sequence(),
                &mut self.projection,
            )?;
            ops.add_in_place(&mut self.projection, &self.hidden)?;
            ops.layer_norm_rows(
                &self.projection,
                &layer.attention_norm.weight,
                &layer.attention_norm.bias,
                shape.hidden(),
                self.layer_norm_eps,
                &mut self.hidden,
            )?;

            prepared.project(
                &layer.intermediate,
                &self.hidden,
                shape.sequence(),
                &mut self.intermediate,
            )?;
            ops.gelu_erf(&mut self.intermediate)?;
            prepared.project(
                &layer.output,
                &self.intermediate,
                shape.sequence(),
                &mut self.projection,
            )?;
            ops.add_in_place(&mut self.projection, &self.hidden)?;
            ops.layer_norm_rows(
                &self.projection,
                &layer.output_norm.weight,
                &layer.output_norm.bias,
                shape.hidden(),
                self.layer_norm_eps,
                &mut self.hidden,
            )?;
        }

        // The pooler reads the first position only, so copy that row and project it
        // as a single-row input instead of running the head over every position.
        let stream = prepared.ops.stream();
        stream
            .memcpy_dtod(&self.hidden.slice(..shape.hidden()), &mut self.first_row)
            .map_err(|error| EncoderError::Driver(error.to_string()))?;
        prepared.project(
            &prepared.weights.pooler,
            &self.first_row,
            1,
            &mut self.pooled,
        )?;
        ops.tanh_apply(&mut self.pooled)?;
        Ok(())
    }
}

impl fmt::Debug for EncoderSubmission {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncoderSubmission")
            .field("sequence", &self.shape.sequence())
            .field("device_bytes", &self.device_bytes())
            .field("complete", &self.is_complete().unwrap_or(false))
            .finish_non_exhaustive()
    }
}

struct DeviceDense {
    input: usize,
    output: usize,
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

struct DeviceLayerNorm {
    weight: CudaSlice<f32>,
    bias: CudaSlice<f32>,
}

struct DeviceLayer {
    query: DeviceDense,
    key: DeviceDense,
    value: DeviceDense,
    attention_output: DeviceDense,
    attention_norm: DeviceLayerNorm,
    intermediate: DeviceDense,
    output: DeviceDense,
    output_norm: DeviceLayerNorm,
}

struct DeviceWeights {
    word_embeddings: CudaSlice<f32>,
    position_embeddings: CudaSlice<f32>,
    token_type_embeddings: CudaSlice<f32>,
    embedding_norm: DeviceLayerNorm,
    layers: Vec<DeviceLayer>,
    pooler: DeviceDense,
}

fn allocate<T: DeviceRepr>(
    stream: &Arc<CudaStream>,
    len: usize,
) -> Result<CudaSlice<T>, EncoderError> {
    #[cfg(test)]
    if tests::take_injected_allocation_failure() {
        return Err(EncoderError::Driver("injected allocation failure".into()));
    }
    // SAFETY: the request shape checked the full workspace size. Storage is
    // installed in PartialWorkspace before another operation can fail and fully
    // initialized with ordered copies or memset before being passed to a kernel.
    unsafe { stream.alloc(len) }.map_err(|error| EncoderError::Driver(error.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use ribn_foundation::BytePool;

    /// Countdown of submissions whose enqueue is deliberately failed after the
    /// forward pass was already launched.
    ///
    /// Only a device fault or an allocation failure reaches this path in production,
    /// and neither can be scheduled on demand, so the retirement cycle around it is
    /// injected rather than assumed.
    static INJECTED_ENQUEUE_FAILURES: AtomicUsize = AtomicUsize::new(0);

    /// Countdown of drains that are deliberately reported as unprovable.
    static INJECTED_DRAIN_FAILURES: AtomicUsize = AtomicUsize::new(0);
    static INJECTED_FREE_WAIT_FAILURES: AtomicUsize = AtomicUsize::new(0);
    static INJECTED_ALLOCATION_FAILURE_AT: AtomicUsize = AtomicUsize::new(0);
    static INJECTED_UPLOAD_FAILURES: AtomicUsize = AtomicUsize::new(0);

    pub(super) fn take_injected_enqueue_failure() -> bool {
        take(&INJECTED_ENQUEUE_FAILURES)
    }

    pub(super) fn take_injected_drain_failure() -> bool {
        take(&INJECTED_DRAIN_FAILURES)
    }

    pub(super) fn take_injected_free_wait_failure() -> bool {
        take(&INJECTED_FREE_WAIT_FAILURES)
    }

    pub(super) fn take_injected_allocation_failure() -> bool {
        INJECTED_ALLOCATION_FAILURE_AT
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |remaining| {
                remaining.checked_sub(1)
            })
            .is_ok_and(|previous| previous == 1)
    }

    pub(super) fn take_injected_upload_failure() -> bool {
        take(&INJECTED_UPLOAD_FAILURES)
    }

    fn take(counter: &AtomicUsize) -> bool {
        counter
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, |remaining| {
                remaining.checked_sub(1)
            })
            .is_ok()
    }

    fn fixture() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../batch/tests/fixtures/bert-tiny")
    }

    fn encoder() -> CudaBertEncoder {
        CudaBertEncoder::load(fixture(), 0).expect("prepare encoder")
    }

    #[test]
    #[ignore = "requires an idle CUDA GPU; run serially with --test-threads=1"]
    fn concurrent_submission_and_consumer_retirement_share_the_encoder_stream() {
        use crate::EncoderCompletion;
        use ribn_batch::{BatchConfig, BatchRuntime, StepOutcome};
        use std::sync::Barrier;

        const REQUESTS: usize = 8;
        let encoder = encoder();
        let request = EncoderRequest::single_segment(vec![4, 1, 9, 3]);
        let bytes = encoder.request_bytes(request.sequence()).unwrap();
        let pool = BytePool::new(bytes * REQUESTS as u64).shared();
        let mut runtime = BatchRuntime::new(encoder, Arc::clone(&pool), BatchConfig::default())
            .expect("batch runtime");
        let mut outputs = Vec::with_capacity(REQUESTS);
        for _ in 0..REQUESTS {
            runtime.submit(request.clone()).unwrap();
            assert_eq!(
                runtime.step().unwrap(),
                StepOutcome::Executed { results: 1 }
            );
            let EncoderCompletion::Result(output) =
                EncoderCompletion::from_completed(runtime.pop_completed().unwrap())
            else {
                panic!("expected an encoder result");
            };
            outputs.push(output);
        }
        assert_eq!(pool.granted(), bytes * REQUESTS as u64);

        let encoder = runtime.executor();
        let start = Barrier::new(2);
        std::thread::scope(|scope| {
            let start = &start;
            let consumer = scope.spawn(move || {
                start.wait();
                for output in outputs {
                    output.synchronize().expect("wait for the consumer result");
                    drop(output);
                    encoder
                        .drain_retirement()
                        .expect("drain consumer retirement");
                }
            });
            start.wait();
            for _ in 0..REQUESTS {
                let submission = encoder.submit(&request).expect("concurrent submit");
                assert!(submission.completion.is_some());
                submission
                    .synchronize()
                    .expect("wait for the submission event");
                assert!(submission.is_complete().unwrap());
            }
            consumer.join().expect("consumer thread");
        });
        assert!(!encoder.is_faulted());
        assert_eq!(encoder.drain_retirement().expect("idle drain"), 0);
        assert_eq!(pool.granted(), 0);
    }

    #[test]
    #[ignore = "requires an idle CUDA GPU; run serially with --test-threads=1"]
    fn a_failed_post_free_wait_does_not_refund_or_resubmit_frees() {
        let encoder = encoder();
        let request = EncoderRequest::single_segment(vec![4, 1, 9, 3]);
        let bytes = encoder.request_bytes(request.sequence()).unwrap();
        let pool = BytePool::new(bytes).shared();
        let submission = encoder.submit(&request).unwrap();
        encoder.quarantine(submission, Some(pool.reserve(bytes).unwrap()));
        let wait = pool.capacity_wait();
        INJECTED_FREE_WAIT_FAILURES.store(1, Ordering::SeqCst);
        let error = encoder.drain_retirement().unwrap_err();
        assert!(
            error
                .to_string()
                .contains("injected post-free drain failure")
        );
        {
            let retirement = encoder.retirement();
            assert!(retirement.quarantined.is_empty());
            assert_eq!(retirement.free_pending.len(), 1);
            assert_eq!(retirement.free_pending[0].pointers.len(), 0);
        }
        assert_eq!(encoder.quarantined_bytes(), bytes);
        assert_eq!(encoder.quarantined_charge(), bytes);
        assert_eq!(pool.granted(), bytes);
        assert!(!wait.changed());
        assert!(matches!(
            encoder.submit(&request),
            Err(EncoderError::Faulted(_))
        ));
        assert_eq!(encoder.drain_retirement().unwrap(), 1);
        assert!(wait.changed());
        assert_eq!(pool.granted(), 0);
        assert_eq!(encoder.drain_retirement().unwrap(), 0);
    }

    #[test]
    #[ignore = "requires an idle CUDA GPU; run serially with --test-threads=1"]
    fn shutdown_retries_a_post_free_wait_and_keeps_direct_admission_closed() {
        use ribn_batch::{BatchConfig, BatchRuntime, RuntimeError};

        let encoder = encoder();
        let request = EncoderRequest::single_segment(vec![4, 1, 9, 3]);
        let bytes = encoder.request_bytes(request.sequence()).unwrap();
        let pool = BytePool::new(bytes).shared();
        let mut owner =
            BatchRuntime::new(encoder, Arc::clone(&pool), BatchConfig::default()).unwrap();
        owner.submit(request.clone()).unwrap();
        owner.step().unwrap();
        // Abandonment performs one opportunistic drain, then shutdown calls the
        // drain explicitly. Both fail after the same batch of frees was queued.
        INJECTED_FREE_WAIT_FAILURES.store(2, Ordering::SeqCst);
        assert!(owner.shutdown().is_err());
        assert_eq!(pool.granted(), bytes);
        assert!(matches!(
            owner.submit(request.clone()),
            Err(RuntimeError::AdmissionClosed)
        ));
        assert!(matches!(
            owner.executor().submit(&request),
            Err(EncoderError::Closed)
        ));
        owner.shutdown().unwrap();
        owner.shutdown().unwrap();
        assert_eq!(pool.granted(), 0);
        assert!(!pool.is_closed());
        assert!(matches!(
            owner.executor().submit(&request),
            Err(EncoderError::Closed)
        ));
    }

    #[test]
    #[ignore = "requires an idle CUDA GPU; run serially with --test-threads=1"]
    fn dropped_consumer_outputs_hold_the_charge_through_retry_after_shutdown() {
        use crate::EncoderCompletion;
        use ribn_batch::{BatchConfig, BatchRuntime, BlockReason, StepOutcome};

        let request = EncoderRequest::single_segment(vec![4, 1, 9, 3]);
        let peer = encoder();
        let bytes = peer.request_bytes(request.sequence()).unwrap();
        let pool = BytePool::new(bytes).shared();
        let mut peer = BatchRuntime::new(peer, Arc::clone(&pool), BatchConfig::default()).unwrap();
        for convert in [false, true] {
            let mut producer =
                BatchRuntime::new(encoder(), Arc::clone(&pool), BatchConfig::default()).unwrap();
            assert_ne!(
                producer.executor().stream().cu_stream(),
                peer.executor().stream().cu_stream()
            );
            let retirement = producer.executor().retirement_handle();
            producer.submit(request.clone()).unwrap();
            assert_eq!(
                producer.step().unwrap(),
                StepOutcome::Executed { results: 1 }
            );
            let completion = producer.pop_completed().unwrap();
            producer.shutdown().unwrap();
            drop(producer);
            assert_eq!(retirement.drain().unwrap(), 0);
            let wait = pool.capacity_wait();
            INJECTED_FREE_WAIT_FAILURES.store(1, Ordering::SeqCst);
            if convert {
                let EncoderCompletion::Result(result) =
                    EncoderCompletion::from_completed(completion)
                else {
                    panic!("expected output");
                };
                result.synchronize().unwrap();
                assert_eq!(result.read().unwrap().pooled.len(), 12);
                drop(result);
            } else {
                // Discard the generic completion directly, without reading it.
                drop(completion);
            }
            assert_eq!(pool.granted(), bytes);
            assert!(!wait.changed());
            {
                let state = retirement.state();
                assert_eq!(state.free_pending.len(), 1);
                assert!(state.free_pending[0].pointers.as_slice().is_empty());
            }
            peer.submit(request.clone()).unwrap();
            assert!(matches!(
                peer.step().unwrap(),
                StepOutcome::Blocked(BlockReason::Pool { .. })
            ));
            assert_eq!(retirement.drain().unwrap(), 1);
            assert!(wait.changed());
            assert_eq!(pool.granted(), 0);
            assert_eq!(peer.step().unwrap(), StepOutcome::Executed { results: 1 });
            drop(peer.pop_completed().unwrap());
            assert_eq!(pool.granted(), 0);
        }
    }

    #[test]
    #[ignore = "requires an idle CUDA GPU; run serially with --test-threads=1"]
    fn failed_workspace_construction_retires_every_acquired_buffer() {
        use ribn_batch::{BatchConfig, BatchRuntime, BlockReason, RuntimeError, StepOutcome};

        let request = EncoderRequest::single_segment(vec![4, 1, 9, 3]);
        let owner = encoder();
        let bytes = owner.request_bytes(request.sequence()).unwrap();
        let pool = BytePool::new(bytes).shared();
        let mut owner =
            BatchRuntime::new(owner, Arc::clone(&pool), BatchConfig::default()).unwrap();
        let mut peer =
            BatchRuntime::new(encoder(), Arc::clone(&pool), BatchConfig::default()).unwrap();
        assert_ne!(
            owner.executor().stream().cu_stream(),
            peer.executor().stream().cu_stream()
        );

        let id = owner.submit(request.clone()).unwrap();
        INJECTED_ALLOCATION_FAILURE_AT.store(1, Ordering::SeqCst);
        assert!(
            matches!(owner.step(), Err(RuntimeError::Executor { requests, .. }) if requests == [id])
        );
        assert_eq!(pool.granted(), 0);
        assert_eq!(owner.executor().quarantined_requests(), 0);

        for (failed_upload, actual_bytes) in [(false, 48), (true, bytes)] {
            let mut owner =
                BatchRuntime::new(encoder(), Arc::clone(&pool), BatchConfig::default()).unwrap();
            assert_ne!(
                owner.executor().stream().cu_stream(),
                peer.executor().stream().cu_stream()
            );
            let id = owner.submit(request.clone()).unwrap();
            let wait = pool.capacity_wait();
            if failed_upload {
                INJECTED_UPLOAD_FAILURES.store(1, Ordering::SeqCst);
                INJECTED_FREE_WAIT_FAILURES.store(1, Ordering::SeqCst);
            } else {
                // Tokens, types and mask were allocated; the fourth allocation fails.
                INJECTED_ALLOCATION_FAILURE_AT.store(4, Ordering::SeqCst);
                INJECTED_DRAIN_FAILURES.store(1, Ordering::SeqCst);
            }
            assert!(
                matches!(owner.step(), Err(RuntimeError::Uncertain { requests, .. }) if requests == [id])
            );
            assert!(owner.is_faulted());
            assert!(matches!(
                owner.submit(request.clone()),
                Err(RuntimeError::Faulted)
            ));
            assert!(owner.pop_completed().is_none());
            assert!(owner.executor().is_faulted());
            assert_eq!(owner.executor().quarantined_requests(), 1);
            assert_eq!(owner.executor().quarantined_bytes(), actual_bytes);
            assert_eq!(owner.executor().quarantined_charge(), bytes);
            assert_eq!(pool.granted(), bytes);
            assert!(!wait.changed());
            peer.submit(request.clone()).unwrap();
            assert!(matches!(
                peer.step().unwrap(),
                StepOutcome::Blocked(BlockReason::Pool { .. })
            ));
            assert_eq!(owner.executor().drain_retirement().unwrap(), 1);
            assert!(wait.changed());
            assert!(!owner.executor().is_faulted());
            assert_eq!(peer.step().unwrap(), StepOutcome::Executed { results: 1 });
            drop(peer.pop_completed().unwrap());
            assert_eq!(pool.granted(), 0);
        }
    }

    /// A quarantine that cannot be released must keep the charge covering it, refuse
    /// new work, and return to service once a drain proves completion.
    #[test]
    #[ignore = "requires an idle CUDA GPU; run serially with --test-threads=1"]
    fn an_unprovable_drain_keeps_the_charge_and_refuses_new_work() {
        let encoder = encoder();
        let request = EncoderRequest::single_segment(vec![4, 1, 9, 3]);
        let envelope = encoder.request_bytes(request.sequence()).expect("envelope");
        let pool = BytePool::new(envelope).shared();
        let lease = pool.reserve(envelope).expect("reservation");

        // The forward pass runs, then the submission fails and the drain that would
        // release it cannot be proven.
        INJECTED_ENQUEUE_FAILURES.store(1, Ordering::SeqCst);
        INJECTED_DRAIN_FAILURES.store(1, Ordering::SeqCst);
        let failure = encoder
            .enqueue(&request)
            .expect_err("injected post-enqueue failure");
        assert!(failure.owns_storage());
        let error = encoder.retire_failure(failure, Some(lease));
        assert!(matches!(error, EncoderError::Driver(_)));

        assert_eq!(encoder.quarantined_requests(), 1);
        assert_eq!(encoder.quarantined_bytes(), envelope);
        assert_eq!(
            encoder.quarantined_charge(),
            envelope,
            "the charge covering quarantined storage must stay with it"
        );
        assert_eq!(
            pool.granted(),
            envelope,
            "a rejected work submission must not free bytes the device still covers"
        );
        assert!(encoder.is_faulted());
        assert!(
            matches!(encoder.submit(&request), Err(EncoderError::Faulted(_))),
            "a faulted encoder refuses new work"
        );
        assert!(
            encoder.drain_retirement().is_ok(),
            "the injected drain failure was spent, so the device can be proven complete"
        );

        assert_eq!(encoder.quarantined_requests(), 0);
        assert_eq!(encoder.quarantined_charge(), 0);
        assert_eq!(pool.granted(), 0, "a proven drain releases the charge");
        assert!(!encoder.is_faulted());
        assert_eq!(encoder.drain_retirement().expect("idle drain"), 0);
        assert!(
            encoder.submit(&request).is_ok(),
            "the encoder is usable again"
        );
    }
}
