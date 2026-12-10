//! Persistent on-disk cubin cache for `cutile-rs` compiled kernels.
//!
//! Entries are keyed by a deterministic SHA-256 content hash of
//! `(kernel_name, sm_arch, cuda_version, dtype_tag, source_hash)` and stored as
//! `magic + key digest + payload length + payload checksum + cubin payload` files. Writes go
//! through an atomic temp-file + rename so a crashed process can never leave a half-written
//! cubin behind, and every read re-validates the integrity header, rejecting corrupt entries
//! instead of loading them onto the device.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use ribn_core::{Result, RibnError};

/// File magic prefix: `RIBNCUB\x01`.
const CACHE_MAGIC: [u8; 8] = *b"RIBNCUB\x01";
/// Integrity header size: magic (8) + key digest (32) + payload length (8) + checksum (32).
const HEADER_LEN: usize = 80;
/// SHA-256 digest width in bytes.
const DIGEST_LEN: usize = 32;

const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

/// Deterministic cache key for one compiled cubin variant.
///
/// Every field participates in the content hash, so recompiling the same kernel for a different
/// `sm_arch`, CUDA toolkit version, dtype tag, or kernel source revision produces a distinct
/// on-disk entry (key isolation).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CubinKey {
    pub kernel_name: String,
    pub sm_arch: u32,
    pub cuda_version: String,
    pub dtype_tag: String,
    pub source_hash: u64,
}

impl CubinKey {
    /// Build a cache key from the five hash components.
    #[must_use]
    pub fn new(
        kernel_name: impl Into<String>,
        sm_arch: u32,
        cuda_version: impl Into<String>,
        dtype_tag: impl Into<String>,
        source_hash: u64,
    ) -> Self {
        Self {
            kernel_name: kernel_name.into(),
            sm_arch,
            cuda_version: cuda_version.into(),
            dtype_tag: dtype_tag.into(),
            source_hash,
        }
    }

    /// Canonical byte encoding of the key components (length-prefixed, little-endian).
    #[must_use]
    pub fn canonical_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        push_str_field(&mut out, &self.kernel_name);
        out.extend_from_slice(&self.sm_arch.to_le_bytes());
        push_str_field(&mut out, &self.cuda_version);
        push_str_field(&mut out, &self.dtype_tag);
        out.extend_from_slice(&self.source_hash.to_le_bytes());
        out
    }

    /// SHA-256 content digest of the canonical key bytes.
    #[must_use]
    pub fn digest(&self) -> [u8; DIGEST_LEN] {
        sha256(&self.canonical_bytes())
    }

    /// Hex-encoded digest, used as the on-disk file stem.
    #[must_use]
    pub fn filename_stem(&self) -> String {
        hex_encode(&self.digest())
    }
}

/// Lookup/store/eviction/corruption counters for a [`CubinCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CubinCacheMetrics {
    pub hits: u64,
    pub misses: u64,
    pub stores: u64,
    pub evictions: u64,
    pub corrupt_rejections: u64,
}

/// Persistent on-disk cubin cache over a directory of `magic + checksum + payload` files.
#[derive(Debug)]
pub struct CubinCache {
    dir: PathBuf,
    max_entries: usize,
    metrics: Mutex<CubinCacheMetrics>,
}

/// Process-wide counter keeping concurrent atomic-write temp filenames distinct.
static WRITE_COUNTER: AtomicU64 = AtomicU64::new(0);

impl CubinCache {
    /// Open (creating if needed) the cache directory, enforcing `max_entries` on every store.
    ///
    /// # Errors
    /// Propagates directory-creation failures and rejects `max_entries == 0`.
    pub fn new(dir: impl Into<PathBuf>, max_entries: usize) -> Result<Self> {
        if max_entries == 0 {
            return Err(RibnError::InvalidConfig(
                "CubinCache max_entries must be > 0".into(),
            ));
        }
        let dir = dir.into();
        fs::create_dir_all(&dir)?;
        Ok(Self {
            dir,
            max_entries,
            metrics: Mutex::new(CubinCacheMetrics::default()),
        })
    }

    /// Cache root directory.
    #[must_use]
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Current lookup/store/eviction metrics snapshot.
    #[must_use]
    pub fn metrics(&self) -> CubinCacheMetrics {
        *self
            .metrics
            .lock()
            .expect("cubin cache metrics mutex poisoned")
    }

    /// Number of cubin entries currently on disk.
    ///
    /// # Errors
    /// Propagates directory-read failures.
    pub fn entry_count(&self) -> Result<usize> {
        Ok(fs::read_dir(&self.dir)?.filter_map(io::Result::ok).count())
    }

    /// Look up a cached cubin by key.
    ///
    /// Returns `Ok(None)` on a miss. A file that exists but fails integrity validation (bad
    /// magic, mismatched key digest, truncated payload, or checksum mismatch) is rejected with
    /// an error and counted as a corrupt rejection; it is never handed back as a cubin.
    ///
    /// # Errors
    /// Propagates I/O failures other than a missing entry and rejects corrupt entries.
    pub fn get(&self, key: &CubinKey) -> Result<Option<Vec<u8>>> {
        let path = self.path_for(key);
        let raw = match fs::read(&path) {
            Ok(raw) => raw,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                self.record(|m| m.misses += 1);
                return Ok(None);
            }
            Err(err) => return Err(err.into()),
        };
        let payload = validate_entry(&raw, key).map_err(|reason| {
            self.record(|m| m.corrupt_rejections += 1);
            RibnError::Execution(format!(
                "corrupt cubin cache entry at {}: {reason}",
                path.display()
            ))
        })?;
        self.record(|m| m.hits += 1);
        Ok(Some(payload.to_vec()))
    }

    /// Atomically store a cubin under `key`, evicting oldest entries past `max_entries`.
    ///
    /// # Errors
    /// Propagates temp-write, rename, and eviction failures. A failed write never leaves a
    /// partial entry at the final path (temp file is removed).
    pub fn put(&self, key: &CubinKey, cubin: &[u8]) -> Result<()> {
        let path = self.path_for(key);
        let temp = self.temp_path_for(key);
        let mut file = Vec::with_capacity(HEADER_LEN + cubin.len());
        file.extend_from_slice(&CACHE_MAGIC);
        file.extend_from_slice(&key.digest());
        file.extend_from_slice(&(cubin.len() as u64).to_le_bytes());
        file.extend_from_slice(&sha256(cubin));
        file.extend_from_slice(cubin);

        fs::write(&temp, &file).inspect_err(|_| {
            let _ = fs::remove_file(&temp);
        })?;
        if let Err(err) = fs::rename(&temp, &path) {
            let _ = fs::remove_file(&temp);
            return Err(err.into());
        }
        self.record(|m| m.stores += 1);
        self.evict_oldest()?;
        Ok(())
    }

    fn path_for(&self, key: &CubinKey) -> PathBuf {
        self.dir.join(format!("{}.cubin", key.filename_stem()))
    }

    fn temp_path_for(&self, key: &CubinKey) -> PathBuf {
        let seq = WRITE_COUNTER.fetch_add(1, Ordering::Relaxed);
        self.dir.join(format!(
            ".tmp-{}-{}-{}.cubin",
            std::process::id(),
            seq,
            key.filename_stem()
        ))
    }

    fn record(&self, f: impl FnOnce(&mut CubinCacheMetrics)) {
        f(&mut self
            .metrics
            .lock()
            .expect("cubin cache metrics mutex poisoned"));
    }

    /// Evict least-recently-modified entries until the directory fits `max_entries`.
    fn evict_oldest(&self) -> Result<()> {
        let mut entries: Vec<(std::time::SystemTime, PathBuf)> = fs::read_dir(&self.dir)?
            .filter_map(io::Result::ok)
            .map(|entry| {
                let modified = entry
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::UNIX_EPOCH);
                (modified, entry.path())
            })
            .collect();
        entries.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let excess = entries.len().saturating_sub(self.max_entries);
        let mut evicted = 0u64;
        for (_, path) in entries.into_iter().take(excess) {
            fs::remove_file(&path)?;
            evicted += 1;
        }
        if evicted > 0 {
            self.record(|m| m.evictions += evicted);
        }
        Ok(())
    }
}

/// Validate the integrity header and return the cubin payload.
fn validate_entry<'a>(raw: &'a [u8], key: &CubinKey) -> std::result::Result<&'a [u8], String> {
    if raw.len() < HEADER_LEN {
        return Err(format!(
            "truncated entry ({} bytes < {HEADER_LEN}-byte header)",
            raw.len()
        ));
    }
    if raw[..8] != CACHE_MAGIC {
        return Err("bad magic prefix".into());
    }
    let stored_digest = &raw[8..8 + DIGEST_LEN];
    if stored_digest != key.digest() {
        return Err("key digest mismatch (entry does not belong to this key)".into());
    }
    let payload_len = u64::from_le_bytes(
        raw[40..48]
            .try_into()
            .expect("payload length slice is 8 bytes"),
    );
    let stored_checksum = &raw[48..80];
    if raw.len()
        != HEADER_LEN
            + usize::try_from(payload_len)
                .map_err(|_| format!("payload length {payload_len} does not fit usize"))?
    {
        return Err(format!(
            "payload length {payload_len} disagrees with file size {}",
            raw.len() - HEADER_LEN
        ));
    }
    let payload = &raw[HEADER_LEN..];
    if sha256(payload) != stored_checksum {
        return Err("payload checksum mismatch".into());
    }
    Ok(payload)
}

fn push_str_field(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u32).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn hex_encode(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        out.push(char::from(HEX_DIGITS[usize::from(byte >> 4)]));
        out.push(char::from(HEX_DIGITS[usize::from(byte & 0x0f)]));
    }
    out
}

/// Minimal self-contained SHA-256 (FIPS 180-4) used for cache keys and entry checksums.
///
/// Kept in-crate to preserve the zero-dependency, zero-CUDA-SDK build of `ribn-cuda`.
#[allow(clippy::too_many_lines)] // SHA-256 round constants dominate the line count
fn sha256(data: &[u8]) -> [u8; DIGEST_LEN] {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    let mut state: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    // Pad: 0x80, zero fill to 56 mod 64, then 64-bit big-endian bit length.
    let bit_len = u64::try_from(data.len())
        .ok()
        .and_then(|len| len.checked_mul(8))
        .expect("message length fits u64 bit count");
    let mut msg = Vec::with_capacity(data.len() + 72);
    msg.extend_from_slice(data);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    let mut words = [0u32; 64];
    for block in msg.chunks(64) {
        for (i, chunk) in block.chunks(4).enumerate() {
            words[i] = u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        for i in 16..64 {
            let sigma0 = words[i - 15].rotate_right(7)
                ^ words[i - 15].rotate_right(18)
                ^ (words[i - 15] >> 3);
            let sigma1 = words[i - 2].rotate_right(17)
                ^ words[i - 2].rotate_right(19)
                ^ (words[i - 2] >> 10);
            words[i] = words[i - 16]
                .wrapping_add(sigma0)
                .wrapping_add(words[i - 7])
                .wrapping_add(sigma1);
        }

        let [
            mut va,
            mut vb,
            mut vc,
            mut vd,
            mut ve,
            mut vf,
            mut vg,
            mut vh,
        ] = state;
        for i in 0..64 {
            let big_sigma1 = ve.rotate_right(6) ^ ve.rotate_right(11) ^ ve.rotate_right(25);
            let ch = (ve & vf) ^ ((!ve) & vg);
            let t1 = vh
                .wrapping_add(big_sigma1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(words[i]);
            let big_sigma0 = va.rotate_right(2) ^ va.rotate_right(13) ^ va.rotate_right(22);
            let maj = (va & vb) ^ (va & vc) ^ (vb & vc);
            let t2 = big_sigma0.wrapping_add(maj);
            vh = vg;
            vg = vf;
            vf = ve;
            ve = vd.wrapping_add(t1);
            vd = vc;
            vc = vb;
            vb = va;
            va = t1.wrapping_add(t2);
        }
        state[0] = state[0].wrapping_add(va);
        state[1] = state[1].wrapping_add(vb);
        state[2] = state[2].wrapping_add(vc);
        state[3] = state[3].wrapping_add(vd);
        state[4] = state[4].wrapping_add(ve);
        state[5] = state[5].wrapping_add(vf);
        state[6] = state[6].wrapping_add(vg);
        state[7] = state[7].wrapping_add(vh);
    }

    let mut out = [0u8; DIGEST_LEN];
    for (i, word) in state.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known_vectors() {
        assert_eq!(
            hex_encode(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_encode(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_encode(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn cubin_key_digest_is_deterministic_and_field_sensitive() {
        let a = CubinKey::new("ribn_rms_norm", 80, "13.3", "bf16", 7);
        let b = CubinKey::new("ribn_rms_norm", 80, "13.3", "bf16", 7);
        let c = CubinKey::new("ribn_rms_norm", 86, "13.3", "bf16", 7);
        assert_eq!(a.digest(), b.digest());
        assert_ne!(a.digest(), c.digest());
    }
}
