//! Single-table second shard of a two-part GGUF v3 archive, not a general GGUF loader.
/// GGML nonlinear codebook shared by `IQ4_NL` and `IQ4_XS`.
pub const IQ4_LEVELS: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

use super::{File, HostTable, Path, Read, Result, RibnError, RowSource};
use crate::dtype::fp16_to_f32;

pub(super) struct Shard {
    base: usize,
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: std::sync::Mutex<File>,
}

impl Shard {
    pub(super) fn read(&self, offset: usize, dst: &mut [u8]) -> Result<()> {
        let position = (self.base + offset) as u64;
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(dst, position)?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Seek, SeekFrom};
            let mut file = self
                .file
                .lock()
                .map_err(|_| RibnError::Execution("GGUF file lock poisoned".into()))?;
            file.seek(SeekFrom::Start(position))?;
            file.read_exact(dst)?;
        }
        Ok(())
    }
}

impl HostTable {
    /// Open the canonical split-only second directory, with expectations supplied
    /// by the model owner. No sizes or allocation counts come from the file.
    pub fn open_iq4_nl_shard(
        path: &Path,
        name: &str,
        [rows, cols]: [usize; 2],
        total_tensors: i32,
    ) -> Result<Self> {
        Self::from_iq4_nl_file(File::open(path)?, name, [rows, cols], total_tensors)
    }

    /// Bind an already opened shard, retaining the file verified by the loader.
    pub fn from_iq4_nl_file(
        mut file: File,
        name: &str,
        [rows, cols]: [usize; 2],
        total_tensors: i32,
    ) -> Result<Self> {
        use std::io::Seek;
        if !(1..=64).contains(&name.len())
            || total_tensors < 2
            || rows == 0
            || cols == 0
            || !cols.is_multiple_of(32)
        {
            return Err(RibnError::InvalidArgument(
                "invalid IQ4_NL matrix or split".into(),
            ));
        }
        let row_bytes = (cols / 32) * 18;
        // Match the exact little-endian directory, including field types, GGML
        // dimension order, type 20 and zero tensor-relative offset.
        let mut directory = b"GGUF".to_vec();
        directory.extend(3u32.to_le_bytes());
        directory.extend(1u64.to_le_bytes());
        directory.extend(3u64.to_le_bytes());
        for (key, value) in [("split.no", 1u16), ("split.count", 2)] {
            directory.extend((key.len() as u64).to_le_bytes());
            directory.extend(key.as_bytes());
            directory.extend(2u32.to_le_bytes());
            directory.extend(value.to_le_bytes());
        }
        directory.extend(19u64.to_le_bytes());
        directory.extend(b"split.tensors.count");
        directory.extend(5u32.to_le_bytes());
        directory.extend(total_tensors.to_le_bytes());
        directory.extend((name.len() as u64).to_le_bytes());
        directory.extend(name.as_bytes());
        directory.extend(2u32.to_le_bytes());
        directory.extend((cols as u64).to_le_bytes());
        directory.extend((rows as u64).to_le_bytes());
        directory.extend(20u32.to_le_bytes());
        directory.extend(0u64.to_le_bytes());
        let base = directory.len().next_multiple_of(32);
        let size = rows
            .checked_mul(row_bytes)
            .and_then(|n| base.checked_add(n))
            .ok_or_else(|| RibnError::TensorFormat("IQ4_NL shard size overflow".into()))?;
        file.rewind()?;
        let mut actual = vec![0; directory.len()];
        file.read_exact(&mut actual)?;
        if actual != directory || file.metadata()?.len() != size as u64 {
            return Err(RibnError::TensorFormat(
                "unexpected IQ4_NL directory or payload length".into(),
            ));
        }
        Ok(Self {
            name: name.into(),
            rows,
            row_bytes,
            source: RowSource::Iq4Nl(
                Shard {
                    base,
                    #[cfg(unix)]
                    file,
                    #[cfg(not(unix))]
                    file: std::sync::Mutex::new(file),
                }
                .into(),
            ),
        })
    }

    /// Decode one row using caller-owned packed scratch. Reject malformed
    /// scales before overwriting any output values.
    pub fn read_iq4_nl(&self, row: usize, packed: &mut [u8], dst: &mut [f32]) -> Result<()> {
        if !matches!(self.source, RowSource::Iq4Nl(_)) || dst.len() != self.row_bytes / 18 * 32 {
            return Err(RibnError::InvalidArgument(
                "expected an IQ4_NL row and exact output width".into(),
            ));
        }
        self.read_row(row, packed)?;
        let blocks = packed.as_chunks::<18>().0.iter();
        if blocks.clone().any(|b| b[1] & 0x7c == 0x7c) {
            return Err(RibnError::TensorFormat("non-finite IQ4_NL scale".into()));
        }
        for (block, out) in blocks.zip(dst.as_chunks_mut::<32>().0) {
            let scale = fp16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            for (i, &q) in block[2..].iter().enumerate() {
                out[i] = scale * f32::from(IQ4_LEVELS[usize::from(q & 15)]);
                out[i + 16] = scale * f32::from(IQ4_LEVELS[usize::from(q >> 4)]);
            }
        }
        Ok(())
    }
}
