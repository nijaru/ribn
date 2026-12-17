//! Per-history index maintenance and per-query causal selection.
use super::{Blocks, GROUPS, PackedWeights, error, projection::Projection, tensor};
use cudarc::driver::{CudaFunction, CudaSlice, CudaView, LaunchConfig, PushKernelArg};
use ribn_core::Result;

pub(super) const LIMIT: usize = 2112;
const DIM: usize = 128;
const TOP: usize = 512;
const _: () = assert!(LIMIT / 4 <= 1024 && TOP * 4 == super::super::DENSE_CONTEXT);

pub(super) struct IndexState {
    pub(super) pool: CudaSlice<u8>,
    pub(super) tail: CudaSlice<f32>,
}

impl IndexState {
    pub(super) const BYTES: usize = LIMIT / 4 * DIM + DIM * size_of::<f32>();

    pub(super) fn new(blocks: &Blocks<'_>) -> Result<Self> {
        Ok(Self {
            pool: blocks.stream.alloc_zeros(LIMIT / 4 * DIM).map_err(error)?,
            tail: blocks.stream.alloc_zeros(DIM).map_err(error)?,
        })
    }
}

pub(super) struct Index<'a> {
    key: Projection,
    pub(super) query: Projection,
    k_norm: CudaView<'a, u8>,
    q_norm: CudaView<'a, u8>,
    pub(super) selected: CudaSlice<i32>,
}

pub(super) struct Sparse<'a> {
    pub(super) indices: Vec<Index<'a>>,
    short: CudaFunction,
    append: CudaFunction,
    prepare: CudaFunction,
    select: CudaFunction,
    pub(super) attend: CudaFunction,
    pub(super) prefill: CudaFunction,
}

impl<'a> Sparse<'a> {
    // A prefill needs all rankings at once. Decode lanes reuse row zero.
    pub(super) fn bytes(rows: usize) -> usize {
        GROUPS * (Projection::bytes(DIM, rows) + Projection::bytes(4 * DIM, rows) + rows * TOP * 4)
    }

    pub(super) fn new(weights: &'a PackedWeights, blocks: &Blocks<'_>) -> Result<Self> {
        let mut indices = Vec::with_capacity(GROUPS);
        for group in 0..GROUPS {
            let get = |name, bytes| tensor(weights, 4 * group + 3, name, bytes);
            indices.push(Index {
                key: Projection::new(blocks, &get("indexer.k_proj.weight", DIM * 2048 * 2)?, DIM)?,
                query: Projection::new(
                    blocks,
                    &get("indexer.q_proj.weight", 4 * DIM * 2048 * 2)?,
                    4 * DIM,
                )?,
                k_norm: get("indexer.k_norm.weight", DIM * 4)?,
                q_norm: get("indexer.q_norm.weight", DIM * 4)?,
                selected: blocks
                    .stream
                    .alloc_zeros(blocks.rows * TOP)
                    .map_err(error)?,
            });
        }
        let get = |name| blocks.moe.module().load_function(name).map_err(error);
        Ok(Self {
            indices,
            short: get("q4_int8_project")?,
            append: get("q4_index_append")?,
            prepare: get("q4_index_query")?,
            select: get("q4_index_select")?,
            prefill: get("q4_sparse_prefill")?,
            attend: get("q4_attention_sparse")?,
        })
    }

    pub(super) fn project<const N: usize>(
        &mut self,
        group: usize,
        input: &CudaView<'_, u16>,
        workspace: &mut CudaSlice<u8>,
        sparse: bool,
    ) -> Result<()> {
        let index = &mut self.indices[group];
        index.key.project::<N>(input, &self.short, workspace)?;
        if sparse {
            index.query.project::<N>(input, &self.short, workspace)?;
        }
        Ok(())
    }

    pub(super) fn append(
        &mut self,
        group: usize,
        state: &mut IndexState,
        start: i32,
        rows: i32,
        lane: usize,
    ) -> Result<()> {
        let index = &mut self.indices[group];
        let stream = index.key.output.stream();
        let grid = |blocks, threads| LaunchConfig {
            grid_dim: (blocks, 1, 1),
            block_dim: (threads, 1, 1),
            shared_mem_bytes: 0,
        };
        let count = start + rows;
        // SAFETY: the group validated the entire suffix before lookup. One
        // warp owns the private tail and writes only newly completed blocks.
        // Each sparse query ranks only its own complete blocks, even
        // though the append already materialized the entire suffix.
        unsafe {
            stream
                .launch_builder(&self.append)
                .arg(&index.key.output.slice(lane * rows as usize * DIM..))
                .arg(&index.k_norm)
                .arg(&start)
                .arg(&rows)
                .arg(&mut state.tail)
                .arg(&mut state.pool)
                .launch(grid(1, 32))
                .map_err(error)?;
            if count as usize > super::super::DENSE_CONTEXT {
                let skip = (i32::try_from(super::super::DENSE_CONTEXT).unwrap() - start).max(0);
                let active = u32::try_from(rows - skip).unwrap();
                let mut q = index
                    .query
                    .output
                    .slice_mut((lane + skip as usize) * 4 * DIM..);
                stream
                    .launch_builder(&self.prepare)
                    .arg(&mut q)
                    .arg(&index.q_norm)
                    .arg(&(start + skip))
                    .launch(grid(4 * active, 128))
                    .map_err(error)?;
                stream
                    .launch_builder(&self.select)
                    .arg(&mut q)
                    .arg(&state.pool)
                    .arg(&(start + skip))
                    .arg(&rows)
                    .arg(&mut index.selected)
                    .launch(grid(active, 512))
                    .map_err(error)?;
            }
        }
        Ok(())
    }
}
