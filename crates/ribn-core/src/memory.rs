//! Uniform physical pages with fence-gated deferred reclamation.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::error::{Result, RibnError};

/// Standard uniform physical page size: 64 KiB.
pub const PAGE_SIZE_64K: usize = 65_536;
/// Standard uniform physical page size: 128 KiB.
pub const PAGE_SIZE_128K: usize = 131_072;

/// Physical page identifier within a [`PageArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PageId(pub u32);

/// Identifier for a contiguous device or unified-memory region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MemoryRegionId(pub u32);

/// Monotonic hardware completion fence identifier returned by `ModelRunner::execute_step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FenceId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageState {
    Free,
    Live,
    Pending,
}

/// Manages uniform `64 KiB` or `128 KiB` physical pages over a single contiguous registered region.
///
/// Freed pages enter `pending_free` tagged with the step's [`FenceId`] and only return to
/// free pool when [`PageArena::retire_fence`] advances past that fence. This guarantees no
/// in-flight device reader or async overlap step can observe recycled pages.
#[derive(Debug)]
pub struct PageArena {
    pub region_id: MemoryRegionId,
    pub page_size_bytes: usize,
    pub total_pages: u32,
    /// Disjoint, maximally coalesced half-open ranges keyed by first page.
    free_runs: BTreeMap<u32, u32>,
    free_count: usize,
    pending_free: VecDeque<(FenceId, Vec<PageId>)>,
    pending_free_count: usize,
    retired_fence: FenceId,
    /// Only Free pages may be allocated; Pending pages retain device ownership.
    page_states: Vec<PageState>,
}

impl PageArena {
    /// Create a new [`PageArena`] over a contiguous registered region.
    ///
    /// `page_size_bytes` must be [`PAGE_SIZE_64K`] (`65_536`) or [`PAGE_SIZE_128K`] (`131_072`).
    pub fn new(
        region_id: MemoryRegionId,
        page_size_bytes: usize,
        total_pages: u32,
    ) -> Result<Self> {
        if page_size_bytes != PAGE_SIZE_64K && page_size_bytes != PAGE_SIZE_128K {
            return Err(RibnError::InvalidConfig(format!(
                "PageArena page_size_bytes must be {PAGE_SIZE_64K} or {PAGE_SIZE_128K}, got {page_size_bytes}"
            )));
        }
        if total_pages == 0 {
            return Err(RibnError::InvalidConfig(
                "PageArena total_pages must be > 0".into(),
            ));
        }
        let page_states = vec![PageState::Free; total_pages as usize];
        Ok(Self {
            region_id,
            page_size_bytes,
            total_pages,
            free_runs: BTreeMap::from([(0, total_pages)]),
            free_count: total_pages as usize,
            pending_free: VecDeque::new(),
            pending_free_count: 0,
            retired_fence: FenceId(0),
            page_states,
        })
    }

    /// Create a [`PageArena`] sized from a byte budget, carving out `total_bytes / page_size_bytes`
    /// uniform pages.
    pub fn from_bytes(
        region_id: MemoryRegionId,
        page_size_bytes: usize,
        total_bytes: usize,
    ) -> Result<Self> {
        if page_size_bytes != PAGE_SIZE_64K && page_size_bytes != PAGE_SIZE_128K {
            return Err(RibnError::InvalidConfig(format!(
                "invalid PageArena page size {page_size_bytes}"
            )));
        }
        let pages = total_bytes / page_size_bytes;
        let total_pages = u32::try_from(pages).map_err(|_| {
            RibnError::InvalidConfig(format!("page count {pages} exceeds u32::MAX"))
        })?;
        Self::new(region_id, page_size_bytes, total_pages)
    }

    /// Total arena byte capacity (`total_pages * page_size_bytes`).
    #[must_use]
    pub const fn total_bytes(&self) -> usize {
        (self.total_pages as usize) * self.page_size_bytes
    }

    /// Byte offset of `page` inside the contiguous registered region.
    pub fn page_byte_offset(&self, page: PageId) -> Result<usize> {
        if page.0 >= self.total_pages {
            return Err(RibnError::InvalidArgument(format!(
                "PageId({}) out of range (total_pages={})",
                page.0, self.total_pages
            )));
        }
        Ok((page.0 as usize) * self.page_size_bytes)
    }

    /// Number of immediately allocatable pages.
    #[must_use]
    pub fn free_pages(&self) -> usize {
        self.free_count
    }

    /// Number of pages awaiting hardware fence retirement.
    #[must_use]
    pub const fn pending_free_pages(&self) -> usize {
        self.pending_free_count
    }

    /// Number of currently live (in-use, not free and not pending free) pages.
    #[must_use]
    pub fn in_use_pages(&self) -> usize {
        (self.total_pages as usize) - self.free_count - self.pending_free_count
    }

    /// Most recent retired hardware fence.
    #[must_use]
    pub const fn retired_fence(&self) -> FenceId {
        self.retired_fence
    }

    /// Allocate `count` physical pages from the shared free pool.
    pub fn alloc_pages(&mut self, count: usize) -> Result<Vec<PageId>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        if self.free_count < count {
            return Err(RibnError::OutOfMemory(format!(
                "PageArena exhausted: requested {count} pages, free={}, pending_free={}, total={}",
                self.free_count, self.pending_free_count, self.total_pages
            )));
        }
        // Multi-page allocations must be one contiguous ascending run: device
        // KV addressing reaches a logical block's later pages by byte-offset
        // overflow from the block's first page. Fail loudly when fragmented
        // instead of silently returning a scattered run.
        let Some((&start, &limit)) = self
            .free_runs
            .iter()
            .find(|&(&lo, &hi)| (hi - lo) as usize >= count)
        else {
            return Err(RibnError::OutOfMemory(format!(
                "no contiguous run of {count} pages (free={}, total={})",
                self.free_count, self.total_pages
            )));
        };
        Ok(self.claim(start, limit, start, count as u32))
    }

    /// Extend a private sequence range without consuming another owner's space.
    pub(crate) fn alloc_at(&mut self, start: u32, count: usize) -> Result<Vec<PageId>> {
        if count == 0 {
            return Ok(Vec::new());
        }
        let Some((&lo, &limit)) = self.free_runs.range(..=start).next_back() else {
            return Err(RibnError::OutOfMemory("sequence range unavailable".into()));
        };
        if count > limit.saturating_sub(start) as usize {
            return Err(RibnError::OutOfMemory(
                "sequence range already in use".into(),
            ));
        }
        Ok(self.claim(lo, limit, start, count as u32))
    }

    fn claim(&mut self, lo: u32, limit: u32, start: u32, count: u32) -> Vec<PageId> {
        let end = start + count;
        self.page_states[start as usize..end as usize].fill(PageState::Live);
        self.free_runs.remove(&lo);
        if lo < start {
            self.free_runs.insert(lo, start);
        }
        if end < limit {
            self.free_runs.insert(end, limit);
        }
        self.free_count -= count as usize;
        (start..end).map(PageId).collect()
    }

    /// Defer reclamation of `pages` until `fence_id` has completed on device.
    ///
    /// If `fence_id <= self.retired_fence`, the fence is already retired and the pages return
    /// immediately to free pool. Rejects out-of-range or double-freed page IDs.
    pub fn free_deferred(&mut self, fence_id: FenceId, mut pages: Vec<PageId>) -> Result<()> {
        if pages.is_empty() {
            return Ok(());
        }
        // Validate the whole batch, including duplicates, before mutating state.
        pages.sort_unstable();
        if let Some(pair) = pages.windows(2).find(|pair| pair[0] == pair[1]) {
            return Err(RibnError::InvalidArgument(format!(
                "duplicate PageId({}) in free_deferred batch",
                pair[0].0
            )));
        }
        for &page in &pages {
            let idx = page.0 as usize;
            if idx >= self.page_states.len() {
                return Err(RibnError::InvalidArgument(format!(
                    "cannot free out-of-range PageId({}) (total_pages={})",
                    page.0, self.total_pages
                )));
            }
            if self.page_states[idx] != PageState::Live {
                return Err(RibnError::InvalidArgument(format!(
                    "double free or unallocated PageId({})",
                    page.0
                )));
            }
        }
        if fence_id <= self.retired_fence {
            self.reclaim(&pages);
            return Ok(());
        }

        for &page in &pages {
            self.page_states[page.0 as usize] = PageState::Pending;
        }
        self.pending_free_count += pages.len();
        self.pending_free.push_back((fence_id, pages));
        Ok(())
    }

    // Free batches were sorted and validated before changing ownership.
    fn reclaim(&mut self, mut pages: &[PageId]) {
        self.free_count += pages.len();
        while let Some(&PageId(first)) = pages.first() {
            let n = pages
                .iter()
                .enumerate()
                .take_while(|(i, p)| p.0 == first + *i as u32)
                .count();
            pages = &pages[n..];
            let mut end = first + n as u32;
            self.page_states[first as usize..end as usize].fill(PageState::Free);
            let mut start = first;
            if let Some((&lo, &hi)) = self.free_runs.range(..first).next_back()
                && hi == first
            {
                self.free_runs.remove(&lo);
                start = lo;
            }
            if let Some(limit) = self.free_runs.remove(&end) {
                end = limit;
            }
            self.free_runs.insert(start, end);
        }
    }

    /// Immediately free pages that were never exposed to device execution (e.g., admission rollback).
    pub fn free_immediate(&mut self, pages: Vec<PageId>) -> Result<()> {
        let fence = self.retired_fence;
        self.free_deferred(fence, pages)
    }

    /// Advance the hardware completion frontier to `fence_id` and return all newly safe pages
    /// to the shared free pool. Returns the number of reclaimed pages.
    pub fn retire_fence(&mut self, fence_id: FenceId) -> usize {
        if fence_id > self.retired_fence {
            self.retired_fence = fence_id;
        }
        let mut reclaimed = 0;
        let mut remaining = VecDeque::new();
        while let Some((entry_fence, pages)) = self.pending_free.pop_front() {
            if entry_fence <= self.retired_fence {
                reclaimed += pages.len();
                self.pending_free_count -= pages.len();
                self.reclaim(&pages);
            } else {
                remaining.push_back((entry_fence, pages));
            }
        }
        self.pending_free = remaining;
        reclaimed
    }
}
