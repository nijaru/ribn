//! Uniform small-page arena (`64 KiB` / `128 KiB`), contiguous registered memory region ID,
//! fence-gated deferred page reclamation, and atomic device budget reservation.

use std::collections::VecDeque;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::{Deserialize, Serialize};

use crate::error::{Result, RibnError};

/// Standard uniform physical page size: 64 KiB.
pub const PAGE_SIZE_64K: usize = 65_536;
/// Standard uniform physical page size: 128 KiB.
pub const PAGE_SIZE_128K: usize = 131_072;

/// Physical page identifier within a [`PageArena`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct PageId(pub u32);

/// Contiguous registered VRAM/unified-memory region identifier (RDMA/NIXL-ready).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MemoryRegionId(pub u32);

/// Monotonic hardware completion fence identifier returned by `ModelRunner::execute_step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct FenceId(pub u64);

/// Shared atomic byte budget counter preventing co-hosted runtimes (AR + future non-AR batching)
/// from oversubscribing device memory.
#[derive(Clone, Debug)]
pub struct DeviceBudget {
    capacity_bytes: usize,
    reserved_bytes: Arc<AtomicUsize>,
}

/// RAII lease returned by [`DeviceBudget::try_reserve`]. Automatically refunds bytes on drop.
#[derive(Debug)]
pub struct BudgetGuard {
    bytes: usize,
    reserved_bytes: Arc<AtomicUsize>,
}

impl Drop for BudgetGuard {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.reserved_bytes.fetch_sub(self.bytes, Ordering::AcqRel);
        }
    }
}

impl BudgetGuard {
    /// Reserved byte count held by this guard.
    #[must_use]
    pub const fn bytes(&self) -> usize {
        self.bytes
    }
}

impl DeviceBudget {
    /// Create a new device memory budget with `capacity_bytes`.
    #[must_use]
    pub fn new(capacity_bytes: usize) -> Self {
        Self {
            capacity_bytes,
            reserved_bytes: Arc::new(AtomicUsize::new(0)),
        }
    }

    /// Total capacity in bytes.
    #[must_use]
    pub const fn capacity_bytes(&self) -> usize {
        self.capacity_bytes
    }

    /// Currently reserved bytes.
    #[must_use]
    pub fn reserved_bytes(&self) -> usize {
        self.reserved_bytes.load(Ordering::Acquire)
    }

    /// Remaining unreserved bytes.
    #[must_use]
    pub fn available_bytes(&self) -> usize {
        self.capacity_bytes.saturating_sub(self.reserved_bytes())
    }

    /// Atomically reserve `bytes` from the budget, returning an RAII [`BudgetGuard`].
    pub fn try_reserve(&self, bytes: usize) -> Result<BudgetGuard> {
        let mut current = self.reserved_bytes.load(Ordering::Acquire);
        loop {
            let next = current.checked_add(bytes).ok_or_else(|| {
                RibnError::OutOfMemory(format!(
                    "device budget overflow requesting {bytes} bytes (reserved={current}, capacity={})",
                    self.capacity_bytes
                ))
            })?;
            if next > self.capacity_bytes {
                return Err(RibnError::OutOfMemory(format!(
                    "insufficient device budget: requested {bytes} bytes, available {} bytes (capacity {})",
                    self.capacity_bytes.saturating_sub(current),
                    self.capacity_bytes
                )));
            }
            match self.reserved_bytes.compare_exchange_weak(
                current,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    return Ok(BudgetGuard {
                        bytes,
                        reserved_bytes: Arc::clone(&self.reserved_bytes),
                    });
                }
                Err(observed) => current = observed,
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PageState {
    Free,
    Live,
    Pending,
}

/// Manages uniform `64 KiB` or `128 KiB` physical pages over a single contiguous registered region.
///
/// Freed pages enter `pending_free` tagged with the step's [`FenceId`] and only return to
/// `free_list` when [`PageArena::retire_fence`] advances past that fence. This guarantees no
/// in-flight device reader or async overlap step can observe recycled pages.
#[derive(Debug)]
pub struct PageArena {
    pub region_id: MemoryRegionId,
    pub page_size_bytes: usize,
    pub total_pages: u32,
    free_list: Vec<PageId>,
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
        // Push in reverse order so PageId(0) pops first for deterministic allocation ordering.
        let free_list = (0..total_pages).rev().map(PageId).collect();
        let page_states = vec![PageState::Free; total_pages as usize];
        Ok(Self {
            region_id,
            page_size_bytes,
            total_pages,
            free_list,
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
        self.free_list.len()
    }

    /// Number of pages awaiting hardware fence retirement.
    #[must_use]
    pub const fn pending_free_pages(&self) -> usize {
        self.pending_free_count
    }

    /// Number of currently live (in-use, not free and not pending free) pages.
    #[must_use]
    pub fn in_use_pages(&self) -> usize {
        (self.total_pages as usize) - self.free_list.len() - self.pending_free_count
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
        if self.free_list.len() < count {
            return Err(RibnError::OutOfMemory(format!(
                "PageArena exhausted: requested {count} pages, free={}, pending_free={}, total={}",
                self.free_list.len(),
                self.pending_free_count,
                self.total_pages
            )));
        }
        // Multi-page allocations must be one contiguous ascending run: device
        // KV addressing reaches a logical block's later pages by byte-offset
        // overflow from the block's first page. Fail loudly when fragmented
        // instead of silently returning a scattered run.
        let mut run_start: Option<u32> = None;
        let mut run_len = 0usize;
        for id in 0..self.total_pages {
            if self.page_states[id as usize] != PageState::Free {
                run_len = 0;
            } else {
                run_len += 1;
                if run_len == count {
                    run_start = Some(id + 1 - count as u32);
                    break;
                }
            }
        }
        let Some(start) = run_start else {
            return Err(RibnError::OutOfMemory(format!(
                "no contiguous run of {count} pages (free={}, total={})",
                self.free_list.len(),
                self.total_pages
            )));
        };
        let end = start + count as u32;
        let out: Vec<PageId> = (start..end).map(PageId).collect();
        for page in &out {
            self.page_states[page.0 as usize] = PageState::Live;
        }
        self.free_list.retain(|p| p.0 < start || p.0 >= end);
        Ok(out)
    }

    /// Defer reclamation of `pages` until `fence_id` has completed on device.
    ///
    /// If `fence_id <= self.retired_fence`, the fence is already retired and the pages return
    /// immediately to `free_list`. Rejects out-of-range or double-freed page IDs.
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
            for &page in &pages {
                self.page_states[page.0 as usize] = PageState::Free;
            }
            self.free_list.extend(pages);
            return Ok(());
        }

        for &page in &pages {
            self.page_states[page.0 as usize] = PageState::Pending;
        }
        self.pending_free_count += pages.len();
        self.pending_free.push_back((fence_id, pages));
        Ok(())
    }

    /// Immediately free pages that were never exposed to device execution (e.g., admission rollback).
    pub fn free_immediate(&mut self, pages: Vec<PageId>) -> Result<()> {
        let fence = self.retired_fence;
        self.free_deferred(fence, pages)
    }

    /// Advance the hardware completion frontier to `fence_id` and return all newly safe pages
    /// to the shared `free_list`. Returns the number of reclaimed pages.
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
                for &page in &pages {
                    self.page_states[page.0 as usize] = PageState::Free;
                }
                self.free_list.extend(pages);
            } else {
                remaining.push_back((entry_fence, pages));
            }
        }
        self.pending_free = remaining;
        reclaimed
    }
}
