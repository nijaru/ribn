//! Backend-agnostic paged KV block allocator with exact content-addressed radix prefix caching.
//!
//! Each physical block stores `PAGE_TOKENS` contiguous token positions across a
//! model's KV-owner layers. Full `PAGE_TOKENS`-token blocks become immutable once
//! published into the prefix trie and are shared zero-copy across concurrent and
//! subsequent requests via reference counting. Partial tail blocks stay private
//! (`ref_count == 1`) until they reach `PAGE_TOKENS`. When uncached free blocks
//! are exhausted, leaf cached blocks (`ref_count == 0 && child_count == 0`) are
//! evicted in LRU order. The eviction index contains only those leaves; its
//! size never exceeds the number of resident blocks.

use std::collections::{BTreeSet, HashMap};
use std::fmt;

/// Typed error returned by [`PagedBlockPool`] construction or allocation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BlockPoolError {
    /// Pool capacity (`num_blocks`) must be positive.
    ZeroBlocks,
    /// Compile-time `PAGE_TOKENS` must be positive.
    ZeroPageTokens,
    /// All physical blocks are currently pinned by active sequences.
    Exhausted,
}

impl fmt::Display for BlockPoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroBlocks => f.write_str("KV pool num_blocks must be positive"),
            Self::ZeroPageTokens => f.write_str("KV pool PAGE_TOKENS must be positive"),
            Self::Exhausted => {
                f.write_str("physical KV block capacity exhausted by active sequences")
            }
        }
    }
}

impl std::error::Error for BlockPoolError {}

/// Observable paged KV-pool and prefix-cache telemetry snapshot.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PrefixCacheStats {
    pub num_blocks: usize,
    pub free_blocks: usize,
    /// Published prefix blocks that are currently unpinned.
    pub cached_blocks: usize,
    pub pinned_blocks: usize,
    pub prefix_hit_tokens: u64,
    pub prefix_miss_tokens: u64,
    pub evictions: u64,
}

struct PhysicalBlock<const PAGE_TOKENS: usize> {
    ref_count: u32,
    node_id: Option<u64>,
    parent_node: u64,
    tokens: [u32; PAGE_TOKENS],
    child_count: u32,
    last_used: u64,
}

impl<const PAGE_TOKENS: usize> PhysicalBlock<PAGE_TOKENS> {
    const fn empty() -> Self {
        Self {
            ref_count: 0,
            node_id: None,
            parent_node: 0,
            tokens: [0; PAGE_TOKENS],
            child_count: 0,
            last_used: 0,
        }
    }

    fn eviction_key(&self, block_id: usize) -> Option<(u64, usize)> {
        (self.ref_count == 0 && self.node_id.is_some() && self.child_count == 0)
            .then_some((self.last_used, block_id))
    }
}

/// Pure-host physical block allocator and exact content-addressed radix prefix trie.
pub struct PagedBlockPool<const PAGE_TOKENS: usize = 16> {
    blocks: Vec<PhysicalBlock<PAGE_TOKENS>>,
    free_blocks: Vec<usize>,
    prefix_map: HashMap<(u64, [u32; PAGE_TOKENS]), usize>,
    node_to_block: HashMap<u64, usize>,
    evictable_leaves: BTreeSet<(u64, usize)>,
    tick: u64,
    next_node_id: u64,
    pinned_blocks: usize,
    prefix_hit_tokens: u64,
    prefix_miss_tokens: u64,
    evictions: u64,
}

impl<const PAGE_TOKENS: usize> PagedBlockPool<PAGE_TOKENS> {
    /// Construct a pool managing `num_blocks` physical blocks of `PAGE_TOKENS` tokens each.
    ///
    /// # Errors
    /// Returns [`BlockPoolError::ZeroPageTokens`] if `PAGE_TOKENS == 0`, or
    /// [`BlockPoolError::ZeroBlocks`] if `num_blocks == 0`.
    pub fn new(num_blocks: usize) -> Result<Self, BlockPoolError> {
        if PAGE_TOKENS == 0 {
            return Err(BlockPoolError::ZeroPageTokens);
        }
        if num_blocks == 0 {
            return Err(BlockPoolError::ZeroBlocks);
        }
        let mut blocks = Vec::with_capacity(num_blocks);
        blocks.resize_with(num_blocks, PhysicalBlock::empty);
        // Pop from back so initial allocation starts at block 0 cleanly.
        let free_blocks = (0..num_blocks).rev().collect();
        Ok(Self {
            blocks,
            free_blocks,
            prefix_map: HashMap::new(),
            node_to_block: HashMap::new(),
            evictable_leaves: BTreeSet::new(),
            tick: 0,
            next_node_id: 1,
            pinned_blocks: 0,
            prefix_hit_tokens: 0,
            prefix_miss_tokens: 0,
            evictions: 0,
        })
    }

    #[must_use]
    pub const fn total_blocks(&self) -> usize {
        self.blocks.len()
    }

    #[must_use]
    pub const fn pinned_blocks(&self) -> usize {
        self.pinned_blocks
    }

    /// Physical blocks currently available for new allocation (free blocks plus
    /// unpinned cached blocks evictable via LRU).
    #[must_use]
    pub const fn available_blocks(&self) -> usize {
        self.blocks.len().saturating_sub(self.pinned_blocks)
    }

    #[must_use]
    pub const fn stats(&self) -> PrefixCacheStats {
        PrefixCacheStats {
            num_blocks: self.blocks.len(),
            free_blocks: self.free_blocks.len(),
            cached_blocks: self.blocks.len() - self.free_blocks.len() - self.pinned_blocks,
            pinned_blocks: self.pinned_blocks,
            prefix_hit_tokens: self.prefix_hit_tokens,
            prefix_miss_tokens: self.prefix_miss_tokens,
            evictions: self.evictions,
        }
    }

    /// Number of published prefix pages, including pages pinned by active slots.
    #[must_use]
    pub fn published_prefix_pages(&self) -> usize {
        self.prefix_map.len()
    }

    /// Inspect how many `PAGE_TOKENS`-aligned cached prefix pages match `prompt` without
    /// mutating reference counts, returning `(matched_pages, newly_pinned_blocks)` where
    /// `newly_pinned_blocks` is the number of matched pages currently unpinned (`ref_count == 0`).
    #[must_use]
    pub fn peek_prefix_match(&self, prompt: &[u32]) -> (usize, usize) {
        let max_pages = prompt.len().saturating_sub(1) / PAGE_TOKENS;
        let mut matched_pages = 0_usize;
        let mut newly_pinned = 0_usize;
        let mut parent = 0_u64;
        for page in 0..max_pages {
            let start = page * PAGE_TOKENS;
            let mut key = [0_u32; PAGE_TOKENS];
            key.copy_from_slice(&prompt[start..start + PAGE_TOKENS]);
            let Some(&block_id) = self.prefix_map.get(&(parent, key)) else {
                break;
            };
            let block = &self.blocks[block_id];
            if block.ref_count == 0 {
                newly_pinned += 1;
            }
            let Some(nid) = block.node_id else {
                break;
            };
            parent = nid;
            matched_pages += 1;
        }
        (matched_pages, newly_pinned)
    }

    /// Match the longest exact `PAGE_TOKENS`-aligned cached prefix strictly shorter
    /// than `prompt.len()` (leaving at least one token for logit computation),
    /// pinning every matched physical block (`ref_count += 1`).
    pub fn match_and_pin_prefix(&mut self, prompt: &[u32]) -> (Vec<usize>, u64) {
        let max_pages = prompt.len().saturating_sub(1) / PAGE_TOKENS;
        let mut pinned = Vec::with_capacity(max_pages);
        let mut parent = 0_u64;
        for page in 0..max_pages {
            let start = page * PAGE_TOKENS;
            let mut key = [0_u32; PAGE_TOKENS];
            key.copy_from_slice(&prompt[start..start + PAGE_TOKENS]);
            let Some(&block_id) = self.prefix_map.get(&(parent, key)) else {
                break;
            };
            let Some(nid) = self.blocks[block_id].node_id else {
                break;
            };
            self.tick += 1;
            self.pin_cached_block(block_id);
            parent = nid;
            pinned.push(block_id);
        }
        let hit = (pinned.len() * PAGE_TOKENS) as u64;
        let miss = (prompt.len() as u64).saturating_sub(hit);
        self.prefix_hit_tokens += hit;
        self.prefix_miss_tokens += miss;
        (pinned, parent)
    }

    /// Ensure `slot_blocks` has enough physical blocks to cover `0..end_pos`.
    /// Refuses insufficient available pages before pinning or evicting any blocks.
    ///
    /// # Errors
    /// Returns [`BlockPoolError::Exhausted`] if the requested growth exceeds available pages.
    pub fn ensure_blocks_for_range(
        &mut self,
        slot_blocks: &mut Vec<usize>,
        end_pos: usize,
    ) -> Result<(), BlockPoolError> {
        let needed = end_pos.div_ceil(PAGE_TOKENS);
        if needed <= slot_blocks.len() {
            return Ok(());
        }
        let start_len = slot_blocks.len();
        if needed - start_len > self.available_blocks() {
            return Err(BlockPoolError::Exhausted);
        }
        while slot_blocks.len() < needed {
            match self.alloc_private_block() {
                Ok(block_id) => slot_blocks.push(block_id),
                Err(error) => {
                    for block_id in slot_blocks.drain(start_len..) {
                        self.unpin_block(block_id);
                    }
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    /// Freeze and publish every newly completed `PAGE_TOKENS`-token block into the prefix
    /// trie. Deduplicates against concurrent sequences that completed the exact
    /// same prefix block, freeing the duplicate private block immediately.
    ///
    /// # Panics
    /// Panics if the slot does not own enough blocks for the completed tokens,
    /// or its block IDs or prefix node do not refer to this pool.
    pub fn publish_completed_blocks(
        &mut self,
        slot_blocks: &mut [usize],
        slot_tokens: &[u32],
        cached_pages: &mut usize,
        last_node: &mut u64,
    ) {
        let completed_pages = slot_tokens.len() / PAGE_TOKENS;
        while *cached_pages < completed_pages {
            let page_idx = *cached_pages;
            let start = page_idx * PAGE_TOKENS;
            let mut key = [0_u32; PAGE_TOKENS];
            key.copy_from_slice(&slot_tokens[start..start + PAGE_TOKENS]);
            let priv_block = slot_blocks[page_idx];
            self.tick += 1;

            if let Some(&existing) = self.prefix_map.get(&(*last_node, key)) {
                if existing == priv_block {
                    let block = &mut self.blocks[existing];
                    debug_assert!(block.ref_count > 0, "the publishing slot owns the block");
                    block.last_used = self.tick;
                } else {
                    self.pin_cached_block(existing);
                    slot_blocks[page_idx] = existing;
                    self.unpin_block(priv_block);
                }
                *last_node = self.blocks[existing]
                    .node_id
                    .expect("the prefix map contains only published blocks");
            } else {
                let nid = self.next_node_id;
                self.next_node_id += 1;
                if *last_node != 0 {
                    let parent = &mut self.blocks[self.node_to_block[last_node]];
                    debug_assert!(parent.ref_count > 0, "the slot pins its ancestor chain");
                    parent.child_count += 1;
                }
                let block = &mut self.blocks[priv_block];
                debug_assert!(block.node_id.is_none(), "private block already cached");
                block.node_id = Some(nid);
                block.parent_node = *last_node;
                block.tokens = key;
                block.child_count = 0;
                block.last_used = self.tick;
                self.prefix_map.insert((*last_node, key), priv_block);
                self.node_to_block.insert(nid, priv_block);
                *last_node = nid;
            }
            *cached_pages += 1;
        }
    }

    /// Unpin every block owned by a completed, cancelled, or reset sequence.
    /// Published prefix blocks remain cached for reuse until evicted via LRU.
    pub fn release_slot_blocks(&mut self, slot_blocks: Vec<usize>) {
        for block_id in slot_blocks.into_iter().rev() {
            self.unpin_block(block_id);
        }
    }

    fn pin_cached_block(&mut self, block_id: usize) {
        let block = &mut self.blocks[block_id];
        debug_assert!(block.node_id.is_some());
        if block.ref_count == 0 {
            self.pinned_blocks += 1;
            if let Some(key) = block.eviction_key(block_id) {
                let removed = self.evictable_leaves.remove(&key);
                debug_assert!(removed, "every unpinned cached leaf is indexed");
            }
        }
        block.ref_count += 1;
        block.last_used = self.tick;
    }

    fn unpin_block(&mut self, block_id: usize) {
        let block = &mut self.blocks[block_id];
        debug_assert!(block.ref_count > 0, "block ref_count underflow");
        block.ref_count -= 1;
        if block.ref_count == 0 {
            self.pinned_blocks -= 1;
            if block.node_id.is_none() {
                self.free_blocks.push(block_id);
            } else if let Some(key) = block.eviction_key(block_id) {
                self.evictable_leaves.insert(key);
            }
        }
    }

    fn alloc_private_block(&mut self) -> Result<usize, BlockPoolError> {
        let block_id = match self.free_blocks.pop() {
            Some(block_id) => block_id,
            None => self.evict_oldest_leaf()?,
        };
        self.tick += 1;
        let block = &mut self.blocks[block_id];
        debug_assert_eq!(block.ref_count, 0);
        block.ref_count = 1;
        self.pinned_blocks += 1;
        block.node_id = None;
        block.parent_node = 0;
        block.child_count = 0;
        block.last_used = self.tick;
        Ok(block_id)
    }

    fn evict_oldest_leaf(&mut self) -> Result<usize, BlockPoolError> {
        // Every live sequence pins its full ancestor chain. If any unpinned
        // cached page exists, at least one is a leaf.
        let (_, victim_id) = self
            .evictable_leaves
            .pop_first()
            .ok_or(BlockPoolError::Exhausted)?;

        let (nid, parent, tokens) = {
            let block = &self.blocks[victim_id];
            (
                block.node_id.expect("victim is cached"),
                block.parent_node,
                block.tokens,
            )
        };
        self.prefix_map.remove(&(parent, tokens));
        self.node_to_block.remove(&nid);
        if parent != 0 {
            let parent_block = self.node_to_block[&parent];
            let block = &mut self.blocks[parent_block];
            block.child_count -= 1;
            if let Some(key) = block.eviction_key(parent_block) {
                // Eligibility changed, not recency: keep the parent's old timestamp.
                self.evictable_leaves.insert(key);
            }
        }
        self.evictions += 1;
        Ok(victim_id)
    }
}

#[cfg(test)]
mod tests {
    use super::{BlockPoolError, PagedBlockPool};

    #[test]
    fn impossible_growth_does_not_evict_a_cached_prefix() {
        let mut pool = PagedBlockPool::<2>::new(2).unwrap();
        publish_and_release(&mut pool, &[1, 2]);
        let mut pinned = Vec::new();
        pool.ensure_blocks_for_range(&mut pinned, 2).unwrap();
        let before = pool.stats();
        let mut refused = Vec::new();
        assert_eq!(
            pool.ensure_blocks_for_range(&mut refused, 4),
            Err(BlockPoolError::Exhausted)
        );
        assert!(refused.is_empty());
        assert_eq!(pool.stats(), before);
        assert_eq!(pool.peek_prefix_match(&[1, 2, 3]), (1, 1));

        pool.ensure_blocks_for_range(&mut refused, 2).unwrap();
        assert_eq!(pool.stats().evictions, before.evictions + 1);
    }

    fn assert_eviction_index<const N: usize>(pool: &PagedBlockPool<N>) {
        // This is the old scan, independent of the index's transition helpers.
        let mut expected = pool
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, block)| {
                block.ref_count == 0 && block.node_id.is_some() && block.child_count == 0
            })
            .map(|(id, block)| (block.last_used, id))
            .collect::<Vec<_>>();
        expected.sort_unstable();
        assert!(pool.evictable_leaves.iter().copied().eq(expected));
    }

    fn publish_and_release(pool: &mut PagedBlockPool<2>, tokens: &[u32]) {
        let (mut blocks, mut node) = pool.match_and_pin_prefix(tokens);
        let mut cached = blocks.len();
        pool.ensure_blocks_for_range(&mut blocks, tokens.len())
            .unwrap();
        pool.publish_completed_blocks(&mut blocks, tokens, &mut cached, &mut node);
        pool.release_slot_blocks(blocks);
        assert_eviction_index(pool);
    }

    #[test]
    fn rejects_zero_blocks_or_zero_page_tokens() {
        assert_eq!(
            PagedBlockPool::<16>::new(0).err(),
            Some(BlockPoolError::ZeroBlocks)
        );
        assert_eq!(
            PagedBlockPool::<0>::new(4).err(),
            Some(BlockPoolError::ZeroPageTokens)
        );
    }

    #[test]
    fn prefix_cache_matches_shares_peeks_and_evicts_lru_leaves() {
        let mut pool = PagedBlockPool::<16>::new(4).unwrap();
        let prompt: Vec<u32> = (10..50).collect(); // 40 tokens = 2 full pages + 8 tail

        assert_eq!(pool.peek_prefix_match(&prompt), (0, 0));
        let (mut blocks_a, mut node_a) = pool.match_and_pin_prefix(&prompt);
        assert!(blocks_a.is_empty());
        pool.ensure_blocks_for_range(&mut blocks_a, prompt.len())
            .unwrap();
        assert_eq!(blocks_a.len(), 3);
        assert_eq!(pool.pinned_blocks(), 3);
        let mut cached_a = 0;
        pool.publish_completed_blocks(&mut blocks_a, &prompt, &mut cached_a, &mut node_a);
        assert_eq!(cached_a, 2);
        assert_eq!(pool.published_prefix_pages(), 2);
        assert_eq!(pool.stats().cached_blocks, 0);

        // Concurrent request with same prefix + different suffix hits both full pages (already pinned -> 0 newly pinned)
        let mut prompt_b = prompt[..32].to_vec();
        prompt_b.extend(200..205);
        assert_eq!(pool.peek_prefix_match(&prompt_b), (2, 0));
        let (mut blocks_b, _) = pool.match_and_pin_prefix(&prompt_b);
        assert_eq!(blocks_b.len(), 2);
        assert_eq!(blocks_b, blocks_a[..2]);
        assert_eq!(pool.stats().prefix_hit_tokens, 32);

        pool.ensure_blocks_for_range(&mut blocks_b, prompt_b.len())
            .unwrap();
        assert_eq!(blocks_b.len(), 3);
        assert_eq!(pool.stats().free_blocks, 0);
        assert_eq!(pool.stats().pinned_blocks, 4);
        assert_eq!(pool.available_blocks(), 0);

        // Exhaustion rolls back cleanly without leaking
        let mut blocks_c = Vec::new();
        assert_eq!(
            pool.ensure_blocks_for_range(&mut blocks_c, 1),
            Err(BlockPoolError::Exhausted)
        );
        assert!(blocks_c.is_empty());

        // Release both sequences: private tails go free, 2 prefix blocks remain cached & unpinned
        pool.release_slot_blocks(blocks_a);
        pool.release_slot_blocks(blocks_b);
        assert_eq!(pool.stats().free_blocks, 2);
        assert_eq!(pool.stats().cached_blocks, 2);
        assert_eq!(pool.stats().pinned_blocks, 0);
        assert_eq!(pool.available_blocks(), 4);
        // Peeking now shows 2 matched pages and 2 newly pinned
        assert_eq!(pool.peek_prefix_match(&prompt_b), (2, 2));

        // Allocating 4 new blocks evicts leaf page 1 then root page 0
        let mut blocks_d = Vec::new();
        pool.ensure_blocks_for_range(&mut blocks_d, 64).unwrap();
        assert_eq!(blocks_d.len(), 4);
        assert_eq!(pool.stats().cached_blocks, 0);
        assert_eq!(pool.stats().evictions, 2);
    }

    #[test]
    fn exposing_an_ancestor_keeps_its_original_age() {
        let mut pool = PagedBlockPool::<2>::new(4).unwrap();
        publish_and_release(&mut pool, &[1, 2, 3, 4]); // parent 0, leaf 1
        publish_and_release(&mut pool, &[5, 6]); // leaf 2
        publish_and_release(&mut pool, &[7, 8]); // leaf 3

        let mut replacement = Vec::new();
        pool.ensure_blocks_for_range(&mut replacement, 8).unwrap();
        assert_eq!(replacement, [1, 0, 2, 3]);
        assert_eq!(pool.stats().evictions, 4);
        assert_eviction_index(&pool);
    }

    #[test]
    fn deduplicating_an_unpinned_leaf_removes_it_until_the_last_owner_releases() {
        let mut pool = PagedBlockPool::<2>::new(2).unwrap();
        let mut first = Vec::new();
        let mut second = Vec::new();
        pool.ensure_blocks_for_range(&mut first, 2).unwrap();
        pool.ensure_blocks_for_range(&mut second, 2).unwrap();
        pool.publish_completed_blocks(&mut first, &[1, 2], &mut 0, &mut 0);
        pool.release_slot_blocks(first);
        assert_eviction_index(&pool);

        pool.publish_completed_blocks(&mut second, &[1, 2], &mut 0, &mut 0);
        assert_eq!(second, [0]);
        assert_eviction_index(&pool);
        let mut replacement = Vec::new();
        assert_eq!(
            pool.ensure_blocks_for_range(&mut replacement, 4),
            Err(BlockPoolError::Exhausted)
        );
        assert!(replacement.is_empty());
        assert_eq!(pool.stats().evictions, 0);
        assert_eq!(pool.peek_prefix_match(&[1, 2, 3]), (1, 0));
        assert_eviction_index(&pool);

        pool.release_slot_blocks(second);
        pool.ensure_blocks_for_range(&mut replacement, 4).unwrap();
        assert_eq!(replacement, [1, 0]);
        assert_eq!(pool.stats().evictions, 1);
        assert_eviction_index(&pool);
    }

    #[test]
    fn branch_churn_matches_a_scan_before_and_after_pinning_and_recycling() {
        let mut pool = PagedBlockPool::<2>::new(8).unwrap();
        for turn in 0..256 {
            let prompt = [0, turn % 3, 4, turn % 9, 10, turn % 2];
            let (mut blocks, mut node) = pool.match_and_pin_prefix(&prompt);
            let mut published = blocks.len();
            assert_eviction_index(&pool);
            pool.ensure_blocks_for_range(&mut blocks, prompt.len())
                .unwrap();
            assert_eviction_index(&pool);
            pool.publish_completed_blocks(&mut blocks, &prompt, &mut published, &mut node);
            pool.release_slot_blocks(blocks);
            assert_eviction_index(&pool);
        }
        assert!(pool.stats().evictions > 100);
        assert!(pool.stats().prefix_hit_tokens > 200);
    }

    #[test]
    fn concurrent_identical_prompts_deduplicate_blocks_on_publish_with_custom_page_size() {
        let mut pool = PagedBlockPool::<4>::new(4).unwrap();
        let prompt: Vec<u32> = (1..=6).collect(); // 1 full 4-token page + 2 tail

        let (mut b1, mut n1) = pool.match_and_pin_prefix(&prompt);
        let (mut b2, mut n2) = pool.match_and_pin_prefix(&prompt);
        pool.ensure_blocks_for_range(&mut b1, prompt.len()).unwrap();
        pool.ensure_blocks_for_range(&mut b2, prompt.len()).unwrap();
        assert_eq!(pool.stats().free_blocks, 0);

        let (mut c1, mut c2) = (0, 0);
        pool.publish_completed_blocks(&mut b1, &prompt, &mut c1, &mut n1);
        pool.publish_completed_blocks(&mut b2, &prompt, &mut c2, &mut n2);
        assert_eq!(b1[0], b2[0]);
        assert_eq!(pool.published_prefix_pages(), 1);
        assert_eq!(pool.stats().cached_blocks, 0);
        assert_eq!(pool.stats().free_blocks, 1);
        assert_eq!(pool.stats().pinned_blocks, 3);
    }
}
