//! Salted `(model_id, adapter_id, tenant_salt, block_token_hash)` longest-prefix-match (LPM)
//! `RadixCache` with bit-verified block matching, refcount pinning, and LRU leaf eviction.

use std::collections::{BTreeSet, HashMap};

use serde::{Deserialize, Serialize};

use crate::error::{Result, RibnError};
use crate::memory::PageId;

/// Isolation namespace key for prefix caching. Different tenants, models, or adapters never share
/// KV pages.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PrefixNamespace {
    pub model_id: u64,
    pub adapter_id: Option<u32>,
    pub tenant_salt: u64,
}

/// Internal node identifier inside a [`RadixCache`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RadixNodeId(pub u64);

/// Result of querying a prompt against [`RadixCache`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PrefixMatch {
    /// Matched chain of node IDs from root-child down to deepest matched block.
    pub nodes: Vec<RadixNodeId>,
    /// Number of prompt tokens covered by the matched blocks (`nodes.len() * block_tokens`).
    pub matched_tokens: usize,
    /// Flattened physical KV pages owned by the matched chain.
    pub pages: Vec<PageId>,
}

/// Outcome of inserting a freshly computed KV block into [`RadixCache`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum InsertOutcome {
    /// New node was inserted and pinned (`ref_count = 1`).
    Inserted { node_id: RadixNodeId },
    /// Identical verified block already existed; existing node was pinned and caller's
    /// duplicate `pages` are returned for deferred reclamation.
    Deduplicated {
        node_id: RadixNodeId,
        duplicate_pages: Vec<PageId>,
    },
}

#[derive(Clone, Debug)]
struct RadixNode {
    namespace: PrefixNamespace,
    parent: Option<RadixNodeId>,
    chain_hash: u64,
    tokens: Vec<u32>,
    pages: Vec<PageId>,
    ref_count: u32,
    last_used_tick: u64,
    /// Child lookup keyed by `(block_hash -> Vec<RadixNodeId>)` to handle hash collisions safely
    /// via exact token-slice verification.
    children: HashMap<u64, Vec<RadixNodeId>>,
}

/// Deterministic 64-bit FNV-1a + `SplitMix64` mixer over namespace, parent hash, and block tokens.
fn hash_block(ns: PrefixNamespace, parent_hash: u64, tokens: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mix = |h: &mut u64, v: u64| {
        *h ^= v;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    };
    mix(&mut h, ns.model_id);
    mix(&mut h, ns.adapter_id.map_or(u64::MAX, u64::from));
    mix(&mut h, ns.tenant_salt);
    mix(&mut h, parent_hash);
    mix(&mut h, tokens.len() as u64);
    for &t in tokens {
        mix(&mut h, u64::from(t));
    }
    // SplitMix64 finalizer
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

/// Bit-verified, tenant-salted LPM prefix cache over block-granular KV pages.
#[derive(Debug)]
pub struct RadixCache {
    block_tokens: usize,
    next_node_id: u64,
    tick: u64,
    /// Root children per `(model_id, adapter_id, tenant_salt)`.
    roots: HashMap<PrefixNamespace, HashMap<u64, Vec<RadixNodeId>>>,
    nodes: HashMap<RadixNodeId, RadixNode>,
    /// Unpinned leaf nodes ordered by `(last_used_tick, node_id)` for O(log N) LRU eviction.
    evictable_leaves: BTreeSet<(u64, RadixNodeId)>,
    cached_pages: usize,
}

impl RadixCache {
    /// Create a new [`RadixCache`] with fixed full-block granularity `block_tokens`.
    pub fn new(block_tokens: u32) -> Result<Self> {
        if block_tokens == 0 {
            return Err(RibnError::InvalidConfig(
                "RadixCache block_tokens must be > 0".into(),
            ));
        }
        Ok(Self {
            block_tokens: block_tokens as usize,
            next_node_id: 1,
            tick: 1,
            roots: HashMap::new(),
            nodes: HashMap::new(),
            evictable_leaves: BTreeSet::new(),
            cached_pages: 0,
        })
    }

    #[must_use]
    pub const fn block_tokens(&self) -> usize {
        self.block_tokens
    }

    #[must_use]
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    #[must_use]
    pub const fn cached_pages(&self) -> usize {
        self.cached_pages
    }

    #[must_use]
    pub fn evictable_leaf_count(&self) -> usize {
        self.evictable_leaves.len()
    }

    fn next_tick(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    /// Read-only longest prefix match for `tokens` inside `ns`.
    ///
    /// When `leave_at_least_one_token` is true, at least 1 trailing token is left unmatched so
    /// the forward pass still produces logits for the last prompt position.
    #[must_use]
    pub fn match_prefix(
        &self,
        ns: PrefixNamespace,
        tokens: &[u32],
        leave_at_least_one_token: bool,
    ) -> PrefixMatch {
        let usable_len = if leave_at_least_one_token {
            tokens.len().saturating_sub(1)
        } else {
            tokens.len()
        };
        let full_blocks = usable_len / self.block_tokens;
        if full_blocks == 0 {
            return PrefixMatch::default();
        }

        let mut matched_nodes = Vec::with_capacity(full_blocks);
        let mut matched_pages = Vec::new();
        let mut parent: Option<RadixNodeId> = None;
        let mut parent_hash: u64 = 0;

        for block_idx in 0..full_blocks {
            let start = block_idx * self.block_tokens;
            let block = &tokens[start..start + self.block_tokens];
            let block_hash = hash_block(ns, parent_hash, block);

            let candidates = match parent {
                None => self.roots.get(&ns).and_then(|m| m.get(&block_hash)),
                Some(pid) => self
                    .nodes
                    .get(&pid)
                    .and_then(|n| n.children.get(&block_hash)),
            };

            let found = candidates.and_then(|ids| {
                ids.iter().copied().find(|id| {
                    self.nodes
                        .get(id)
                        .is_some_and(|n| n.namespace == ns && n.tokens.as_slice() == block)
                })
            });

            let Some(node_id) = found else {
                break;
            };
            let node = &self.nodes[&node_id];
            matched_nodes.push(node_id);
            matched_pages.extend_from_slice(&node.pages);
            parent = Some(node_id);
            parent_hash = node.chain_hash;
        }

        PrefixMatch {
            matched_tokens: matched_nodes.len() * self.block_tokens,
            nodes: matched_nodes,
            pages: matched_pages,
        }
    }

    /// Increment refcounts on a matched chain of nodes so they cannot be evicted while active.
    pub fn pin_nodes(&mut self, node_ids: &[RadixNodeId]) -> Result<()> {
        let now = self.next_tick();
        for &id in node_ids {
            if !self.nodes.contains_key(&id) {
                return Err(RibnError::NotFound(format!(
                    "cannot pin missing RadixNodeId({})",
                    id.0
                )));
            }
        }
        for &id in node_ids {
            let node = self.nodes.get_mut(&id).expect("checked above");
            if node.ref_count == 0 && node.children.is_empty() {
                self.evictable_leaves.remove(&(node.last_used_tick, id));
            }
            node.ref_count += 1;
            node.last_used_tick = now;
        }
        Ok(())
    }

    /// Decrement refcounts on a chain of nodes (releasing them to LRU eviction once unpinned
    /// and childless).
    pub fn unpin_nodes(&mut self, node_ids: &[RadixNodeId]) -> Result<()> {
        let now = self.next_tick();
        for &id in node_ids {
            let Some(node) = self.nodes.get(&id) else {
                return Err(RibnError::NotFound(format!(
                    "cannot unpin missing RadixNodeId({})",
                    id.0
                )));
            };
            if node.ref_count == 0 {
                return Err(RibnError::InvalidArgument(format!(
                    "underflow unpinning RadixNodeId({}) with ref_count == 0",
                    id.0
                )));
            }
        }
        for &id in node_ids {
            let node = self.nodes.get_mut(&id).expect("checked above");
            node.ref_count -= 1;
            node.last_used_tick = now;
            if node.ref_count == 0 && node.children.is_empty() {
                self.evictable_leaves.insert((node.last_used_tick, id));
            }
        }
        Ok(())
    }

    /// Insert a full block (`tokens.len() == block_tokens`) under `parent` in namespace `ns`.
    ///
    /// The returned node is pinned with `+1` refcount (the caller owns that pin until `unpin_nodes`).
    pub fn insert_block(
        &mut self,
        ns: PrefixNamespace,
        parent: Option<RadixNodeId>,
        tokens: Vec<u32>,
        pages: Vec<PageId>,
    ) -> Result<InsertOutcome> {
        if tokens.len() != self.block_tokens {
            return Err(RibnError::InvalidArgument(format!(
                "RadixCache::insert_block expected {} tokens, got {}",
                self.block_tokens,
                tokens.len()
            )));
        }
        let parent_hash = match parent {
            None => 0,
            Some(pid) => {
                let pnode = self.nodes.get(&pid).ok_or_else(|| {
                    RibnError::NotFound(format!("missing parent RadixNodeId({})", pid.0))
                })?;
                if pnode.namespace != ns {
                    return Err(RibnError::InvalidArgument(
                        "RadixCache parent namespace mismatch (cross-tenant link rejected)".into(),
                    ));
                }
                pnode.chain_hash
            }
        };

        let block_hash = hash_block(ns, parent_hash, &tokens);

        // Check for an existing bit-identical block under the same parent & namespace.
        let existing_id = {
            let candidates = match parent {
                None => self.roots.get(&ns).and_then(|m| m.get(&block_hash)),
                Some(pid) => self.nodes[&pid].children.get(&block_hash),
            };
            candidates.and_then(|ids| {
                ids.iter().copied().find(|id| {
                    self.nodes
                        .get(id)
                        .is_some_and(|n| n.namespace == ns && n.tokens == tokens)
                })
            })
        };

        if let Some(node_id) = existing_id {
            self.pin_nodes(&[node_id])?;
            return Ok(InsertOutcome::Deduplicated {
                node_id,
                duplicate_pages: pages,
            });
        }

        let now = self.next_tick();
        let node_id = RadixNodeId(self.next_node_id);
        self.next_node_id += 1;

        if let Some(pid) = parent {
            let pnode = self.nodes.get_mut(&pid).expect("parent verified above");
            if pnode.ref_count == 0 && pnode.children.is_empty() {
                self.evictable_leaves.remove(&(pnode.last_used_tick, pid));
            }
            pnode
                .children
                .entry(block_hash)
                .or_default()
                .push(node_id);
        } else {
            self.roots
                .entry(ns)
                .or_default()
                .entry(block_hash)
                .or_default()
                .push(node_id);
        }

        self.cached_pages += pages.len();
        self.nodes.insert(
            node_id,
            RadixNode {
                namespace: ns,
                parent,
                chain_hash: block_hash,
                tokens,
                pages,
                ref_count: 1,
                last_used_tick: now,
                children: HashMap::new(),
            },
        );
        Ok(InsertOutcome::Inserted { node_id })
    }

    /// Evict least-recently-used unpinned leaf nodes until at least `needed_pages` physical pages
    /// have been reclaimed (or no evictable leaves remain).
    ///
    /// Caller MUST pass the returned pages to `PageArena::free_deferred(fence_id, pages)`.
    pub fn evict_lru_pages(&mut self, needed_pages: usize) -> Vec<PageId> {
        let mut reclaimed = Vec::new();
        while reclaimed.len() < needed_pages {
            let Some((_, node_id)) = self.evictable_leaves.pop_first() else {
                break;
            };
            let Some(node) = self.nodes.remove(&node_id) else {
                continue;
            };
            debug_assert_eq!(node.ref_count, 0);
            debug_assert!(node.children.is_empty());

            self.cached_pages -= node.pages.len();
            reclaimed.extend(node.pages);

            if let Some(pid) = node.parent {
                if let Some(pnode) = self.nodes.get_mut(&pid) {
                    if let Some(bucket) = pnode.children.get_mut(&node.chain_hash) {
                        bucket.retain(|&id| id != node_id);
                        if bucket.is_empty() {
                            pnode.children.remove(&node.chain_hash);
                        }
                    }
                    if pnode.ref_count == 0 && pnode.children.is_empty() {
                        self.evictable_leaves.insert((pnode.last_used_tick, pid));
                    }
                }
            } else if let Some(root_map) = self.roots.get_mut(&node.namespace) {
                if let Some(bucket) = root_map.get_mut(&node.chain_hash) {
                    bucket.retain(|&id| id != node_id);
                    if bucket.is_empty() {
                        root_map.remove(&node.chain_hash);
                    }
                }
                if root_map.is_empty() {
                    self.roots.remove(&node.namespace);
                }
            }
        }
        reclaimed
    }

    /// Inspect the refcount of a node (diagnostics/testing).
    #[must_use]
    pub fn ref_count(&self, id: RadixNodeId) -> Option<u32> {
        self.nodes.get(&id).map(|n| n.ref_count)
    }

    /// Inspect physical pages owned by a node.
    #[must_use]
    pub fn node_pages(&self, id: RadixNodeId) -> Option<&[PageId]> {
        self.nodes.get(&id).map(|n| n.pages.as_slice())
    }
}
