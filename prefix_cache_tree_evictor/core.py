"""Core radix-tree KV-cache prefix manager and cost-aware eviction planner."""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple


class PrefixCacheError(ValueError):
    """Raised on invalid prefix tree configuration or inconsistent block requests."""


@dataclass(frozen=True)
class TenantPolicy:
    """Retention priority and protection settings for a tenant namespace."""
    tenant_id: str
    pin_weight: float = 1.0
    protected: bool = False

    def __post_init__(self) -> None:
        if not self.tenant_id:
            raise PrefixCacheError("tenant_id must be non-empty")
        if self.pin_weight <= 0.0:
            raise PrefixCacheError("pin_weight must be positive")


@dataclass
class RadixNode:
    """Compressed radix-tree node holding a contiguous KV-cache token segment."""
    node_id: int
    tokens: Tuple[int, ...]
    parent_id: Optional[int]
    children: Dict[int, "RadixNode"] = field(default_factory=dict)
    tenant_weights: Dict[str, float] = field(default_factory=dict)
    depth_tokens: int = 0
    num_blocks: int = 0
    last_access: float = 0.0
    hit_count: int = 0
    ref_count: int = 0
    pinned: bool = False

    @property
    def is_leaf(self) -> bool:
        return len(self.children) == 0

    @property
    def is_root(self) -> bool:
        return self.parent_id is None


@dataclass(frozen=True)
class CacheLookupResult:
    """Result of matching an incoming prompt prefix against the radix KV tree."""
    matched_tokens: int
    matched_blocks: int
    terminal_node_id: int
    node_path: Tuple[int, ...]
    hit_ratio: float


@dataclass(frozen=True)
class EvictionCandidate:
    """Scored leaf node eligible for KV block reclamation."""
    node_id: int
    freed_blocks: int
    recompute_cost: float
    effective_pin_weight: float
    age_seconds: float
    retention_score: float
    token_preview: Tuple[int, ...]


@dataclass(frozen=True)
class EvictionPlan:
    """Ordered eviction plan freeing up to the requested number of KV blocks."""
    target_blocks: int
    freed_blocks: int
    evicted_node_ids: Tuple[int, ...]
    candidates: Tuple[EvictionCandidate, ...]
    total_recompute_cost: float
    remaining_used_blocks: int
    satisfied: bool


@dataclass(frozen=True)
class SimulationStats:
    """Summary metrics from replaying a request trace with cache eviction."""
    total_requests: int
    total_prompt_tokens: int
    total_cached_tokens: int
    token_hit_rate: float
    evictions: int
    recompute_cost_evicted: float


def _blocks_for_tokens(token_count: int, block_size: int) -> int:
    if token_count <= 0:
        return 0
    return (token_count + block_size - 1) // block_size


def _common_prefix_len(a: Tuple[int, ...], b: Sequence[int], offset: int) -> int:
    limit = min(len(a), len(b) - offset)
    idx = 0
    while idx < limit and a[idx] == b[offset + idx]:
        idx += 1
    return idx


class PrefixCacheTree:
    """Compressed radix-tree KV-cache index with cost- and pin-aware eviction."""

    def __init__(
        self,
        capacity_blocks: int = 256,
        block_size: int = 16,
        recency_half_life: float = 30.0,
        attention_cost_alpha: float = 0.02,
    ) -> None:
        if capacity_blocks <= 0:
            raise PrefixCacheError("capacity_blocks must be positive")
        if block_size <= 0:
            raise PrefixCacheError("block_size must be positive")
        if recency_half_life <= 0.0:
            raise PrefixCacheError("recency_half_life must be positive")

        self.capacity_blocks = capacity_blocks
        self.block_size = block_size
        self.recency_half_life = recency_half_life
        self.attention_cost_alpha = attention_cost_alpha

        self._next_id = 1
        self._root = RadixNode(node_id=0, tokens=(), parent_id=None)
        self._nodes: Dict[int, RadixNode] = {0: self._root}
        self._policies: Dict[str, TenantPolicy] = {}
        self._used_blocks = 0

    @property
    def used_blocks(self) -> int:
        return self._used_blocks

    @property
    def free_blocks(self) -> int:
        return max(0, self.capacity_blocks - self._used_blocks)

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    def set_tenant_policy(self, policy: TenantPolicy) -> None:
        self._policies[policy.tenant_id] = policy

    def _new_node(
        self,
        tokens: Tuple[int, ...],
        parent: RadixNode,
        timestamp: float,
        tenant_id: str,
        pinned: bool = False,
    ) -> RadixNode:
        node_id = self._next_id
        self._next_id += 1
        depth = parent.depth_tokens + len(tokens)
        blocks = _blocks_for_tokens(len(tokens), self.block_size)
        policy = self._policies.get(tenant_id)
        weight = policy.pin_weight if policy else 1.0
        is_pinned = pinned or (policy.protected if policy else False)
        node = RadixNode(
            node_id=node_id,
            tokens=tokens,
            parent_id=parent.node_id,
            tenant_weights={tenant_id: weight},
            depth_tokens=depth,
            num_blocks=blocks,
            last_access=timestamp,
            hit_count=1,
            pinned=is_pinned,
        )
        parent.children[tokens[0]] = node
        self._nodes[node_id] = node
        self._used_blocks += blocks
        return node

    def _split_node(self, node: RadixNode, split_at: int) -> RadixNode:
        """Splits a compressed edge node at `split_at`, returning the upper prefix node."""
        parent = self._nodes[node.parent_id]  # type: ignore[index]
        prefix_tokens = node.tokens[:split_at]
        suffix_tokens = node.tokens[split_at:]

        upper_blocks = _blocks_for_tokens(len(prefix_tokens), self.block_size)
        lower_blocks = _blocks_for_tokens(len(suffix_tokens), self.block_size)
        old_blocks = node.num_blocks

        upper = RadixNode(
            node_id=self._next_id,
            tokens=prefix_tokens,
            parent_id=parent.node_id,
            tenant_weights=dict(node.tenant_weights),
            depth_tokens=parent.depth_tokens + len(prefix_tokens),
            num_blocks=upper_blocks,
            last_access=node.last_access,
            hit_count=node.hit_count,
            ref_count=node.ref_count,
            pinned=node.pinned,
        )
        self._next_id += 1

        node.tokens = suffix_tokens
        node.parent_id = upper.node_id
        node.num_blocks = lower_blocks
        upper.children[suffix_tokens[0]] = node
        parent.children[prefix_tokens[0]] = upper
        self._nodes[upper.node_id] = upper
        self._used_blocks += (upper_blocks + lower_blocks) - old_blocks
        return upper

    def insert(
        self,
        tokens: Sequence[int],
        tenant_id: str = "default",
        timestamp: float = 0.0,
        pin: bool = False,
        auto_evict: bool = True,
    ) -> RadixNode:
        """Inserts a token sequence into the radix tree, splitting edges as needed."""
        if not tokens:
            raise PrefixCacheError("tokens cannot be empty")
        if not tenant_id:
            raise PrefixCacheError("tenant_id must be non-empty")

        policy = self._policies.get(tenant_id)
        t_weight = policy.pin_weight if policy else 1.0
        t_protected = pin or (policy.protected if policy else False)

        curr = self._root
        idx = 0
        n = len(tokens)
        while idx < n:
            curr.last_access = max(curr.last_access, timestamp)
            first_tok = tokens[idx]
            child = curr.children.get(first_tok)
            if child is None:
                curr = self._new_node(tuple(tokens[idx:]), curr, timestamp, tenant_id, pinned=t_protected)
                idx = n
                break

            lcp = _common_prefix_len(child.tokens, tokens, idx)
            if lcp < len(child.tokens):
                child = self._split_node(child, lcp)

            child.last_access = max(child.last_access, timestamp)
            child.hit_count += 1
            child.tenant_weights[tenant_id] = max(child.tenant_weights.get(tenant_id, 0.0), t_weight)
            if t_protected:
                child.pinned = True
            curr = child
            idx += lcp

        if auto_evict and self._used_blocks > self.capacity_blocks:
            overflow = self._used_blocks - self.capacity_blocks
            self.evict(overflow, now=timestamp, commit=True)
        return curr

    def match_prefix(self, tokens: Sequence[int], timestamp: Optional[float] = None) -> CacheLookupResult:
        """Finds the longest cached prefix for `tokens` without mutating tree topology."""
        if not tokens:
            return CacheLookupResult(0, 0, 0, (0,), 0.0)

        curr = self._root
        idx = 0
        matched = 0
        blocks = 0
        path: List[int] = [0]
        n = len(tokens)

        while idx < n:
            child = curr.children.get(tokens[idx])
            if child is None:
                break
            lcp = _common_prefix_len(child.tokens, tokens, idx)
            if lcp == 0:
                break
            matched += lcp
            if timestamp is not None:
                child.last_access = max(child.last_access, timestamp)
                child.hit_count += 1
            if lcp < len(child.tokens):
                blocks += _blocks_for_tokens(lcp, self.block_size)
                path.append(child.node_id)
                break
            blocks += child.num_blocks
            path.append(child.node_id)
            curr = child
            idx += lcp

        return CacheLookupResult(
            matched_tokens=matched,
            matched_blocks=blocks,
            terminal_node_id=path[-1],
            node_path=tuple(path),
            hit_ratio=round(matched / n, 4),
        )

    def acquire_prefix(self, node_id: int) -> None:
        """Increments active ref_count along the ancestor path to prevent in-flight eviction."""
        if node_id not in self._nodes:
            raise PrefixCacheError(f"Unknown node_id: {node_id}")
        curr_id: Optional[int] = node_id
        while curr_id is not None and curr_id != 0:
            node = self._nodes[curr_id]
            node.ref_count += 1
            curr_id = node.parent_id

    def release_prefix(self, node_id: int) -> None:
        """Decrements active ref_count along the ancestor path."""
        if node_id not in self._nodes:
            raise PrefixCacheError(f"Unknown node_id: {node_id}")
        curr_id: Optional[int] = node_id
        while curr_id is not None and curr_id != 0:
            node = self._nodes[curr_id]
            node.ref_count = max(0, node.ref_count - 1)
            curr_id = node.parent_id

    def compute_recompute_cost(self, node: RadixNode) -> float:
        """Estimates KV recompute cost combining token count and attention context depth."""
        seg_len = len(node.tokens)
        start_depth = node.depth_tokens - seg_len
        avg_ctx = start_depth + (seg_len / 2.0)
        return seg_len * (1.0 + self.attention_cost_alpha * avg_ctx)

    def score_node(self, node: RadixNode, now: float) -> EvictionCandidate:
        """Computes retention score per freed block; lower score is evicted first."""
        recompute = self.compute_recompute_cost(node)
        pin_w = max(node.tenant_weights.values()) if node.tenant_weights else 1.0
        age = max(0.0, now - node.last_access)
        decay = math.pow(0.5, age / self.recency_half_life)
        hit_boost = 1.0 + math.log1p(node.hit_count)
        blocks = max(1, node.num_blocks)
        retention = (recompute * pin_w * hit_boost * decay) / blocks
        return EvictionCandidate(
            node_id=node.node_id,
            freed_blocks=node.num_blocks,
            recompute_cost=round(recompute, 4),
            effective_pin_weight=round(pin_w, 4),
            age_seconds=round(age, 4),
            retention_score=round(retention, 6),
            token_preview=node.tokens[:6],
        )

    def _evict_leaf(self, node_id: int) -> None:
        node = self._nodes.pop(node_id)
        if node.parent_id is None:
            return
        parent = self._nodes[node.parent_id]
        parent.children.pop(node.tokens[0], None)
        self._used_blocks = max(0, self._used_blocks - node.num_blocks)
        self._try_compact_parent(parent)

    def _try_compact_parent(self, parent: RadixNode) -> None:
        """Merges a non-root node with its sole child to keep radix edges compressed."""
        if parent.is_root or len(parent.children) != 1 or parent.ref_count > 0:
            return
        only_child = next(iter(parent.children.values()))
        if only_child.pinned != parent.pinned:
            return
        grandparent = self._nodes[parent.parent_id]  # type: ignore[index]
        merged_tokens = parent.tokens + only_child.tokens
        merged_blocks = _blocks_for_tokens(len(merged_tokens), self.block_size)
        old_blocks = parent.num_blocks + only_child.num_blocks

        only_child.tokens = merged_tokens
        only_child.parent_id = grandparent.node_id
        only_child.num_blocks = merged_blocks
        only_child.last_access = max(only_child.last_access, parent.last_access)
        only_child.hit_count = max(only_child.hit_count, parent.hit_count)
        for tid, w in parent.tenant_weights.items():
            only_child.tenant_weights[tid] = max(only_child.tenant_weights.get(tid, 0.0), w)

        grandparent.children[merged_tokens[0]] = only_child
        self._nodes.pop(parent.node_id, None)
        self._used_blocks += merged_blocks - old_blocks

    def evict(self, target_blocks: int, now: float = 0.0, commit: bool = True) -> EvictionPlan:
        """Plans (and optionally applies) leaf-upward eviction to reclaim `target_blocks`."""
        if target_blocks <= 0:
            return EvictionPlan(0, 0, (), (), 0.0, self._used_blocks, True)

        if commit:
            return self._execute_eviction(target_blocks, now)

        # Dry-run on a structural clone so planning never mutates live tree state
        shadow = self.clone()
        return shadow._execute_eviction(target_blocks, now)

    def plan_eviction(self, required_blocks: int, now: float = 0.0) -> EvictionPlan:
        """Non-mutating eviction planner returning candidates and freed block count."""
        return self.evict(required_blocks, now=now, commit=False)

    def _execute_eviction(self, target_blocks: int, now: float) -> EvictionPlan:
        evicted_ids: List[int] = []
        candidates: List[EvictionCandidate] = []
        freed = 0
        total_recompute = 0.0

        while freed < target_blocks:
            leaves = [
                n for n in self._nodes.values()
                if not n.is_root and n.is_leaf and not n.pinned and n.ref_count == 0
            ]
            if not leaves:
                break
            scored = [self.score_node(leaf, now) for leaf in leaves]
            scored.sort(key=lambda c: (c.retention_score, -c.age_seconds, c.node_id))
            victim = scored[0]
            self._evict_leaf(victim.node_id)
            evicted_ids.append(victim.node_id)
            candidates.append(victim)
            freed += victim.freed_blocks
            total_recompute += victim.recompute_cost

        return EvictionPlan(
            target_blocks=target_blocks,
            freed_blocks=freed,
            evicted_node_ids=tuple(evicted_ids),
            candidates=tuple(candidates),
            total_recompute_cost=round(total_recompute, 4),
            remaining_used_blocks=self._used_blocks,
            satisfied=freed >= target_blocks,
        )

    def clone(self) -> "PrefixCacheTree":
        """Creates an independent deep copy of the radix tree for shadow planning."""
        copy_tree = PrefixCacheTree(
            capacity_blocks=self.capacity_blocks,
            block_size=self.block_size,
            recency_half_life=self.recency_half_life,
            attention_cost_alpha=self.attention_cost_alpha,
        )
        copy_tree._next_id = self._next_id
        copy_tree._used_blocks = self._used_blocks
        copy_tree._policies = dict(self._policies)
        copy_tree._nodes.clear()

        for nid, node in self._nodes.items():
            copy_tree._nodes[nid] = RadixNode(
                node_id=node.node_id,
                tokens=node.tokens,
                parent_id=node.parent_id,
                tenant_weights=dict(node.tenant_weights),
                depth_tokens=node.depth_tokens,
                num_blocks=node.num_blocks,
                last_access=node.last_access,
                hit_count=node.hit_count,
                ref_count=node.ref_count,
                pinned=node.pinned,
            )
        for nid, node in self._nodes.items():
            cnode = copy_tree._nodes[nid]
            for k, child in node.children.items():
                cnode.children[k] = copy_tree._nodes[child.node_id]
        copy_tree._root = copy_tree._nodes[0]
        return copy_tree

    def simulate_trace(
        self,
        requests: Sequence[Tuple[Sequence[int], str, float]],
    ) -> SimulationStats:
        """Replays (tokens, tenant_id, timestamp) requests and measures KV hit rate."""
        total_tokens = 0
        cached_tokens = 0
        evictions = 0
        recompute_evicted = 0.0

        for tokens, tenant_id, ts in requests:
            lookup = self.match_prefix(tokens, timestamp=ts)
            total_tokens += len(tokens)
            cached_tokens += lookup.matched_tokens
            needed = _blocks_for_tokens(max(0, len(tokens) - lookup.matched_tokens), self.block_size)
            if needed > self.free_blocks:
                plan = self.evict(needed - self.free_blocks, now=ts, commit=True)
                evictions += len(plan.evicted_node_ids)
                recompute_evicted += plan.total_recompute_cost
            self.insert(tokens, tenant_id=tenant_id, timestamp=ts, auto_evict=True)

        hit_rate = round(cached_tokens / total_tokens, 4) if total_tokens else 0.0
        return SimulationStats(
            total_requests=len(requests),
            total_prompt_tokens=total_tokens,
            total_cached_tokens=cached_tokens,
            token_hit_rate=hit_rate,
            evictions=evictions,
            recompute_cost_evicted=round(recompute_evicted, 4),
        )
