"""Prefix Cache Tree Evictor: radix-tree KV-cache prefix eviction planner."""
from .core import (
    CacheLookupResult,
    EvictionCandidate,
    EvictionPlan,
    PrefixCacheError,
    PrefixCacheTree,
    RadixNode,
    SimulationStats,
    TenantPolicy,
)

__version__ = "0.1.0"
__all__ = [
    "CacheLookupResult",
    "EvictionCandidate",
    "EvictionPlan",
    "PrefixCacheError",
    "PrefixCacheTree",
    "RadixNode",
    "SimulationStats",
    "TenantPolicy",
]
