"""CLI for Prefix Cache Tree Evictor."""
import argparse
import json
from typing import List, Optional
from .core import PrefixCacheTree, TenantPolicy


def _demo_trace() -> List[tuple]:
    sys_prompt = list(range(100, 148))
    tool_schema = list(range(200, 232))
    return [
        (sys_prompt + tool_schema + [1, 2, 3, 4], "system", 1.0),
        (sys_prompt + list(range(300, 332)), "tenant-a", 2.0),
        (sys_prompt + tool_schema + [5, 6, 7, 8], "system", 3.0),
        (list(range(400, 464)), "tenant-b", 4.0),
        (sys_prompt + tool_schema + [9, 10, 11, 12], "system", 25.0),
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Plan radix-tree KV-cache prefix evictions")
    parser.add_argument("--input", help="JSON file with capacity_blocks, block_size, policies, requests")
    parser.add_argument("--capacity-blocks", type=int, default=12, help="KV cache block capacity")
    parser.add_argument("--block-size", type=int, default=16, help="Tokens per KV block")
    parser.add_argument("--target-free-blocks", type=int, default=3, help="Blocks to reclaim in plan")
    args = parser.parse_args(argv)

    if args.input:
        with open(args.input, "r", encoding="utf-8") as fh:
            payload = json.load(fh)
        tree = PrefixCacheTree(
            capacity_blocks=payload.get("capacity_blocks", args.capacity_blocks),
            block_size=payload.get("block_size", args.block_size),
        )
        for pol in payload.get("policies", []):
            tree.set_tenant_policy(TenantPolicy(**pol))
        requests = [
            (r["tokens"], r.get("tenant_id", "default"), float(r.get("timestamp", idx)))
            for idx, r in enumerate(payload.get("requests", []))
        ]
        target_free = int(payload.get("target_free_blocks", args.target_free_blocks))
    else:
        tree = PrefixCacheTree(capacity_blocks=args.capacity_blocks, block_size=args.block_size)
        tree.set_tenant_policy(TenantPolicy(tenant_id="system", pin_weight=5.0))
        requests = _demo_trace()
        target_free = args.target_free_blocks

    stats = tree.simulate_trace(requests)
    plan = tree.plan_eviction(target_free, now=30.0)
    print(json.dumps({
        "usedBlocks": tree.used_blocks,
        "capacityBlocks": tree.capacity_blocks,
        "nodeCount": tree.node_count,
        "simulation": {
            "totalRequests": stats.total_requests,
            "tokenHitRate": stats.token_hit_rate,
            "evictions": stats.evictions,
            "recomputeCostEvicted": stats.recompute_cost_evicted,
        },
        "evictionPlan": {
            "targetBlocks": plan.target_blocks,
            "freedBlocks": plan.freed_blocks,
            "satisfied": plan.satisfied,
            "evictedNodeIds": list(plan.evicted_node_ids),
            "totalRecomputeCost": plan.total_recompute_cost,
        },
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
