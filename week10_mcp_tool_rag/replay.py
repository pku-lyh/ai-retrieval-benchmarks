#!/usr/bin/env python3
"""Deterministic scenario ledger, with no model, tokenizer, or service calls."""

from argparse import ArgumentParser
from decimal import Decimal, localcontext
from typing import NamedTuple

INPUT_PER_MILLION = Decimal("0.40")
CACHE_PER_MILLION = Decimal("0.10")
EMBED_PER_MILLION = Decimal("0.02")
MILLION = Decimal(1_000_000)

SCHEMA_TOKENS = 300
TOP_K = 5
STABLE_TOKENS = 1536
TURN_ONE_TOKENS = 512
HISTORY_PER_TURN = 256
QUERY_EMBED_TOKENS = 128
CACHE_MIN = 1024
CACHE_BLOCK = 128


class Ledger(NamedTuple):
    model_input: int
    schema_input: int
    cached_input: int
    retrievals: int

    @property
    def embedding_input(self):
        return self.retrievals * QUERY_EMBED_TOKENS

    @property
    def cold_cost(self):
        return (self.model_input * INPUT_PER_MILLION
                + self.embedding_input * EMBED_PER_MILLION) / MILLION

    @property
    def warm_cost(self):
        return self.cold_cost - self.cached_input * (
            INPUT_PER_MILLION - CACHE_PER_MILLION
        ) / MILLION


def cache_blocks(prefix):
    """Declared cache-model approximation, not a prediction of API metering."""
    return prefix // CACHE_BLOCK * CACHE_BLOCK if prefix >= CACHE_MIN else 0


def measure(tool_count, calls, route, schema_tokens=SCHEMA_TOKENS):
    if min(tool_count, calls, schema_tokens) <= 0:
        raise ValueError("Catalog size, call count and schema width must be positive")
    if route == "direct":
        visible = tool_count
        retrievals = 0
    elif route in ("retrieve-once", "retrieve-each"):
        visible = min(TOP_K, tool_count)
        retrievals = 1 if route == "retrieve-once" else calls
    else:
        raise ValueError(f"unknown route: {route}")
    schema = visible * schema_tokens
    # Same layout on every call. History grows by a constant number of tokens.
    schema_input = schema * calls
    model_input = (STABLE_TOKENS + TURN_ONE_TOKENS) * calls + schema_input
    model_input += HISTORY_PER_TURN * calls * (calls - 1) // 2
    # First call is cold. A changing shortlist breaks reuse at the first tool.
    prefix = STABLE_TOKENS + (0 if route == "retrieve-each" else schema)
    cached_input = (calls - 1) * cache_blocks(prefix)
    return Ledger(model_input, schema_input, cached_input, retrievals)


ROUTES = ("direct", "retrieve-once", "retrieve-each")


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def verify():
    require([cache_blocks(n) for n in (1023, 1024, 1151, 1152)] == [0, 1024, 1024, 1152],
            "Prefix rounding")
    first = measure(50, 1, "retrieve-once")
    require(first == measure(50, 1, "retrieve-each") and first.cached_input == 0, "Cold start")
    require(measure(3, 1, "retrieve-once").schema_input == 3 * SCHEMA_TOKENS, "Top-K > catalog")
    direct, once, _ = (measure(50, 10, route) for route in ROUTES)
    require((direct.model_input, once.model_input, once.embedding_input) == (182000, 47000, 128),
            "Model vs embedding token counts")
    require((direct.cold_cost, once.cold_cost) == (Decimal("0.07280000"), Decimal("0.01880256")),
            "Cold input fees")
    require(f"{direct.cold_cost / once.cold_cost:.2f}" == "3.87", "Cold ratio")
    small, fixed, moving = (measure(10, 10, route) for route in ROUTES)
    require((small.cached_input, fixed.cached_input, moving.cached_input) == (40320, 26496, 13824),
            "Reusable prefixes")
    require(fixed.warm_cost < small.warm_cost < moving.warm_cost, "Shortlist reversal")
    require(f"{moving.warm_cost / small.warm_cost - 1:.2%}" == "15.54%", "Wrong comparison base")


def show(count, calls, width):
    direct, once, moving = [measure(count, calls, route, width) for route in ROUTES]
    shown = min(count, TOP_K)
    print(f"\n{count} 工具 | 每个 {width} tokens | {calls} 次模型调用 | 候选上限 {shown}")
    print("路线  模型输入  可命中输入  查询嵌入  未命中费用(USD)  首冷后命中费用(USD)")
    for name, bill in zip(("固定全量", "选一次复用", "逐轮重选"), (direct, once, moving)):
        print(f"{name}  {bill.model_input:,}  {bill.cached_input:,}  {bill.embedding_input:,}"
              f"  {bill.cold_cost:.8f}  {bill.warm_cost:.8f}")
    print(f"全未命中：固定全量 / 选一次复用 = {direct.cold_cost / once.cold_cost:.2f}×")
    print(f"首冷后命中：逐轮重选相对固定全量 {moving.warm_cost / direct.warm_cost - 1:+.2%}")
    if count <= TOP_K:
        print("候选覆盖全量。逐轮重选仅模拟定义顺序变化打断前缀的情况。")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tools", type=int, help="Catalog size (default: show both 50 and 10)")
    parser.add_argument("--calls", type=int, default=10, help="Generation calls per task")
    parser.add_argument("--width", type=int, default=SCHEMA_TOKENS, help="Tokens per tool definition")
    args = parser.parse_args()
    counts = (50, 10) if args.tools is None else (args.tools,)
    if min(*counts, args.calls, args.width) <= 0:
        parser.error("All counts must be positive")
    with localcontext() as context:
        context.prec = 40
        verify()
        for count in counts:
            show(count, args.calls, args.width)
    print("\n仅估算模型输入与查询嵌入。逐轮换名单假设从首个工具起前缀不同。")
    print("PASS | MCP ledger and boundary checks")


if __name__ == "__main__":
    main()
