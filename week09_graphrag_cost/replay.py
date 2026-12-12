#!/usr/bin/env python3
"""Deterministic GraphRAG token ledger. No network, tokenizer, or model calls."""

from argparse import ArgumentParser
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP, localcontext

MILLION = 1_000_000

EMBED_RATE = Decimal("0.02")
INPUT_RATE = Decimal("0.40")
OUTPUT_RATE = Decimal("1.60")

CHUNK_SIZE = 600
OVERLAP = 100
EXTRACT_PROMPT = 1000
EXTRACT_OUTPUT = 250
GLEAN_PROMPT = 60
GLEAN_OUTPUT = 100
CHUNKS_PER_MERGE = 10
MERGE_INPUT = 600
MERGE_OUTPUT = 150
MS_INDEX_EMBED_PER_CHUNK = 120
LIGHT_INDEX_EMBED_PER_CHUNK = 200

REPORTS_PER_MILLION = 275
SCANNED_REPORTS_PER_MILLION = 120
REPORT_INPUT = 4000
REPORT_OUTPUT = 1000
REPORTS_PER_MAP = 8
MAP_OUTPUT = 200
REDUCE_DATA_CAP = 8000

QUERY = 24
SYSTEM = 200
ANSWER = 300
HYBRID_CONTEXT = 2400
LOCAL_CONTEXT = 4080
LIGHT_KEYWORD_PROMPT = 500
LIGHT_KEYWORD_OUTPUT = 80
LIGHT_CONTEXT = 3000


@dataclass(frozen=True)
class Usage:
    embedding: int = 0
    prompt: int = 0
    completion: int = 0

    @property
    def tokens(self):
        return self.embedding + self.prompt + self.completion

    @property
    def usd(self):
        return (
            self.embedding * EMBED_RATE
            + self.prompt * INPUT_RATE
            + self.completion * OUTPUT_RATE
        ) / MILLION

    def __add__(self, other):
        return Usage(
            self.embedding + other.embedding,
            self.prompt + other.prompt,
            self.completion + other.completion,
        )


def ceil_div(n, d):
    return (n + d - 1) // d


def index_stages(n, glean=True):
    if n <= 0:
        raise ValueError("Corpus size must be positive")
    # Model one continuous stream and a short final window, with no padding.
    chunks = 1 + ceil_div(max(0, n - CHUNK_SIZE), CHUNK_SIZE - OVERLAP)
    covered = n + (chunks - 1) * OVERLAP
    merge_calls = ceil_div(chunks, CHUNKS_PER_MERGE)
    reports = ceil_div(n * REPORTS_PER_MILLION, MILLION)
    shared = [
        ("首轮抽取", Usage(prompt=covered + chunks * EXTRACT_PROMPT,
                       completion=chunks * EXTRACT_OUTPUT)),
        ("补抽（含重读历史）", Usage(
            prompt=covered + chunks * (EXTRACT_PROMPT + EXTRACT_OUTPUT + GLEAN_PROMPT),
            completion=chunks * GLEAN_OUTPUT,
        ) if glean else Usage()),
        ("实体关系描述归并", Usage(prompt=merge_calls * MERGE_INPUT,
                            completion=merge_calls * MERGE_OUTPUT)),
    ]
    return chunks, covered, reports, (
        ("混合检索", [("正文嵌入", Usage(embedding=covered))]),
        ("Microsoft GraphRAG", [
            ("嵌入", Usage(embedding=covered + chunks * MS_INDEX_EMBED_PER_CHUNK
                         + reports * REPORT_OUTPUT)),
            *shared,
            ("各层社区报告", Usage(prompt=reports * REPORT_INPUT,
                              completion=reports * REPORT_OUTPUT)),
        ]),
        ("LightRAG", [
            ("嵌入", Usage(embedding=covered + chunks * LIGHT_INDEX_EMBED_PER_CHUNK)),
            *shared,
        ]),
    )


def query_stages(n, scan_rate=SCANNED_REPORTS_PER_MILLION):
    if n <= 0 or not 1 <= scan_rate <= REPORTS_PER_MILLION:
        raise ValueError("Scan rate must lie within the modeled report inventory")
    reports = ceil_div(n * scan_rate, MILLION)
    maps = ceil_div(reports, REPORTS_PER_MAP)
    accepted = min(REDUCE_DATA_CAP, maps * MAP_OUTPUT)
    return reports, maps, accepted, (
        ("混合检索", [
            ("问题嵌入", Usage(embedding=QUERY)),
            ("答案", Usage(prompt=QUERY + SYSTEM + HYBRID_CONTEXT, completion=ANSWER)),
        ]),
        ("Microsoft GraphRAG Global", [
            ("map", Usage(prompt=reports * REPORT_OUTPUT + maps * (QUERY + SYSTEM),
                          completion=maps * MAP_OUTPUT)),
            ("reduce", Usage(prompt=QUERY + SYSTEM + accepted, completion=ANSWER)),
        ]),
        ("LightRAG hybrid", [
            ("关键词生成", Usage(prompt=QUERY + LIGHT_KEYWORD_PROMPT,
                              completion=LIGHT_KEYWORD_OUTPUT)),
            ("低层与高层关键词嵌入", Usage(embedding=LIGHT_KEYWORD_OUTPUT)),
            ("答案", Usage(prompt=QUERY + SYSTEM + LIGHT_CONTEXT, completion=ANSWER)),
        ]),
        ("Microsoft GraphRAG Local（补充）", [
            ("问题嵌入", Usage(embedding=QUERY)),
            ("答案", Usage(prompt=QUERY + SYSTEM + LOCAL_CONTEXT, completion=ANSWER)),
        ]),
    )


def total(stages):
    return sum((usage for _, usage in stages), Usage())


def ratio(value, denominator):
    return (Decimal(value) / Decimal(denominator)).quantize(
        Decimal("0.01"), rounding=ROUND_HALF_UP
    )


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def verify():
    # A single full window has no overlap. The next token opens a second window.
    require(index_stages(CHUNK_SIZE)[:2] == (1, 600), "First window")
    require(index_stages(CHUNK_SIZE + 1)[:2] == (2, 701), "Overlap boundary")
    n = 10 * MILLION
    chunks, covered, reports, routes = index_stages(n)
    require((chunks, covered, reports) == (20000, 11999900, 2750), "Index counts")
    base, graph, _ = [total(stages).usd for _, stages in routes]
    require((base, graph) == (Decimal("0.239998"), Decimal("49.382918")), "Index fees")
    require(ratio(graph, base) == Decimal("205.76"), "Index denominator")
    no_glean = dict(index_stages(n, glean=False)[3])["Microsoft GraphRAG"]
    glean = dict(dict(routes)["Microsoft GraphRAG"])["补抽（含重读历史）"]
    require(graph - total(no_glean).usd == glean.usd == Decimal("18.47996"), "Gleaning delta")
    scanned, maps, accepted, queries = query_stages(n)
    require((scanned, maps, accepted) == (1200, 150, 8000), "Map count or reduce cap")
    hybrid, full, _, local = [total(stages).usd for _, stages in queries]
    require((hybrid, full, local) == tuple(map(Decimal, ("0.00153008", "0.54520960", "0.00220208"))),
            "Query fees")
    require((ratio(full, hybrid), ratio(local, hybrid)) == (Decimal("356.33"), Decimal("1.44")),
            "Query denominator")


def show(n, scan_rate):
    chunks, covered, reports, indexes = index_stages(n)
    scanned, maps, accepted, queries = query_stages(n, scan_rate)
    print(f"原文 {n:,} tokens | {chunks:,} 块 | 含重叠 {covered:,} tokens | 社区报告 {reports:,} 份")
    print(f"Global 扫 {scanned:,} 份，分 {maps:,} 批，汇总证据 {accepted:,} tokens")
    for title, routes in [("首次建库", indexes), ("单问（无缓存）", queries)]:
        print(f"\n{title} · 同阶段混合检索 = 1×")
        base = total(routes[0][1]).usd
        for name, stages in routes:
            fee = total(stages).usd
            print(f"  {name}  USD {fee:.8f}  {ratio(fee, base)}×")
    graph = dict(indexes)["Microsoft GraphRAG"]
    fees = {name: usage.usd for name, usage in graph}
    extraction = fees["首轮抽取"] + fees["补抽（含重读历史）"]
    print(f"\n首抽和补抽共 USD {extraction:.8f}，占 GraphRAG 建库模型费 {extraction / total(graph).usd:.1%}")
    print("固定单价估算。Local 与 Global 覆盖范围不同，未评测答案质量。")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=10 * MILLION, help="Raw corpus size")
    parser.add_argument("--scan-rate", type=int, default=SCANNED_REPORTS_PER_MILLION,
                        help="Community reports scanned per million raw tokens")
    args = parser.parse_args()
    if args.tokens < 1 or not 1 <= args.scan_rate <= REPORTS_PER_MILLION:
        parser.error("Expected positive --tokens and --scan-rate in 1..275")
    with localcontext() as context:
        context.prec = 40
        verify()
        show(args.tokens, args.scan_rate)
    print("PASS | GraphRAG ledger and boundary checks")


if __name__ == "__main__":
    main()
