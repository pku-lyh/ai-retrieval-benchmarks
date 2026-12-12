"""Recompute BM25 and table bindings on frozen features, offline."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import tables as t

ROOT = Path(__file__).resolve().parent
CASES = ROOT / "cases.json"
FROZEN = ROOT / "frozen.json"
QUESTIONS = json.loads(CASES.read_bytes())["questions"]


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Index:
    def __init__(self, features):
        self.chunks = features["chunks"]
        self.cells = features["cells"]
        self.n = len(self.chunks)
        self.avg = sum(c[3] for c in self.chunks) / self.n
        df = Counter(term for *_, freq in self.chunks for term in freq)
        self.idf = {word: math.log1p((self.n - n + 0.5) / (n + 0.5))
                    for word, n in df.items()}

    def rank(self, question):
        terms = sorted(set(t.tokens(question)))
        scores = []
        for i, (_, _, _, length, freq) in enumerate(self.chunks):
            norm = 1.5 * (0.25 + 0.75 * length / self.avg)
            score = 0.0
            for word in terms:
                tf = freq.get(word, 0)
                if tf:
                    score += self.idf[word] * tf * 2.5 / (tf + norm)
            if score > 0:
                scores.append((i, score))
        return sorted(scores, key=lambda pair: (-pair[1], pair[0]))[:t.TOP_K]

    def assess(self, q, ranked):
        row, col = t.row_key(q["row"]), t.column_key(q["column"])
        exact = t.value_pattern(q["value"])
        spans = [(lo, hi) for doc, r, c, value, lo, hi in self.cells
                 if doc == q["document"] and r == row and c == col and exact(value)]
        complete = {i for i, (doc, a, b, _, _) in enumerate(self.chunks)
                    if doc == q["document"] and any(a <= lo <= hi <= b for lo, hi in spans)}
        top = [(i, round(score, 7), i in complete) for i, score in ranked]
        return dict(top=top, hit=any(item[2] for item in top), complete=bool(complete),
                    spans=spans)


def status(result):
    if result["hit"]:
        return "命中"
    return "有完整块，未进前三" if result["complete"] else "无完整证据块"


def evaluate(data, check=False):
    require(data["cases_sha256"] == sha256(CASES.read_bytes()).hexdigest(),
            "Cases differ from the feature vocabulary. Rebuild both arms.")
    require(len(QUESTIONS) == len({q["id"] for q in QUESTIONS}) == 11, "Expected 11 unique table questions")
    results = {}
    indexes = {arm: Index(data[arm]) for arm in ("A", "B")}
    for arm, index in indexes.items():
        results[arm] = {q["id"]: index.assess(q, index.rank(q["question"])) for q in QUESTIONS}
    for q in QUESTIONS:
        key = q["id"]
        print(f'{key}  {status(results["A"][key])} → {status(results["B"][key])}')
    hits = {arm: {k for k, v in rows.items() if v["hit"]} for arm, rows in results.items()}
    print(f'BM25 strict Top-3    A {len(hits["A"])}/11 → B {len(hits["B"])}/11')
    if check:
        require(not hits["A"] and hits["B"] == {"R02", "R03", "O01", "O03", "F02", "F03"},
                "Frozen per-question regression")
        f01 = results["B"]["F01"]
        require(f01["complete"] and not f01["hit"], "F01 should miss despite a complete chunk")
        # Keep the same query and ranking. Only the requested field binding changes.
        target = next(q for q in QUESTIONS if q["id"] == "F02")
        index = indexes["B"]
        ranked = [(i, score) for i, score, _ in results["B"]["F02"]["top"]]
        actual = results["B"]["F02"]
        require(actual["hit"], "F02 positive control failed")
        other = "41,639,318.79"
        require(any(r == t.row_key(target["row"]) and c == "本期发生额" and t.value_pattern(other)(value)
                    for _, r, c, value, *_ in index.cells), "Missing same-row counterexample")
        for label, change in [("错期", {"column": ["本期发生额"]}), ("错金额", {"value": other})]:
            bad = index.assess({**target, **change}, ranked)
            require(not bad["spans"] and not bad["hit"], f"F02 {label} false positive")
            print(f"PASS  F02 {label}突变，同一排名下由命中变为未命中")
    return results


if __name__ == "__main__":
    start = time.perf_counter()
    raw = FROZEN.read_bytes()
    require(sha256(raw).hexdigest() == (ROOT / "frozen.sha256").read_text().strip(),
            "Damaged frozen features")
    evaluate(json.loads(raw), check=True)
    print(f"PASS  offline replay ({time.perf_counter()-start:.3f}s excluding startup)")
