"""Trajectory analysis of the unified AlphaPROBE runs (reads records/iter_*.jsonl, no market data needed).

    .venv/Scripts/python.exe scripts/analyze_trajectories.py [--tag_dir logs/unified/<tag>] [--out analysis/unified_trajectories.json]

Per run it measures
  dead ends : parent re-selection, parents that never yield an accepted child, acceptance vs depth / iteration,
              re-proposals of already evaluated expressions, children that copy an ancestor in the trace;
  tendency  : operator / feature / template frequencies early vs late, literal windows that bypass %d search,
              topic inheritance, lineage concentration of the final pool, overlap of final pools across seeds;
  progress  : accepted candidates per iteration, pool turnover.
"""
import argparse
import collections
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from alphagen.data.tree import ExpressionParser  # noqa: E402

OP_RE = re.compile(r"([A-Z][A-Za-z0-9]*)\(")
FEAT_RE = re.compile(r"\$([a-z]+)")
ROLLING = {"Ref", "TsMean", "TsSum", "TsStd", "TsMin", "TsMax", "TsMinMaxDiff", "TsMaxDiff", "TsMinDiff", "TsIr",
           "TsVar", "TsSkew", "TsKurt", "TsMed", "TsMad", "TsRank", "TsDelta", "TsRatio", "TsPctChange", "TsWMA",
           "TsEMA", "TsCov", "TsCorr"}
PARSER = ExpressionParser()


def canon(expr, window=None):
    """Canonical string of an expression (spaces / float spelling removed, %d filled)."""
    s = expr.strip()
    if "%d" in s:
        s = s.replace("%d", str(window or 10))
    try:
        return str(PARSER.parse(s)).replace(" ", "")
    except Exception:
        return s.replace(" ", "")


def template(expr):
    """Top-level shape: outer operator plus the operators directly under it, features/numbers dropped."""
    s = expr.replace(" ", "")
    m = OP_RE.match(s)
    if not m:
        return "leaf"
    depth, args, cur = 0, [], ""
    for ch in s[len(m.group(1)) + 1:-1]:
        if ch == "," and depth == 0:
            args.append(cur)
            cur = ""
            continue
        depth += ch == "("
        depth -= ch == ")"
        cur += ch
    args.append(cur)
    inner = [(OP_RE.match(a).group(1) if OP_RE.match(a) else ("F" if a.startswith("$") else "N")) for a in args]
    return f"{m.group(1)}({','.join(inner)})"


def load_records(run_dir):
    recs = []
    for f in sorted(glob.glob(os.path.join(run_dir, "records", "iter_*.jsonl"))):
        with open(f, encoding="utf-8") as fh:
            recs += [json.loads(line) for line in fh if line.strip()]
    return recs


def trace_exprs(traces):
    return [canon(t.split(" Explanation: ")[0].replace("Expression: ", "", 1)) for t in traces.split(" -> ")] if traces else []


def analyze_run(run_dir):
    recs = load_records(run_dir)
    out = {}
    cands = [(r, c) for r in recs for c in r["candidates"]]
    oc = collections.Counter(c["outcome"] for _, c in cands)
    out["n_calls"], out["n_candidates"] = len(recs), len(cands)
    out["outcomes"] = dict(oc)
    acc = lambda c: c["outcome"].startswith("inserted")  # noqa: E731

    # ---- parent selection / dead ends ----
    by_parent = collections.defaultdict(lambda: {"selected": 0, "inserted": 0, "iters": [], "depth": 0, "evaluated": 0})
    for r in recs:
        p = by_parent[r["parent_expression"]]
        p["selected"] += 1
        p["iters"].append(r["iteration"])
        p["depth"] = r["parent_depth"]
        p["inserted"] += sum(acc(c) for c in r["candidates"])
        p["evaluated"] += sum(c.get("ic") is not None for c in r["candidates"])
    sel = [p["selected"] for p in by_parent.values()]
    sterile = {k: v for k, v in by_parent.items() if v["selected"] >= 3 and v["inserted"] == 0}
    out["parents"] = {
        "distinct": len(by_parent),
        "selected_mean": sum(sel) / len(sel), "selected_max": max(sel),
        "sterile_ge3": len(sterile),
        "calls_on_sterile": sum(v["selected"] for v in sterile.values()),
        "calls_on_sterile_share": sum(v["selected"] for v in sterile.values()) / len(recs),
        "calls_with_zero_accept": sum(1 for r in recs if not any(acc(c) for c in r["candidates"])),
        "worst": sorted(([k, v["selected"], v["inserted"], v["depth"], v["iters"][:3] + ["..."] + v["iters"][-2:]]
                         for k, v in sterile.items()), key=lambda x: -x[1])[:5],
    }
    # acceptance by parent depth and by iteration block
    by_depth = collections.defaultdict(lambda: [0, 0])
    for r, c in cands:
        by_depth[r["parent_depth"]][0] += 1
        by_depth[r["parent_depth"]][1] += acc(c)
    out["accept_by_parent_depth"] = {d: [n, a, round(a / n, 3)] for d, (n, a) in sorted(by_depth.items())}
    blocks = collections.defaultdict(lambda: [0, 0])
    for r, c in cands:
        b = (r["iteration"] - 1) // 10
        blocks[b][0] += 1
        blocks[b][1] += acc(c)
    out["accept_by_iter_block"] = {f"{b*10+1}-{b*10+10}": round(a / n, 3) for b, (n, a) in sorted(blocks.items())}

    # rejection reasons for valid candidates: beaten by parent ICIR although good enough for the pool?
    below = [(r, c) for r, c in cands if c["outcome"] == "below_threshold" and c.get("ic") is not None]
    out["below_threshold_with_abs_ic_ge_0.03_and_mut_lt_0.9"] = sum(
        1 for r, c in below if abs(c["ic"]) >= 0.03 and (c.get("max_mut_ic") or 1) < 0.9)
    out["below_threshold_n"] = len(below)
    # parent ICIR of calls vs accept
    hi = [r for r in recs if r.get("parent") and r["parent"]["icir"] is not None]
    hi.sort(key=lambda r: abs(r["parent"]["icir"]))
    q = len(hi) // 4
    def rate(rs):
        n = sum(len(r["candidates"]) for r in rs)
        return round(sum(acc(c) for r in rs for c in r["candidates"]) / max(n, 1), 3)
    out["accept_by_parent_icir_quartile"] = [rate(hi[:q]), rate(hi[q:2*q]), rate(hi[2*q:3*q]), rate(hi[3*q:])]

    # re-proposals and copies of ancestors
    seen, seen_outcome = set(), {}
    repro = repro_rejected = copy_anc = copy_parent = 0
    for r in recs:
        anc = set(trace_exprs(r["traces"])) | {canon(r["parent_expression"])}
        for c in r["candidates"]:
            k = canon(c["expression"], c.get("window"))
            if k in seen:
                repro += 1
                repro_rejected += not seen_outcome[k].startswith("inserted")
            if k == canon(r["parent_expression"]):
                copy_parent += 1
            elif k in anc:
                copy_anc += 1
            seen.add(k)
            seen_outcome.setdefault(k, c["outcome"])
    out["reproposals"] = repro
    out["reproposals_of_rejected"] = repro_rejected
    out["copies_of_parent"] = copy_parent
    out["copies_of_trace_ancestor"] = copy_anc
    out["distinct_candidates"] = len(seen)

    # ---- tendency ----
    def freq(items, rx):
        cnt = collections.Counter()
        for e in items:
            cnt.update(set(rx.findall(e)))
        return {k: round(v / max(len(items), 1), 3) for k, v in cnt.most_common()}
    early = [c["expression"] for r, c in cands if r["iteration"] <= 10]
    late = [c["expression"] for r, c in cands if r["iteration"] > 30]
    out["op_share_early"] = freq(early, OP_RE)
    out["op_share_late"] = freq(late, OP_RE)
    out["feat_share_early"] = freq(early, FEAT_RE)
    out["feat_share_late"] = freq(late, FEAT_RE)
    out["template_top_early"] = collections.Counter(template(e) for e in early).most_common(6)
    out["template_top_late"] = collections.Counter(template(e) for e in late).most_common(6)
    rolling_lit = [c for _, c in cands if "%d" not in c["expression"] and set(OP_RE.findall(c["expression"])) & ROLLING]
    rolling_any = [c for _, c in cands if set(OP_RE.findall(c["expression"])) & ROLLING]
    out["rolling_with_literal_window_share"] = round(len(rolling_lit) / max(len(rolling_any), 1), 3)
    out["rolling_literal_accept"] = round(sum(acc(c) for c in rolling_lit) / max(len(rolling_lit), 1), 3)
    pct = [c for _, c in cands if "%d" in c["expression"]]
    out["pct_d_accept"] = round(sum(acc(c) for c in pct) / max(len(pct), 1), 3)
    out["window_choice"] = dict(collections.Counter(c.get("window") for c in pct))
    topic_rx = re.compile(r"the given topic (.*?), the explantion")
    topics = [topic_rx.search(r["llm"]["user_prompt"]) for r in recs]
    out["parent_topic_calls"] = dict(collections.Counter((m.group(1) if m else "?") or "<empty>" for m in topics))

    # ---- lineage of the final pool ----
    parent_of = {}
    for r in recs:
        for c in r["candidates"]:
            if acc(c):
                parent_of.setdefault(c["expression"].strip(), r["parent_expression"].strip())
    canon_to_src = {}
    for r in recs:
        for c in r["candidates"]:
            if acc(c):
                canon_to_src.setdefault(canon(c["expression"], c.get("window")), c["expression"].strip())
        canon_to_src.setdefault(canon(r["parent_expression"]), r["parent_expression"].strip())
    def root(src):
        seen_ = set()
        while src in parent_of and src not in seen_:
            seen_.add(src)
            src = parent_of[src]
        return src, len(seen_)
    with open(os.path.join(run_dir, "pool_final.json")) as f:
        final = json.load(f)["exprs"]
    roots, depths, unmapped = collections.Counter(), [], 0
    for e in final:
        src = canon_to_src.get(canon(e))
        if src is None:
            unmapped += 1
            continue
        rt, dep = root(src)
        roots[rt] += 1
        depths.append(dep)
    out["final_pool_roots"] = roots.most_common(5)
    out["final_pool_n_roots"] = len(roots)
    out["final_pool_unmapped"] = unmapped
    out["final_pool_depth_hist"] = dict(collections.Counter(depths))
    out["final_pool_templates"] = collections.Counter(template(e) for e in final).most_common(5)
    out["final_pool_feat_share"] = freq(final, FEAT_RE)
    out["final_pool_op_share"] = dict(list(freq(final, OP_RE).items())[:10])
    # pool turnover
    with open(os.path.join(run_dir, "pool_1.json")) as f:
        first = set(canon(e) for e in json.load(f)["exprs"])
    out["pool1_survivors_in_final"] = len(first & set(canon(e) for e in final))
    out["final_canon"] = sorted(canon(e) for e in final)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag_dir", default="logs/unified/cn_2026.11-qlib-first_close-unified")
    ap.add_argument("--out", default="analysis/unified_trajectories.json")
    args = ap.parse_args()
    res = {}
    for done in sorted(glob.glob(os.path.join(args.tag_dir, "*.done"))):
        job = os.path.basename(done)[:-5]
        run_dir = open(done, encoding="utf-8").read().strip()
        print("analyzing", job, flush=True)
        res[job] = analyze_run(run_dir)
    # cross-seed overlap of final pools
    univs = collections.defaultdict(list)
    for job, r in res.items():
        univs[job.split("_")[1]].append(set(r["final_canon"]))
    res["_overlap"] = {u: {"pairwise_common": [len(a & b) for i, a in enumerate(s) for b in s[i+1:]],
                           "in_all": len(set.intersection(*s))} for u, s in univs.items()}
    allp = [set(r["final_canon"]) for j, r in res.items() if not j.startswith("_")]
    res["_overlap"]["all_9_runs"] = len(set.intersection(*allp))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, ensure_ascii=False, default=str)
    print("written", args.out)


if __name__ == "__main__":
    main()
