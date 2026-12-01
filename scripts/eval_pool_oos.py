"""Out-of-sample check of the unified AlphaPROBE runs (analysis only, does not touch the runs).

For every finished run in logs/unified/<tag>/*.done this evaluates, on the train / valid / test periods:
  * the pool after iterations 1, 5, 10, 20, 30, 40 (pool_<k>.json), combined the same way as curve.jsonl:
    weights = each factor's signed train-period IC, factors normalized per day;
  * the seed pool (the 29 INITIAL_EXPR of train_new_work.py, %d = 10), combined the same way;
  * every factor of the final pool on its own (train IC sign vs valid / test IC sign).

    .venv/Scripts/python.exe scripts/eval_pool_oos.py [--tag_dir logs/unified/<tag>] [--out analysis/unified_oos.json]

Uses QLIB_PATH_CN like run_unified.sh (ALPHADATA_ROOT/exports/cn_2026.11/qlib-first_close by default).
Label: Ref(close,-20)/close-1, as in training. Daily Pearson IC, mean over days.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from alphagen.data.expression import *  # noqa: F401,F403
from alphagen.data.tree import ExpressionParser
from alphagen.utils.correlation import batch_pearsonr
from alphagen.utils.pytorch_utils import masked_mean_std
from alphagen_generic.features import *  # noqa: F401,F403
from alphagen_qlib.stock_data import StockData

PERIODS = {"train": ("2016-01-01", "2020-12-31"), "valid": ("2021-01-01", "2021-12-31"),
           "test": ("2022-01-01", "2025-12-31")}
POOL_ITERS = (1, 5, 10, 20, 30, 40)


def normalize(v):
    mean, std = masked_mean_std(v)
    v = (v - mean[:, None]) / std[:, None]
    v[torch.isnan(v)] = 0.0
    return v


def seed_exprs():
    import ast
    src = open(os.path.join(os.path.dirname(__file__), "..", "train_new_work.py"), encoding="utf-8").read()
    start = src.index("INITIAL_EXPR = [")
    end = src.index("\n]\n", start) + 2
    return [e.replace("%d", "10") for e, _, _ in ast.literal_eval(src[start + len("INITIAL_EXPR = "):end])]


class Evaluator:
    def __init__(self, instruments, qlib_path, device):
        self.parser = ExpressionParser()
        target = Ref(close, -20) / close - 1
        self.data, self.target = {}, {}
        for p, (s, e) in PERIODS.items():
            d = StockData(instrument=instruments, start_time=s, end_time=e, qlib_path=qlib_path, device=device)
            self.data[p] = d
            self.target[p] = normalize(target.evaluate(d))
        self.cache = {}

    def values(self, expr, period):
        key = (expr, period)
        if key not in self.cache:
            e = self.parser.parse(expr)
            self.cache[key] = normalize(e.evaluate(self.data[period]))
        return self.cache[key]

    def daily_ic(self, value, period):
        return batch_pearsonr(value, self.target[period])

    def single(self, expr):
        out = {}
        for p in PERIODS:
            try:
                out[p] = float(self.daily_ic(self.values(expr, p), p).mean())
            except Exception as exc:  # unparseable or out of range
                out[p] = None
                out["error"] = repr(exc)[:200]
        return out

    def combined(self, exprs):
        singles = {e: self.single(e) for e in exprs}
        ok = [e for e in exprs if all(singles[e][p] is not None for p in PERIODS)]
        w = {e: singles[e]["train"] for e in ok}
        res = {"n": len(ok)}
        for p in PERIODS:
            combo = normalize(sum(self.values(e, p) * w[e] for e in ok))
            ics = self.daily_ic(combo, p)
            res[p] = float(ics.mean())
            res[p + "_icir"] = float(ics.mean() / (ics.std() + 1e-12))
        return res, singles


def load_pool(path):
    with open(path) as f:
        return [e.replace(" ", "").replace("1e-06", "0.000001") for e in json.load(f)["exprs"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag_dir", default="logs/unified/cn_2026.11-qlib-first_close-unified")
    ap.add_argument("--out", default="analysis/unified_oos.json")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    qlib_path = os.environ.get("QLIB_PATH_CN") or os.path.join(
        os.environ["ALPHADATA_ROOT"], "exports", "cn_2026.11", "qlib-first_close")

    runs = {}
    for done in sorted(glob.glob(os.path.join(args.tag_dir, "*.done"))):
        job = os.path.basename(done)[:-5]
        runs[job] = open(done, encoding="utf-8").read().strip()
    by_univ = {}
    for job, run_dir in runs.items():
        by_univ.setdefault(job.split("_")[1], []).append((job, run_dir))

    result = {}
    if os.path.exists(args.out):
        result = json.load(open(args.out))
    for univ, jobs in by_univ.items():
        if all(j in result for j, _ in jobs) and f"seed_pool_{univ}" in result:
            continue
        print(f"== {univ}: loading data", flush=True)
        ev = Evaluator(univ, qlib_path, args.device)
        res, _ = ev.combined([e.replace(" ", "") for e in seed_exprs()])
        result[f"seed_pool_{univ}"] = res
        print("seed pool", res, flush=True)
        for job, run_dir in jobs:
            out = {"curve": {}}
            for k in POOL_ITERS:
                path = os.path.join(run_dir, f"pool_{k}.json")
                if os.path.exists(path):
                    out["curve"][k], _ = ev.combined(load_pool(path))
            _, singles = ev.combined(load_pool(os.path.join(run_dir, "pool_final.json")))
            out["final_singles"] = singles
            result[job] = out
            print(job, {k: (round(v["train"], 4), round(v["valid"], 4), round(v["test"], 4))
                        for k, v in out["curve"].items()}, flush=True)
            ev.cache.clear()
            os.makedirs(os.path.dirname(args.out), exist_ok=True)
            json.dump(result, open(args.out, "w"), indent=1)
        del ev
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
