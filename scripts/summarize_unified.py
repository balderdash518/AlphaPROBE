"""Summarize unified runs: learning curve at 500/1500/3000 candidates, tokens, time, final pool.

    .venv/Scripts/python.exe scripts/summarize_unified.py [logs/unified/<tag>] [--out summary.csv]

Reads each finished job's log dir (from logs/unified/<tag>/<job>.done) and its curve.jsonl.
A checkpoint is the training-period IC of the pool after the first iteration whose cumulative
candidate count reaches the mark (iterations hold ~75 candidates, so the mark can be overshot).
"""
import argparse
import glob
import json
import os

import pandas as pd

MARKS = (500, 1500, 3000)


def load_curve(run_dir):
    path = os.path.join(run_dir, "curve.jsonl")
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def summarize(tag_dir):
    rows = []
    for done in sorted(glob.glob(os.path.join(tag_dir, "*.done"))):
        job = os.path.basename(done)[:-5]
        with open(done, encoding="utf-8") as f:
            run_dir = f.read().strip()
        curve = load_curve(run_dir)
        if not curve:
            continue
        row = {"job": job, "run_dir": run_dir, "iterations": curve[-1]["iteration"],
               "candidates": curve[-1]["candidates_total"], "llm_calls": curve[-1]["llm_calls_total"],
               "input_tokens": sum(c["input_tokens"] for c in curve), "output_tokens": sum(c["output_tokens"] for c in curve),
               "wall_h": round(sum(c["wall_s"] for c in curve) / 3600, 2), "cpu_h": round(sum(c["cpu_s"] for c in curve) / 3600, 2),
               "pool_size": curve[-1]["pool_size"]}
        for mark in MARKS:
            hit = next((c for c in curve if c["candidates_total"] >= mark), None)
            row[f"ic@{mark}"] = None if hit is None else hit["combined_ic"]
            row[f"best_single@{mark}"] = None if hit is None else hit["best_single_ic"]
            row[f"n@{mark}"] = None if hit is None else hit["candidates_total"]
        meta_path = os.path.join(run_dir, "run_meta.jsonl")
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as f:
                metas = [json.loads(line) for line in f if line.strip()]
            row.update(model=metas[0]["llm"]["model"], first_start=metas[0]["time"], starts=len(metas),
                       git_commit=metas[-1]["git_commit"], git_dirty=any(m["git_dirty"] for m in metas),
                       data=metas[-1].get("data_version"), export=metas[-1].get("data_export"),
                       data_source=(metas[-1].get("data_source") or "").replace("\n", " | "))
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tag_dir", nargs="?", default=None)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    tag_dirs = [args.tag_dir] if args.tag_dir else sorted(glob.glob("logs/unified/*"))
    for tag_dir in tag_dirs:
        df = summarize(tag_dir)
        print(f"== {tag_dir}: {len(df)} finished run(s)")
        if len(df):
            with pd.option_context("display.width", 250, "display.max_columns", 40):
                print(df.drop(columns=["run_dir", "data_source"], errors="ignore").to_string(index=False))
            if args.out:
                df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
