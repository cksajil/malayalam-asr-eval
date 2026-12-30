"""Score a hypothesis file produced on Kaggle and write it in the leaderboard's results layout.

Some engines run on Kaggle rather than on the laptop (the brief keeps all inference off the laptop).
Their kernels write one CSV with hf_row, source, ref, dur, hyp, total_s, n_tokens. This module checks
that CSV against the prepared manifest, then scores it with the same metrics code as `run`, and writes
results/<subset>/<run>/per_utterance.csv and summary.json, so `report` picks it up unchanged.

    python -m mlasr_eval.ingest --csv tinyasr-ml_231_per_utterance.csv --model tinyasr-ml \\
        --subset balanced231 --run-info tinyasr-ml_231_run_info.json --results results
"""
from __future__ import annotations

import argparse
import json
import os
import time

import pandas as pd

from . import metrics
from .models import MODELS

REQUIRED = ["hf_row", "source", "ref", "dur", "hyp", "total_s"]


def ingest(csv_path: str, name: str, subset: str, results_dir: str = "results", run_info: dict | None = None,
           run_name: str | None = None, expected_rows: int | None = None) -> dict:
    spec = MODELS[name]
    df = pd.read_csv(csv_path, keep_default_na=False)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} lacks columns {missing}")
    if df.hf_row.duplicated().any():
        raise ValueError(f"{csv_path} has duplicate hf_row values")
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"{csv_path} has {len(df)} rows, expected {expected_rows}")

    res = df[REQUIRED].copy()
    res["hyp"] = res.hyp.astype(str)
    res["n_tokens"] = -1
    res["rtf"] = res.total_s / res.dur
    res["near_cap"] = False
    res = metrics.score(res)

    run = run_name or name
    out_dir = os.path.join(results_dir, subset, run)
    os.makedirs(out_dir, exist_ok=True)
    info = run_info or {}
    audio_s = float(res.dur.sum())
    decode_s = float(res.total_s.sum())
    summary = {
        "model": run, "registry_entry": name, "model_id": spec["model_id"], "role": spec.get("role"),
        "params": spec.get("params"), "subset": subset, "overlap_note": spec.get("overlap"), "overrides": None,
        "overall": metrics.summarise(res), "per_source": metrics.per_source(res),
        "speed": {"load_s": None, "cold_first_clip_s": None, "warmup_calls": 0, "peak_rss_MB": None,
                  "max_tokens_seen": None, "clips_at_max_tokens": None,
                  "audio_s": round(audio_s, 1), "decode_s": round(decode_s, 1),
                  "rtfx": round(audio_s / decode_s, 2) if decode_s else None},
        "adapter": {"family": spec["adapter"], **info.get("decoding", {})},
        "hardware": {"kaggle_run": info.get("tag"), "threads": info.get("threads"),
                     "note": "run on Kaggle CPU, not the laptop; speed not comparable with local runs"},
        "date": time.strftime("%Y-%m-%d"),
        "session": "kaggle",
        "warnings": [],
        "ingested_from": os.path.basename(csv_path),
    }
    res.to_csv(os.path.join(out_dir, "per_utterance.csv"), index=False)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mlasr_eval.ingest")
    ap.add_argument("--csv", required=True)
    ap.add_argument("--model", required=True, help="registry entry name")
    ap.add_argument("--subset", default="balanced231")
    ap.add_argument("--run", default=None, help="results folder name (default: the registry name)")
    ap.add_argument("--run-info", default=None, help="run_info.json written by the Kaggle kernel")
    ap.add_argument("--results", default="results")
    ap.add_argument("--expected-rows", type=int, default=None)
    a = ap.parse_args(argv)
    info = json.load(open(a.run_info)) if a.run_info else None
    s = ingest(a.csv, a.model, a.subset, a.results, info, a.run, a.expected_rows)
    o = s["overall"]
    print(f"[{a.run or a.model}] WER {100 * o['WER']:.1f}%  CER {100 * o['CER']:.1f}%  n={o['n_clips']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
