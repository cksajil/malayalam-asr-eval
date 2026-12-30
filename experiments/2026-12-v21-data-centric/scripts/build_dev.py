"""Rebuild data/dev_manifest.csv and data/dev_checksum.txt from the repo's own files (CPU only)."""
import hashlib
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from mlasr_eval.normalize import match_key  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "data"
clean = pd.read_csv(ROOT / "own_corpus_test_clean.csv")
man = pd.read_csv(ROOT / "results" / "balanced231" / "manifest.csv")
mset = set(man.sentence.map(match_key))
clean["clean_row"] = range(len(clean))
dev = clean[~clean.text.map(match_key).isin(mset)][["clean_row", "source", "text"]].reset_index(drop=True)
assert len(dev) == 2453, len(dev)
sha = hashlib.sha256("\n".join(sorted(dev.text.map(match_key))).encode("utf-8")).hexdigest()
dev.to_csv(OUT / "dev_manifest.csv", index=False)
(OUT / "dev_checksum.txt").write_text(
    f"sha256(sorted match_key sentences, \\n-joined) = {sha}\nrows = {len(dev)}\n")
print(len(dev), sha)
