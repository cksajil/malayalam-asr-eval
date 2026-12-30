"""The canonical view must match malayalam-text-normaliser's default canonicalise() exactly.

The parity test runs when the normaliser package is installed (pip install -e <normaliser clone>)
and is skipped otherwise.
"""
import csv
from pathlib import Path

import pytest

from mlasr_eval.canonical import canonical
from mlasr_eval.metrics import score
from mlasr_eval.normalize import norm_canon, norm_ml

ZWJ, ZWNJ = "‍", "‌"

CASES = [
    ("ഞാന്" + ZWJ, "ഞാൻ"),
    ("താള്" + ZWJ, "താൾ"),
    ("ഒഴുകിവന്നാല്" + ZWJ + ZWJ, "ഒഴുകിവന്നാൽ"),
    ("പ്രവര്" + ZWJ + "ത്തിക്കുന്ന", "പ്രവര്ത്തിക്കുന്ന"),
    ("കുടിയേറിയവരാണ്" + ZWNJ, "കുടിയേറിയവരാണ്"),
    ("ആണ്", "ആണ്"),
]


@pytest.mark.parametrize("raw,expected", CASES)
def test_canonical_examples(raw, expected):
    assert canonical(raw) == expected


def test_norm_canon_equals_norm_ml_of_canonical():
    s = "ഞാന്" + ZWJ + " പോയി 15"
    assert norm_canon(s) == norm_ml(canonical(s))


def test_canonical_view_scores_zwj_variant_as_match():
    import pandas as pd
    df = pd.DataFrame({"ref": ["ഞാന്" + ZWJ + " പോയി"], "hyp": ["ഞാൻ പോയി"], "source": ["x"], "dur": [1.0]})
    assert score(df, canonical=True).norm_S.sum() + score(df, canonical=True).norm_D.sum() == 0
    # norm_ml already folds this variant, so the headline view agrees (no change from 0.2.0).
    assert score(df).norm_S.sum() + score(df).norm_D.sum() == 0


def test_parity_with_normaliser_package():
    cn = pytest.importorskip("malayalam_normaliser")
    rules = ("chillu_final", "joiners")
    samples = [raw for raw, _ in CASES]
    dev = Path(__file__).resolve().parents[1] / "experiments/2026-12-v21-data-centric/data/dev_manifest.csv"
    if dev.exists():
        with open(dev, encoding="utf8") as f:
            samples += [row["text"] for row in csv.DictReader(f)]
    for s in samples:
        assert canonical(s) == cn.canonicalise(s, rules=rules), s
