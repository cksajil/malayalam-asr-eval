"""Categorise the errors of one run over the dev set (Phase 0).

Input: a per-utterance CSV from the GPU kernel (hf_row, source, ref, hyp, dur, n_tokens, ...).
Scoring uses mlasr_eval.metrics / normalize (the repo's normalisation, unchanged).

WER attribution: every word-level substitution, deletion and insertion in the norm_ml alignment
is assigned to exactly one category, in priority order:
  encoding   - the two spans are equal after encoding canonicalisation (chillu forms, ൌ/ൗ,
               ZWJ/ZWNJ, NFC). Pronunciation is the same; the score is an artefact.
  split_join - the spans are equal once spaces are removed (word boundary error only).
  number     - either span contains a digit or a Malayalam number word.
  near_char  - substitution whose two spans are within one character edit (the same word
               with a single letter/sign wrong: real errors, but small).
  real_sub   - any other substitution.
  deletion   - word in the reference missing from the hypothesis (omission / truncation).
  insertion  - word in the hypothesis not in the reference.

CER attribution is per utterance (char-level edits are not split by span): an utterance is
assigned to the first matching class of: empty, loop, truncated, encoding_only, number,
other. Utterances are then summed by class, so the CER shares add to 100%.

Punctuation and whitespace are measured separately as raw-minus-norm WER (the normaliser removes
them before scoring).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import jiwer
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))

from mlasr_eval import metrics  # noqa: E402
from mlasr_eval.normalize import has_number, norm_ml, norm_raw  # noqa: E402

CAP = 444
TRUNC_RATIO = 0.5       # hypothesis has < half the reference's words
TRUNC_MIN_REF = 8       # ... and the reference is long enough for that to mean something
WORD_CHAR_NORM = re.compile(r"[‌‍]")
CHILLU_FINAL = {"ണ്": "ൺ", "ര്": "ർ", "ല്": "ൽ", "ള്": "ൾ"}   # word-final consonant+virama -> atomic chillu


def canon_encoding(s: str) -> str:
    """Canonical form for pronunciation-neutral encoding variants (applied after norm_ml)."""
    s = WORD_CHAR_NORM.sub("", unicodedata.normalize("NFC", s))
    s = s.replace("ൌ", "ൗ")
    words = []
    for w in s.split():
        for old, new in CHILLU_FINAL.items():
            if w.endswith(old):
                w = w[: -len(old)] + new
        words.append(w)
    return " ".join(words)


def edit1(a: str, b: str) -> bool:
    """True if a and b differ by at most one character insertion, deletion or substitution."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    if len(a) > len(b):
        a, b = b, a
    i = 0
    while i < len(a) and a[i] == b[i]:
        i += 1
    return a[i:] == b[i + 1:]


def classify_sub(r: str, h: str) -> str:
    if canon_encoding(r) == canon_encoding(h):
        return "encoding"
    if r.replace(" ", "") == h.replace(" ", ""):
        return "split_join"
    if has_number(r) or has_number(h):
        return "number"
    if edit1(r.replace(" ", ""), h.replace(" ", "")):
        return "near_char"
    return "real_sub"


def word_ops(ref: str, hyp: str):
    """Yield (op, ref_span, hyp_span, n_errors) for the word-level errors of two normalised strings.

    Adjacent non-equal alignment chunks form one cluster, so a split or join (which the aligner
    reports as substitute + delete, or insert + substitute) is seen as one span. Each yielded
    item carries the number of S+D+I edits it accounts for, so the counts add up to the WER.
    Clusters are classified as a whole when their spans are equal after removing spaces
    (split/join) or after encoding canonicalisation; otherwise each chunk is yielded on its own.
    """
    if not ref.strip():
        for w in hyp.split():
            yield "insertion", "", w, 1
        return
    out = jiwer.process_words(ref, hyp if hyp.strip() else "")
    rw, hw = ref.split(), hyp.split()
    clusters, cur = [], []
    for chunk in out.alignments[0]:
        if chunk.type == "equal":
            if cur:
                clusters.append(cur)
                cur = []
        else:
            cur.append(chunk)
    if cur:
        clusters.append(cur)
    for cl in clusters:
        r = " ".join(rw[cl[0].ref_start_idx:cl[-1].ref_end_idx])
        h = " ".join(hw[cl[0].hyp_start_idx:cl[-1].hyp_end_idx])
        n_err = sum(max(c.ref_end_idx - c.ref_start_idx, c.hyp_end_idx - c.hyp_start_idx) for c in cl)
        if len(cl) > 1 and (r.replace(" ", "") == h.replace(" ", "") or canon_encoding(r) == canon_encoding(h)):
            yield "sub", r, h, n_err
            continue
        for c in cl:
            cr = " ".join(rw[c.ref_start_idx:c.ref_end_idx])
            ch = " ".join(hw[c.hyp_start_idx:c.hyp_end_idx])
            k = max(c.ref_end_idx - c.ref_start_idx, c.hyp_end_idx - c.hyp_start_idx)
            if c.type == "substitute":
                yield "sub", cr, ch, k
            elif c.type == "delete":
                yield "deletion", cr, "", k
            elif c.type == "insert":
                yield "insertion", "", ch, k


def utterance_class(row) -> str:
    ref_n = len(norm_ml(row.ref).split())
    hyp_n = len(norm_ml(row.hyp).split())
    if norm_ml(row.ref) == norm_ml(row.hyp):
        return "exact"
    if not norm_ml(row.hyp):
        return "empty"
    if metrics.is_loop(norm_ml(row.hyp)):
        return "loop"
    if row.n_tokens >= CAP - 4:
        # Hit the decoder cap: the reference may need more tokens than the cap allows.
        return "cap_hit"
    if ref_n >= TRUNC_MIN_REF and hyp_n < TRUNC_RATIO * ref_n:
        return "truncated"
    if has_number(row.ref) or has_number(row.hyp):
        return "number"
    if canon_encoding(norm_ml(row.ref)) == canon_encoding(norm_ml(row.hyp)):
        return "encoding_only"
    return "other"


def analyse(df: pd.DataFrame):
    df = metrics.score(df)
    df["utt_class"] = [utterance_class(r) for r in df.itertuples()]
    recs = []
    for u, r in enumerate(df.itertuples()):
        for op, rs, hs, n in word_ops(norm_ml(r.ref), norm_ml(r.hyp)):
            if op == "sub":
                cat = classify_sub(rs, hs)
            else:
                cat = op
                if op == "deletion" and has_number(rs):
                    cat = "number"
            recs.append(dict(utt=u, hf_row=r.hf_row, source=r.source, op=op, cat=cat,
                             ref_span=rs, hyp_span=hs, n_err=n))
    ops = pd.DataFrame(recs)
    return df, ops


def summarise(df: pd.DataFrame, ops: pd.DataFrame) -> dict:
    total_n = df.norm_N.sum()
    total_err = int((df.norm_S + df.norm_D + df.norm_I).sum())
    out = {"n_clips": len(df), "ref_words": int(total_n), "errors": total_err,
           "WER": total_err / total_n, "CER": metrics.corpus_cer(df),
           "raw_WER": metrics.corpus_wer(df, "raw"), "norm_WER": metrics.corpus_wer(df, "norm")}
    out["punct_and_space_WER_pts"] = 100 * (out["raw_WER"] - out["norm_WER"])
    cats = ops.groupby("cat").n_err.sum().to_dict() if len(ops) else {}
    assert sum(cats.values()) == total_err, (sum(cats.values()), total_err)
    out["word_error_categories"] = {c: {"count": int(n), "WER_pts": 100 * n / total_n,
                                        "share_of_errors": n / total_err}
                                    for c, n in sorted(cats.items(), key=lambda x: -x[1])}
    cls = df.groupby("utt_class").agg(n=("norm_N", "size"), cE=("cE", "sum"), cN=("cN", "sum"))
    cls["CER_share"] = cls.cE / cls.cE.sum()
    out["cer_by_utterance_class"] = {k: {"clips": int(v.n), "CER_share": float(v.CER_share),
                                          "share_of_char_edits": float(v.CER_share)}
                                     for k, v in cls.iterrows()}
    out["per_source"] = {}
    for src, g in df.groupby("source"):
        o = ops[ops.source == src] if len(ops) else ops
        n_src = g.norm_N.sum()
        out["per_source"][src] = {
            "clips": len(g), "ref_words": int(n_src),
            "WER": float((g.norm_S + g.norm_D + g.norm_I).sum() / n_src),
            "CER": metrics.corpus_cer(g),
            "raw_WER": metrics.corpus_wer(g, "raw"),
            "WER_pts_by_cat": {c: 100 * n / n_src for c, n in o.groupby("cat").n_err.sum().items()} if len(o) else {},
            "truncated": int((g.utt_class == "truncated").sum()),
            "cap_hit": int((g.utt_class == "cap_hit").sum()),
            "loops": int((g.utt_class == "loop").sum()),
            "empty": int((g.utt_class == "empty").sum()),
        }
    srcs = list(out["per_source"].values())
    out["macro_WER_over_sources"] = sum(s["WER"] for s in srcs) / len(srcs)
    out["near_cap_clips"] = int((df.n_tokens >= CAP - 4).sum()) if "n_tokens" in df else None
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("per_utterance_csv")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--label", default="whisper-v2")
    a = ap.parse_args(argv)

    raw = pd.read_csv(a.per_utterance_csv, keep_default_na=False)
    df, ops = analyse(raw)
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)
    df.to_csv(outdir / f"{a.label}_scored.csv", index=False)
    ops.to_csv(outdir / f"{a.label}_word_ops.csv", index=False)
    summary = summarise(df, ops)
    summary["label"] = a.label
    (outdir / f"{a.label}_error_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=float))
    print(json.dumps({k: summary[k] for k in ("n_clips", "WER", "CER", "raw_WER", "norm_WER",
                                               "punct_and_space_WER_pts", "macro_WER_over_sources")},
                     ensure_ascii=False, indent=2))
    print("word error categories:")
    for c, v in summary["word_error_categories"].items():
        print(f"  {c:12s} n={v['count']:5d}  WER pts={v['WER_pts']:6.2f}  share={v['share_of_errors']:.1%}")
    print("CER by utterance class:")
    for c, v in summary["cer_by_utterance_class"].items():
        print(f"  {c:14s} clips={v['clips']:5d}  CER share={v['CER_share']:.1%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
