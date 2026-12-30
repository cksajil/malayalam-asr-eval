# Phase 2: train-label audit (v2 transcripts vs train labels)

Run: `sajilck/v21-train-audit-v2`, version 6 (complete). 11,385 train rows: up to 2,000 per source,
seed 42. Same decoding as the dev run. Scored on canonical text (`norm_canon`) for both label and hypothesis.

## Flags (CER after canonicalisation)

| Source | n | Pooled CER % | Mean per-clip CER | CER >0.3 | CER >0.5 | CER >0.7 |
|---|---|---|---|---|---|---|
| shrutilipi | 2000 | 3.42 | 0.026 | 10 | 0 | 0 |
| imasc | 2000 | 0.92 | 0.009 | 0 | 0 | 0 |
| indictts | 2000 | 1.48 | 0.013 | 0 | 0 | 0 |
| commonvoice | 2000 | 2.56 | 0.024 | 11 | 1 | 1 |
| openslr63 | 2000 | 2.30 | 0.023 | 3 | 2 | 1 |
| smc | 1385 | 2.82 | 0.027 | 11 | 0 | 0 |
| **all** | **11385** | **2.23** | | **35** | **3** | **2** |

## The audit is biased toward agreement

Pooled CER on train labels is 2.23%, against 5.03% on the dev set (same model, same canonical scoring).
v2 was trained on these train rows, so it reproduces many labels that a model that had not seen them would
dispute. Errors in the labels can therefore go unflagged. The flags above are a lower bound.
Reviewer rows (`top10_by_source.md`) still show clear model errors in shrutilipi, which the model does not
memorise completely.

## Label-format issue found

Three openslr63 train labels contain annotation tags: `ജി_letter-en പി_letter-en എസ്_letter-en സിഗ്നൽ ...`
(the tags are in the label, not in the audio). They are the only tagged labels in train or test.

## Review rows

`top10_by_source.md` lists the 10 highest-CER rows per source (including sources with no flag). Labels for
each row (label wrong / audio bad / model error) are needed before a threshold is chosen.
