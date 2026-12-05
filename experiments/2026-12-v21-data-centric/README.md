# Whisper v2.1: data-centric WER reduction (Roadmap 16)

Goal: beat `sajilck/whisper-small-malayalam-v2` (v2) by improving labels, data and training,
not the architecture. v2.1 is released only if it wins on the 231 final clips with a
paired-bootstrap 95% CI that excludes 0.

## Rules that shape every step

- All compute runs on Kaggle (GPU kernels, dataset versions). No local training or inference.
- The 231 final clips (`results/balanced231/manifest.csv`) are touched once per candidate, at Phase 4.
- Dev set = `own_corpus_test_clean.csv` rows not in the 231 clips (2,453 rows). All decisions use dev.
- v2 is scored on the same normalisation, greedy decoding and `max_new_tokens=444`.

## Dev set

| Item | Value |
|---|---|
| Rows | 2,453 (shrutilipi 2,304; indictts 76; commonvoice 73) |
| Membership | clean CSV minus the 231 clips, matched on `mlasr_eval.normalize.match_key` |
| Row list | `data/dev_manifest.csv` (clean CSV row number, source, text) |
| Checksum | `data/dev_checksum.txt`: sha256 over the sorted match-keys; the kernel asserts it |
| Coverage gap | IMaSC (44), OpenSLR63 (32) and SMC (5) are fully used by the 231 clips, so dev has no rows for them. Decisions on those sources rest on the final set alone; report per source and as a macro average over the three dev sources. |

## Phases

| Phase | Status | Doc |
|---|---|---|
| 0 Dev set + error analysis | done (dev WER 29.2%, CER 5.04%) | `docs/v2.1_error_analysis.md` |
| 1 canonicalise() | not started | |
| 2 Noisy-label audit | not started | |
| 3 Ablations | not started | |
| 4 Final test + exports | not started | |
| 5 Write-up drafts | not started | |

## Reproduce Phase 0

```bash
# 1. Build the dev manifest and checksum (local, CPU only)
python3 experiments/2026-12-v21-data-centric/scripts/build_dev.py
# 2. Kaggle inputs: private dataset sajilck/mal-v21-phase0-inputs (mlasr_eval package,
#    own_corpus_test_clean.csv, balanced231_manifest.csv)
kaggle datasets version -p <inputs dir> -m "<message>"
# 3. GPU inference kernel (v2 on dev)
kaggle kernels push -p experiments/2026-12-v21-data-centric/kaggle/infer_dev
kaggle kernels status sajilck/v21-dev-infer-v2
kaggle kernels output sajilck/v21-dev-infer-v2 -p experiments/2026-12-v21-data-centric/results/v2_dev
# 4. Categorise the errors (local, CPU only)
python3 experiments/2026-12-v21-data-centric/scripts/error_analysis.py \
  experiments/2026-12-v21-data-centric/results/v2_dev/whisper-v2_per_utterance.csv \
  --out experiments/2026-12-v21-data-centric/results/v2_dev_analysis --label whisper-v2
```
