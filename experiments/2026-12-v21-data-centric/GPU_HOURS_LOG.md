# Kaggle GPU hours log (weekly quota: stop and ask before any plan above ~25 h in a week)

| Date (UTC) | Kernel / run | Purpose | Estimate (h) | Actual (h) | Cumulative this week (h) |
|---|---|---|---|---|---|
| 2026-12-02 | sajilck/v21-dev-infer-v2 v1 | Phase 0: failed at model load (gated HF repo), ~0 GPU h | ~0.3 | ~0 | ~0 |
| 2026-12-03 | sajilck/v21-dev-infer-v2 v2 | Phase 0: v2 greedy on the 2,453 dev clips (T4) | ~0.3 | ~1.6 (decode 88 min) | ~1.6 |
| 2026-12-03 | sajilck/v21-dev-infer-v2 v3-v5 | Phase 0 re-run pinned to 4.46.3; failed to save outputs (pin folder in working dir) or cancelled | ~1.6 | not measured (pin-folder download stalled) | ~1.6 |
| 2026-12-06 | sajilck/v21-dev-infer-v2 v7 | Phase 0 re-run, transformers 4.46.3, output dir fixed: identical to 5.20.2 run | ~1.6 | ~1.4 (decode 82 min) | ~3.0 |
| 2026-12-07 | sajilck/v21-train-audit-v2 v2 | Phase 2: v2 greedy on up to 2000 train rows per source (11,385 clips, est. ~6.5 h T4) | ~6.5 | pending | pending |
| 2026-12-07 | sajilck/v21-train-audit-v2 v4, v5 | Duplicate runs started by pushing the kernel repeatedly while fixing errors; outputs superseded by v6 | not estimated | unknown (check Kaggle run history) | unknown |
| 2026-12-07 | sajilck/v21-train-audit-v2 v6 | Phase 2 train audit, resumed from a 4,800-row checkpoint; 11,385 rows complete | 6.5 | ~3.5 (decode 2.8 h this session + earlier errored session ~1.2 h) | ~3.5 + v4/v5 |
