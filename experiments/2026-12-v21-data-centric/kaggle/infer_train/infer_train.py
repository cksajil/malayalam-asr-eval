"""Kaggle GPU kernel, Phase 2: v2 greedy transcripts for a sample of train rows (label audit).

Same decoding as the dev run (FP32, greedy, batch 1, max_new_tokens=444, transformers 4.46.3).
Rows are sampled per source (up to N_PER_SOURCE, seed 42) from the 30 train shards. Only the
sampled rows' audio is read: the shards are opened over HTTP and parquet row groups are read on demand.
Outputs in /kaggle/working: train_audit_per_utterance.csv (resumable), train_audit_sample.csv, run info.
"""
import glob
import json
import os
import subprocess
import sys
import time

N_PER_SOURCE = 2000
SEED = 42
MODEL_ID = "sajilck/whisper-small-malayalam-v2"
MAX_NEW_TOKENS = 444
CHECKPOINT_EVERY = 100
TRANSFORMERS_PIN = "4.46.3"
PIN_DIR = "/tmp/tf_pin"  # outside /kaggle/working so it is not downloaded as kernel output
DATASET = "datasets/sajilck/malayalam-asr-corpus"

roots = glob.glob("/kaggle/input/**/mlasr_eval/__init__.py", recursive=True)
if roots:
    ROOT = os.path.dirname(os.path.dirname(roots[0]))
else:
    import zipfile
    zips = glob.glob("/kaggle/input/**/mlasr_eval.zip", recursive=True)
    ROOT = "/kaggle/working/pkg"
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(ROOT)
sys.path.insert(0, ROOT)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", PIN_DIR, "--no-deps",
                f"transformers=={TRANSFORMERS_PIN}", "tokenizers==0.20.3",
                "huggingface_hub>=0.23.2,<1.0"], check=True)
sys.path.insert(0, PIN_DIR)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from huggingface_hub import HfFileSystem  # noqa: E402
from transformers import GenerationConfig, WhisperForConditionalGeneration, WhisperProcessor  # noqa: E402

if transformers.__version__ != TRANSFORMERS_PIN:
    raise RuntimeError(f"transformers {transformers.__version__} loaded, expected {TRANSFORMERS_PIN}")

from mlasr_eval.data import SR, decode_audio  # noqa: E402

WORK = "/kaggle/working"
os.makedirs(WORK, exist_ok=True)
SAMPLE_CSV = os.path.join(WORK, "train_audit_sample.csv")
OUT_CSV = os.path.join(WORK, "train_audit_per_utterance.csv")
INFO = os.path.join(WORK, "train_audit_run_info.json")
t0 = time.time()

fs = HfFileSystem(token=os.environ.get("HF_TOKEN"))
shards = sorted(fs.glob(f"{DATASET}/data/train-*.parquet"))
assert len(shards) == 30, len(shards)

# 1. Metadata for every row (text and source only): cheap column reads.
meta = []
for shard in shards:
    with fs.open(shard, "rb") as f:
        pf = pq.ParquetFile(f)
        t = pf.read(columns=["sentence", "source"]).to_pandas()
    t["shard"] = os.path.basename(shard)
    t["row"] = np.arange(len(t))
    meta.append(t)
meta = pd.concat(meta, ignore_index=True)
print(f"train rows: {len(meta)}  sources: {meta.source.value_counts().to_dict()}", flush=True)

# 2. Sample: up to N_PER_SOURCE per source, seed 42, in (shard, row) order.
parts = []
for src, g in meta.groupby("source", sort=True):
    parts.append(g.sample(min(len(g), N_PER_SOURCE), random_state=SEED))
sample = pd.concat(parts).sort_values(["shard", "row"]).reset_index(drop=True)
sample.to_csv(SAMPLE_CSV, index=False)
print(f"sample: {len(sample)} rows  {sample.source.value_counts().to_dict()}", flush=True)

# 3. Resume: rows already transcribed are skipped. A previous session's checkpoint is attached as
# the dataset sajilck/mal-v21-train-audit-partial; copy it in so its rows count as done.
if not os.path.exists(OUT_CSV):
    prev = glob.glob("/kaggle/input/**/train_audit_per_utterance.csv", recursive=True)
    if prev:
        import shutil
        shutil.copy(prev[0], OUT_CSV)
        print(f"resuming from {prev[0]}", flush=True)
done = pd.read_csv(OUT_CSV, keep_default_na=False) if os.path.exists(OUT_CSV) else None
rows = done.to_dict("records") if done is not None else []
done_keys = {(r["shard"], int(r["row"])) for r in rows}

# 4. Model, same patch as the dev run.
device = "cuda" if torch.cuda.is_available() else "cpu"
# The HF repo is gated and the kernel has no token: load the attached 10k-step checkpoint.
local_ckpts = glob.glob("/kaggle/input/**/whisper-small-malayalam-v2/checkpoint-10000/model.safetensors", recursive=True)
assert local_ckpts, "v2 checkpoint not attached"
MODEL_SRC = os.path.dirname(local_ckpts[0])
processor = WhisperProcessor.from_pretrained(MODEL_SRC)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_SRC, torch_dtype=torch.float32).eval().to(device)
gc = model.generation_config
if not getattr(gc, "lang_to_id", None):
    ref = GenerationConfig.from_pretrained("openai/whisper-small")
    for attr in ("lang_to_id", "task_to_id", "no_timestamps_token_id", "is_multilingual", "decoder_start_token_id"):
        if getattr(ref, attr, None) is not None:
            setattr(gc, attr, getattr(ref, attr))
gc.forced_decoder_ids = None
model.config.forced_decoder_ids = None
special_ids = set(processor.tokenizer.all_special_ids)
print(f"model loaded on {device}", flush=True)

# 5. Read audio shard by shard (only sampled rows), transcribe in (shard, row) order.
todo = sample[[(s, r) not in done_keys for s, r in zip(sample["shard"], sample["row"])]]
t_run = time.time()
n_done = len(rows)
for shard, g in todo.groupby("shard", sort=True):
    # The HF CDN sometimes times out mid-read: retry the whole shard read a few times.
    for attempt in range(1, 6):
        try:
            with fs.open(f"{DATASET}/data/{shard}", "rb") as f:
                pf = pq.ParquetFile(f)
                # Row groups that hold at least one sampled row.
                bounds = np.cumsum([pf.metadata.row_group(i).num_rows for i in range(pf.num_row_groups)])
                starts = np.concatenate([[0], bounds[:-1]])
                needed = [i for i in range(pf.num_row_groups)
                          if ((g.row >= starts[i]) & (g.row < bounds[i])).any()]
                tbl = pf.read_row_groups(needed, columns=["audio"]).to_pandas()
                first_row = int(starts[needed[0]])
            break
        except Exception as e:  # network errors from the HF CDN
            print(f"read failed for {shard} (attempt {attempt}): {e}", flush=True)
            if attempt == 5:
                raise
            time.sleep(30 * attempt)
    for r in g.itertuples():
        audio = tbl.audio.iloc[int(r.row) - first_row]
        wav = decode_audio(audio)
        long_form = len(wav) > 30 * SR
        if long_form:
            feats = processor(wav, sampling_rate=SR, return_tensors="pt", truncation=False,
                              padding="longest", return_attention_mask=True)
            extra = dict(attention_mask=feats.attention_mask, return_timestamps=True)
        else:
            feats = processor(wav, sampling_rate=SR, return_tensors="pt")
            extra = {}
        t1 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(feats.input_features.to(device), language="ml", task="transcribe",
                                 max_new_tokens=MAX_NEW_TOKENS, num_beams=1, do_sample=False, **extra)
        dt = time.perf_counter() - t1
        seq = out.sequences if hasattr(out, "sequences") else out
        n_tokens = sum(1 for i in seq[0].tolist() if i not in special_ids)
        hyp = processor.batch_decode(seq, skip_special_tokens=True)[0].strip()
        rows.append({"shard": shard, "row": int(r.row), "source": r.source, "label": r.sentence,
                     "hyp": hyp, "dur": len(wav) / SR, "n_tokens": n_tokens,
                     "total_s": dt, "long_form": long_form})
        n_done += 1
        if n_done % CHECKPOINT_EVERY == 0 or n_done == len(sample):
            pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
            print(f"{n_done}/{len(sample)}  {(time.time() - t_run) / 60:.1f} min", flush=True)
    del tbl

pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
info = {"model_src": MODEL_SRC, "n_rows": len(rows), "n_per_source_cap": N_PER_SOURCE, "seed": SEED, "model_id": MODEL_ID,
        "transformers": transformers.__version__, "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
        "decode_seconds": round(time.time() - t_run, 1), "total_seconds": round(time.time() - t0, 1),
        "source_counts": sample.source.value_counts().to_dict(),
        "clips_at_max_tokens": int(sum(1 for r in rows if r["n_tokens"] >= MAX_NEW_TOKENS - 4))}
with open(INFO, "w") as f:
    json.dump(info, f, ensure_ascii=False, indent=2)
print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
