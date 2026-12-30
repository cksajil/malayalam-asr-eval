"""Kaggle GPU kernel: run a Whisper checkpoint over the v2.1 dev set (greedy, FP32, 444 tokens).

Decoding matches mlasr_eval.adapters.hf_whisper.HFWhisper exactly (batch size 1, greedy,
language="ml", task="transcribe", max_new_tokens=444, FP32), so the hypotheses are
comparable with the published v2 run. The dev split is rebuilt here from the HF test split
and checked against the locally computed checksum before any audio is decoded.

Outputs (in /kaggle/working): <tag>_per_utterance.csv (resumable), <tag>_run_info.json.
Scoring is done locally with mlasr_eval.metrics on the CSV.
"""
import glob
import hashlib
import json
import os
import sys
import time

INPUT_GLOB = "/kaggle/input/**/mlasr_eval/__init__.py"
MODEL_ID = os.environ.get("MODEL_ID", "sajilck/whisper-small-malayalam-v2")
TAG = os.environ.get("RUN_TAG", "whisper-v2-tf4463")
MAX_NEW_TOKENS = 444
CHECKPOINT_EVERY = 100
EXPECTED_DEV_ROWS = 2453
EXPECTED_SHA = "46915b890988150ac6f83ea62626c70d37424ff7956c8e86d47046a710f24c1b"

roots = glob.glob(INPUT_GLOB, recursive=True)
if roots:
    ROOT = os.path.dirname(os.path.dirname(roots[0]))
else:
    # Kaggle does not always unpack a zipped dataset: extract the package ourselves.
    import zipfile
    zips = glob.glob("/kaggle/input/**/mlasr_eval.zip", recursive=True)
    if not zips:
        raise FileNotFoundError("mlasr_eval package not found under /kaggle/input")
    ROOT = "/kaggle/working/pkg"
    with zipfile.ZipFile(zips[0]) as z:
        z.extractall(ROOT)
sys.path.insert(0, ROOT)

# Pin the library version behind the published v2 numbers (transformers 4.46.3). Kaggle ships
# a newer transformers, so install the pin into a private folder and put it first on sys.path.
import subprocess  # noqa: E402

TRANSFORMERS_PIN = "4.46.3"
PIN_DIR = "/tmp/tf_pin"  # outside /kaggle/working so it is not downloaded as kernel output
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--target", PIN_DIR, "--no-deps",
                f"transformers=={TRANSFORMERS_PIN}", "tokenizers==0.20.3",
                "huggingface_hub>=0.23.2,<1.0"], check=True)
sys.path.insert(0, PIN_DIR)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402

if transformers.__version__ != TRANSFORMERS_PIN:
    raise RuntimeError(f"transformers {transformers.__version__} loaded, expected {TRANSFORMERS_PIN}")
from transformers import GenerationConfig, WhisperForConditionalGeneration, WhisperProcessor  # noqa: E402

from mlasr_eval.data import SR, clean_pool, decode_audio, load_test_split  # noqa: E402
from mlasr_eval.normalize import match_key  # noqa: E402

WORK = "/kaggle/working"
os.makedirs(WORK, exist_ok=True)
out_csv = os.path.join(WORK, f"{TAG}_per_utterance.csv")
info_path = os.path.join(WORK, f"{TAG}_run_info.json")


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


t0 = time.time()
clean = pd.read_csv(find("own_corpus_test_clean.csv"))
man231 = pd.read_csv(find("balanced231_manifest.csv"))

test = load_test_split(token=os.environ.get("HF_TOKEN"))
pool = clean_pool(test, clean)
del test
dev = pool[~pool.hf_row.isin(man231.hf_row)].copy().sort_values("hf_row").reset_index(drop=True)

keys = sorted(dev.sentence.map(match_key))
sha = hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()
print(f"dev rows: {len(dev)}  sha256: {sha}", flush=True)
if len(dev) != EXPECTED_DEV_ROWS or sha != EXPECTED_SHA:
    raise AssertionError(f"dev split mismatch: {len(dev)} rows, sha {sha}; expected "
                         f"{EXPECTED_DEV_ROWS} rows, sha {EXPECTED_SHA}")
print(dev.source.value_counts().to_string(), flush=True)

done = pd.read_csv(out_csv, keep_default_na=False) if os.path.exists(out_csv) else None
rows = done.to_dict("records") if done is not None else []
if rows:
    print(f"resuming at {len(rows)}/{len(dev)}", flush=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
# The HF repo is gated and the kernel has no token, so load the 10k-step checkpoint from the
# attached Kaggle dataset sajilck/mal-whisper-v2-model when it is present.
local_ckpts = glob.glob("/kaggle/input/**/whisper-small-malayalam-v2/checkpoint-10000/model.safetensors", recursive=True)
MODEL_SRC = os.path.dirname(local_ckpts[0]) if local_ckpts else MODEL_ID
print(f"loading weights from {MODEL_SRC}", flush=True)
processor = WhisperProcessor.from_pretrained(MODEL_SRC)
model = WhisperForConditionalGeneration.from_pretrained(MODEL_SRC, torch_dtype=torch.float32).eval().to(device)
gc = model.generation_config
patched_from = None
if not getattr(gc, "lang_to_id", None):
    # Same patch as HFWhisper.load: borrow language tables from the matching OpenAI checkpoint.
    base = "openai/whisper-small"
    ref = GenerationConfig.from_pretrained(base)
    for attr in ("lang_to_id", "task_to_id", "no_timestamps_token_id", "is_multilingual",
                 "decoder_start_token_id"):
        if getattr(ref, attr, None) is not None:
            setattr(gc, attr, getattr(ref, attr))
    patched_from = base
gc.forced_decoder_ids = None
model.config.forced_decoder_ids = None
special_ids = set(processor.tokenizer.all_special_ids)
print(f"model on {device}, load {time.time() - t0:.0f}s", flush=True)

t_run = time.time()
for k in range(len(rows), len(dev)):
    r = dev.iloc[k]
    wav = decode_audio(r.audio)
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
    ids = seq[0].tolist()
    n_tokens = sum(1 for i in ids if i not in special_ids)
    text = processor.batch_decode(seq, skip_special_tokens=True)[0].strip()
    rows.append({"hf_row": int(r.hf_row), "source": r.source, "ref": r.sentence,
                 "dur": len(wav) / SR, "hyp": text, "n_tokens": n_tokens,
                 "total_s": dt, "long_form": long_form})
    if (k + 1) % CHECKPOINT_EVERY == 0 or k + 1 == len(dev):
        pd.DataFrame(rows).to_csv(out_csv, index=False)
        print(f"{k + 1}/{len(dev)}  {(time.time() - t_run) / 60:.1f} min", flush=True)

pd.DataFrame(rows).to_csv(out_csv, index=False)
info = {
    "tag": TAG, "model_id": MODEL_ID, "model_src": MODEL_SRC, "n_clips": len(rows), "dev_sha256": sha,
    "decoding": {"num_beams": 1, "do_sample": False, "max_new_tokens": MAX_NEW_TOKENS,
                 "language": "ml", "task": "transcribe", "dtype": "float32"},
    "generation_config_borrowed_from": patched_from,
    "device": device, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
    "decode_seconds": round(time.time() - t_run, 1), "total_seconds": round(time.time() - t0, 1),
    "torch": torch.__version__, "transformers": transformers.__version__,
    "max_n_tokens_seen": int(max(r["n_tokens"] for r in rows)),
    "clips_at_max_tokens": int(sum(1 for r in rows if r["n_tokens"] >= MAX_NEW_TOKENS - 4)),
}
with open(info_path, "w") as f:
    json.dump(info, f, ensure_ascii=False, indent=2)
print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
