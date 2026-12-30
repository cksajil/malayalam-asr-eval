"""Kaggle CPU kernel: run tinyasr (ta-te-kn-ml checkpoint, greedy) over the dev set and the 231 set.

Same splits, same checksum and same per-utterance CSV layout as kaggle/infer_dev, so the hypotheses
score with mlasr_eval.metrics exactly like the Whisper runs. No GPU: tinyasr is a small INT4 transducer.

Inputs (attached Kaggle datasets):
  sajilck/mal-tinyasr-bundle     libtinyasr_shim.so, ta-te-kn-ml.tzf, silero_vad.onnx, mlasr_eval.zip
  sajilck/mal-v21-phase0-inputs  own_corpus_test_clean.csv, balanced231_manifest.csv (same as the Whisper runs)

Outputs in /kaggle/working: tinyasr_<split>_per_utterance.csv (resumable) and tinyasr_<split>_run_info.json.
"""
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile

import pandas as pd

WORK = "/kaggle/working"
TAG = os.environ.get("RUN_TAG", "tinyasr-ml")
SPLITS = os.environ.get("SPLITS", "dev,231").split(",")
CHECKPOINT_EVERY = 100
EXPECTED = {"dev": (2453, "46915b890988150ac6f83ea62626c70d37424ff7956c8e86d47046a710f24c1b")}
THREADS = max(1, os.cpu_count() or 1)


def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    if not hits:
        raise FileNotFoundError(name)
    return hits[0]


# Package: take mlasr_eval from the tinyasr bundle only. Older attached datasets carry an mlasr_eval
# copy without the tinyasr adapter, so a generic search can pick the wrong one.
ROOT = None
# 1) an unpacked package folder in the tinyasr bundle that has the adapter
for p in glob.glob("/kaggle/input/**/adapters/tinyasr.py", recursive=True):
    if "tinyasr" in p:
        ROOT = os.path.dirname(os.path.dirname(os.path.dirname(p)))
        break
# 2) the zipped package in the bundle
if ROOT is None:
    for p in glob.glob("/kaggle/input/**/mlasr_eval*.zip", recursive=True):
        if "tinyasr" in p:
            ROOT = "/tmp/pkg"   # outside /kaggle/working so it is not returned as kernel output
            with zipfile.ZipFile(p) as z:
                z.extractall(ROOT)
            break
if ROOT is None or not os.path.exists(os.path.join(ROOT, "mlasr_eval", "adapters", "tinyasr.py")):
    for dirpath, _, files in os.walk("/kaggle/input"):
        print(dirpath, files[:20], flush=True)
    raise FileNotFoundError("no mlasr_eval with adapters/tinyasr.py in the tinyasr bundle (listing above)")
sys.path.insert(0, ROOT)

# The engine needs an uncompressed model; Kaggle inputs are read-only, so copy into /tmp.
MODEL_DIR = "/tmp/tinyasr"
os.makedirs(MODEL_DIR, exist_ok=True)
for name in ("ta-te-kn-ml.tzf", "silero_vad.onnx", "libtinyasr_shim.so"):
    dst = os.path.join(MODEL_DIR, name)
    if not os.path.exists(dst):
        subprocess.run(["cp", find(name), dst], check=True)
os.environ["MLASR_TINYASR_DIR"] = MODEL_DIR

import numpy as np  # noqa: E402
from mlasr_eval.adapters.tinyasr import TinyASR  # noqa: E402
from mlasr_eval.data import SR, clean_pool, decode_audio, load_test_split  # noqa: E402
from mlasr_eval.normalize import match_key  # noqa: E402

os.makedirs(WORK, exist_ok=True)
t0 = time.time()
clean = pd.read_csv(find("own_corpus_test_clean.csv"))
man231 = pd.read_csv(find("balanced231_manifest.csv"))
test = load_test_split(token=os.environ.get("HF_TOKEN"))
pool = clean_pool(test, clean)
del test

dev = pool[~pool.hf_row.isin(man231.hf_row)].copy().sort_values("hf_row").reset_index(drop=True)
set231 = pool[pool.hf_row.isin(man231.hf_row)].copy().sort_values("hf_row").reset_index(drop=True)
del pool

# Same checksum guard as infer_dev: refuse to score a different dev split.
keys = sorted(dev.sentence.map(match_key))
sha = hashlib.sha256("\n".join(keys).encode("utf-8")).hexdigest()
n_dev, sha_expected = EXPECTED["dev"]
if len(dev) != n_dev or sha != sha_expected:
    raise AssertionError(f"dev split mismatch: {len(dev)} rows, sha {sha}")
print(f"dev rows {len(dev)} sha ok; 231 rows {len(set231)}; threads {THREADS}", flush=True)

asr = TinyASR("TelegramMessenger/TinyASR", threads=THREADS, lang="ml", beam=1)
asr.load()
print(f"loaded tinyasr, languages {asr._langs}", flush=True)

splits = {"dev": dev, "231": set231}
for split in SPLITS:
    frame = splits[split]
    out_csv = os.path.join(WORK, f"{TAG}_{split}_per_utterance.csv")
    info_path = os.path.join(WORK, f"{TAG}_{split}_run_info.json")
    done = pd.read_csv(out_csv, keep_default_na=False) if os.path.exists(out_csv) else None
    rows = done.to_dict("records") if done is not None else []
    if rows:
        print(f"[{split}] resuming at {len(rows)}/{len(frame)}", flush=True)
    t_run = time.time()
    for k in range(len(rows), len(frame)):
        r = frame.iloc[k]
        wav = decode_audio(r.audio)
        t1 = time.perf_counter()
        out = asr.transcribe(np.asarray(wav, dtype=np.float32))
        dt = time.perf_counter() - t1
        rows.append({"hf_row": int(r.hf_row), "source": r.source, "ref": r.sentence,
                     "dur": len(wav) / SR, "hyp": out.text, "n_tokens": "",
                     "total_s": dt, "long_form": len(wav) > 30 * SR})
        if (k + 1) % CHECKPOINT_EVERY == 0 or k + 1 == len(frame):
            pd.DataFrame(rows).to_csv(out_csv, index=False)
            print(f"[{split}] {k + 1}/{len(frame)}  {(time.time() - t_run) / 60:.1f} min", flush=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    total_audio = float(sum(r["dur"] for r in rows))
    decode_s = float(sum(r["total_s"] for r in rows))
    info = {
        "tag": TAG, "split": split, "model_id": asr.model_id, "n_clips": len(rows),
        "dev_sha256": sha if split == "dev" else None,
        "decoding": {"beam": 1, "lang": "ml", "engine": "tinyasr C API (file mode), CPU"},
        "threads": THREADS, "audio_seconds": round(total_audio, 1),
        "decode_seconds": round(decode_s, 1), "rtfx": round(total_audio / decode_s, 2) if decode_s else None,
        "total_seconds": round(time.time() - t0, 1), "languages_in_model": asr._langs,
    }
    with open(info_path, "w") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)
