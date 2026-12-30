"""tinyasr (dkaraush/tinyasr): INT4 Zipformer transducer, run through its C API via ctypes.

Setup (CPU, no GPU needed; see tinyasr_shim.c for the build line):
  - libtinyasr_shim.so   built from tinyasr_shim.c against tinyasr's libtinyasr.a
  - ta-te-kn-ml.tzf     the shared Tamil/Telugu/Kannada/Malayalam checkpoint, UNCOMPRESSED
                        (the repo ships models/ta-te-kn-ml.tzf.gz; tinyasr loads the raw file)
  - silero_vad.onnx     the VAD model tinyasr_load_file requires (repo ships a .gz too)

Paths come from kwargs or from the directory in MLASR_TINYASR_DIR, which must hold the three files
under the names above.

The engine returns punctuated, capitalised text. The eval's normaliser strips punctuation and
folds case-free Malayalam, so the headline numbers are comparable with the Whisper rows; the
no-digit columns are computed the same way as for every other model.
"""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path

import numpy as np

from .base import Adapter, Transcript, versions

SHIM_NAME = "libtinyasr_shim.so"
ASR_NAME = "ta-te-kn-ml.tzf"
VAD_NAME = "silero_vad.onnx"
ERR_LEN = 512
OUT_LEN = 1 << 16


def segments_to_text(lines: list[str]) -> str:
    """Join tinyasr's per-line JSON arrays ({"text","start","end"} objects) into one transcript.

    Blank lines are skipped. Each piece is stripped, then pieces are joined by a single space,
    so an empty result gives an empty hypothesis.
    """
    pieces: list[str] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        for seg in json.loads(line):
            text = str(seg.get("text", "")).strip()
            if text:
                pieces.append(text)
    return " ".join(pieces)


class TinyASR(Adapter):
    family = "tinyasr"
    token_cap = None   # transducer, no decoding cap to hit

    def __init__(self, model_id: str, threads: int = 2, revision: str | None = None,
                 lang: str = "ml", beam: int = 1, asr_path: str | None = None,
                 vad_path: str | None = None, shim_path: str | None = None, **kwargs):
        super().__init__(model_id, threads, revision, **kwargs)
        self.lang = lang
        self.beam = beam          # 1 = greedy (the eval's decoding setting)
        base = Path(os.environ.get("MLASR_TINYASR_DIR", "."))
        self.asr_path = Path(asr_path or base / ASR_NAME)
        self.vad_path = Path(vad_path or base / VAD_NAME)
        self.shim_path = Path(shim_path or base / SHIM_NAME)
        self._lib = None
        self._models = None

    def load(self) -> None:
        for p in (self.asr_path, self.vad_path, self.shim_path):
            if not p.exists():
                raise FileNotFoundError(f"tinyasr: missing {p}")
        if self.asr_path.suffix == ".gz" or self.vad_path.suffix == ".gz":
            raise ValueError("tinyasr loads uncompressed .tzf and .onnx files; gunzip them first")

        lib = ctypes.CDLL(str(self.shim_path))
        lib.tinyasr_load_file.restype = ctypes.c_void_p
        lib.tinyasr_load_file.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t]
        lib.tinyasr_lang_count.restype = ctypes.c_uint32
        lib.tinyasr_lang_count.argtypes = [ctypes.c_void_p]
        lib.tinyasr_lang.restype = ctypes.c_char_p
        lib.tinyasr_lang.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_set_threads.restype = None
        lib.tinyasr_set_threads.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.tinyasr_free.restype = None
        lib.tinyasr_free.argtypes = [ctypes.c_void_p]
        lib.mlasr_tinyasr_transcribe.restype = ctypes.c_int
        lib.mlasr_tinyasr_transcribe.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
            ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t]

        err = ctypes.create_string_buffer(ERR_LEN)
        models = lib.tinyasr_load_file(str(self.asr_path).encode(), str(self.vad_path).encode(), err, ERR_LEN)
        if not models:
            raise RuntimeError(f"tinyasr_load_file failed: {err.value.decode(errors='replace')}")
        langs = {lib.tinyasr_lang(models, i).decode() for i in range(lib.tinyasr_lang_count(models))}
        if self.lang not in langs:
            # Accepted codes are exact; the header says a base code selects the first variant.
            # Fail loudly rather than fall back silently to a different variant.
            raise ValueError(f"tinyasr model has no language {self.lang!r}; it has {sorted(langs)}")
        lib.tinyasr_set_threads(models, max(1, int(self.threads)))
        self._lib, self._models = lib, models
        self._langs = sorted(langs)

    def transcribe(self, wav: np.ndarray) -> Transcript:
        if self._lib is None:
            raise RuntimeError("call load() first")
        pcm = np.ascontiguousarray(wav, dtype=np.float32)
        ptr = pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        err = ctypes.create_string_buffer(ERR_LEN)
        out_len = OUT_LEN
        while True:
            out = ctypes.create_string_buffer(out_len)
            rc = self._lib.mlasr_tinyasr_transcribe(self._models, self.lang.encode(), self.beam, ptr, pcm.size,
                                                    out, out_len, err, ERR_LEN)
            if rc == -1 and out_len < (1 << 24):
                out_len *= 4   # a long clip produced more segment JSON than fits; retry bigger
                continue
            if rc != 0:
                raise RuntimeError(f"tinyasr transcribe failed (rc={rc}): {err.value.decode(errors='replace')}")
            break
        text = segments_to_text(out.value.decode("utf-8").split("\n"))
        return Transcript(text=text, n_tokens=None)

    def close(self) -> None:
        if self._lib is not None and self._models is not None:
            self._lib.tinyasr_free(self._models)
            self._models = None

    def info(self) -> dict:
        d = super().info()
        d.update({"lang": self.lang, "beam": self.beam, "asr_file": self.asr_path.name,
                  "shim": self.shim_path.name, **versions("numpy")})
        return d
