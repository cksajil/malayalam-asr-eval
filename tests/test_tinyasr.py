"""tinyasr adapter: registry wiring and output parsing. No model is loaded here (inference runs on Kaggle)."""
import pytest

from mlasr_eval import models
from mlasr_eval.adapters.tinyasr import TinyASR, segments_to_text


def test_registry_entry_and_engine_mapping():
    spec = models.MODELS["tinyasr-ml"]
    assert spec["adapter"] == "tinyasr"
    assert spec["model_id"] == "TelegramMessenger/TinyASR"
    assert spec["kwargs"] == {"lang": "ml", "beam": 1}
    assert models.ADAPTERS["tinyasr"] == ("mlasr_eval.adapters.tinyasr", "TinyASR")
    # Overlap is unknown, so no source is claimed as seen or unseen.
    assert spec.get("overlap_unknown") is True and "overlap_sources" not in spec


def test_build_passes_language_and_beam_through(monkeypatch, tmp_path):
    for name in ("ta-te-kn-ml.tzf", "silero_vad.onnx", "libtinyasr_shim.so"):
        (tmp_path / name).write_bytes(b"")
    monkeypatch.setenv("MLASR_TINYASR_DIR", str(tmp_path))
    adapter = models.build("tinyasr-ml", threads=3)
    assert isinstance(adapter, TinyASR)
    assert adapter.lang == "ml" and adapter.beam == 1 and adapter.threads == 3
    assert adapter.asr_path == tmp_path / "ta-te-kn-ml.tzf"


def test_segments_join_in_order_and_skip_blanks():
    lines = [
        '[{"text":"Hello,","start":0.5,"end":0.9},{"text":" world.","start":1.0,"end":1.4}]',
        "",
        '[{"text":"  ","start":2.0,"end":2.1}]',
        '[{"text":"ഞാൻ","start":3.0,"end":3.2}]',
    ]
    assert segments_to_text(lines) == "Hello, world. ഞാൻ"


def test_empty_output_gives_empty_hypothesis():
    assert segments_to_text([]) == ""
    assert segments_to_text([""]) == ""


def test_missing_files_raise_before_loading(tmp_path):
    adapter = TinyASR("TelegramMessenger/TinyASR", asr_path=str(tmp_path / "x.tzf"),
                      vad_path=str(tmp_path / "v.onnx"), shim_path=str(tmp_path / "s.so"))
    with pytest.raises(FileNotFoundError, match="missing"):
        adapter.load()


def test_compressed_model_is_rejected(tmp_path):
    for name in ("ta-te-kn-ml.tzf.gz", "silero_vad.onnx", "libtinyasr_shim.so"):
        (tmp_path / name).write_bytes(b"")
    adapter = TinyASR("TelegramMessenger/TinyASR", asr_path=str(tmp_path / "ta-te-kn-ml.tzf.gz"),
                      vad_path=str(tmp_path / "silero_vad.onnx"), shim_path=str(tmp_path / "libtinyasr_shim.so"))
    with pytest.raises(ValueError, match="gunzip"):
        adapter.load()


def test_transcribe_requires_load():
    with pytest.raises(RuntimeError, match="load"):
        TinyASR("TelegramMessenger/TinyASR").transcribe(__import__("numpy").zeros(16000, dtype="float32"))
