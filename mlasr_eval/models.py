"""Model registry. Add a model by adding an entry here; add an engine by adding an adapter.

`overlap` records what is known about each model's training data versus the test sources.
own_corpus_test_clean.csv is only filtered against sajilck/malayalam-asr-corpus's own train
split, so a third-party model trained on the same public corpora may have seen test
sentences. Treat per-source numbers flagged here with care.
"""
from __future__ import annotations

MODELS: dict[str, dict] = {
    # --- own models ----------------------------------------------------------------------
    "whisper-v2": dict(
        adapter="hf_whisper", model_id="sajilck/whisper-small-malayalam-v2",
        role="own (sanity check)", params="244M",
        expect={"WER": 0.312, "CER": 0.040},   # published, 231 clips, transformers 4.46.3
        overlap="Test set filtered against this model's training corpus."),
    "whisper-v1": dict(
        adapter="hf_whisper", model_id="sajilck/whisper-small-malayalam",
        role="own", params="244M", expect={"WER": 0.435, "CER": 0.073},
        overlap="Test set filtered against this model's training corpus."),
    "fw-v2-int8": dict(
        adapter="faster_whisper", model_id="sajilck/whisper-small-malayalam-v2",
        kwargs=dict(quantization="int8", compute_type="int8"),
        role="own, CPU engine", params="244M",
        overlap="Same weights as whisper-v2."),

    # --- competitors -----------------------------------------------------------------------
    "vrclc-medium": dict(
        adapter="hf_whisper", model_id="vrclc/Whisper-medium-Malayalam",
        role="competitor", params="769M", gated=True, overlap_sources=["imasc", "openslr63", "smc"],
        overlap="Gated (request access on its Hugging Face page). Card lists IMaSC, OpenSLR 63, SMC's "
                "Malayalam Speech Corpus and Festvox-IIITH as training data, so its imasc, openslr63 and "
                "smc rows may have been seen in training; shrutilipi, commonvoice and indictts are fair."),
    "kavya-small": dict(
        adapter="hf_whisper", model_id="kavyamanohar/whisper-small-malayalam",
        role="competitor", params="244M", overlap_sources=["commonvoice"],
        overlap="Card lists Common Voice 13; commonvoice test sentences may overlap its training data."),

    "tinyasr-ml": dict(
        adapter="tinyasr", model_id="TelegramMessenger/TinyASR", kwargs=dict(lang="ml", beam=1),
        role="competitor (tiny on-device engine, CPU)", params="INT4 Zipformer, ~37 MiB shared tzf",
        license="Apache-2.0", overlap_unknown=True,
        overlap="dkaraush/tinyasr, Apache-2.0. Malayalam is one language of the shared ta-te-kn-ml checkpoint "
                "(Tamil, Telugu, Kannada, Malayalam). The README says the models are trained mainly on YODAS v3 "
                "(CC BY 3.0) and lists no per-language training breakdown, so overlap with any of our sources "
                "cannot be ruled out or confirmed. Its own README table reports FLEURS and Common Voice 17 numbers, "
                "which we have not checked."),
    "koyal": dict(
        adapter="nemo_asr", model_id="adalat-ai/koyal-ml-120m-1.0",
        role="competitor (rich transcription)", params="120M", license="CC-BY-4.0",
        python_env="nemo",   # needs nemo_toolkit[asr]; run in a separate env so transformers stays 4.46.3
        overlap_sources=["shrutilipi", "commonvoice", "indictts", "imasc", "openslr63"],
        overlap="Adalat AI, NeMo Conformer hybrid TDT-CTC, greedy TDT. Card lists ~1,350 h from IndicVoices, "
                "Shrutilipi, SPRING-INX, Kathbath, Vaani, IMaSC, IndicTTS, FLEURS, ULCA, OpenSLR 63, Common Voice "
                "and Festvox IIITH, so shrutilipi, commonvoice, indictts, imasc and openslr63 rows may have been "
                "seen in training; only smc is unseen. Writes punctuation and digits (rich orthography): "
                "punctuation is removed by the normaliser, digits are not (see the no-digit columns)."),

    # --- non-autoregressive (CTC) ---------------------------------------------------------------
    "indicconformer-ctc": dict(
        adapter="indic_conformer", model_id="ai4bharat/indic-conformer-600m-multilingual",
        kwargs=dict(decoding="ctc", language="ml"),
        role="CTC baseline", params="600M", gated=True, overlap_sources=["shrutilipi"],
        overlap="Training data not stated on the card; AI4Bharat also published Shrutilipi, so the "
                "shrutilipi rows may overlap."),
    "indicconformer-rnnt": dict(
        adapter="indic_conformer", model_id="ai4bharat/indic-conformer-600m-multilingual",
        kwargs=dict(decoding="rnnt", language="ml"),
        role="optional (same model, RNNT decoding)", params="600M", gated=True, optional=True,
        overlap="As indicconformer-ctc."),
    "mms-1b-all": dict(
        adapter="wav2vec2_ctc", model_id="facebook/mms-1b-all", kwargs=dict(target_lang="mal"),
        role="wav2vec2 CTC baseline", params="965M", overlap_sources=["commonvoice"],
        overlap="MMS fine-tuning data includes Common Voice and FLEURS; commonvoice rows may overlap."),
    "xlsr-ml-shawn": dict(
        adapter="wav2vec2_ctc", model_id="shawn-nyk/wav2vec-large-xlsr-malayalam-with-lm",
        role="optional wav2vec2 (XLS-R 300M)", params="315M", optional=True,
        overlap_sources=["indictts", "openslr63", "smc"],
        overlap="Card says it was trained on Indic TTS, OpenSLR, SMC and IIIT-H Malayalam; indictts, "
                "openslr63 and smc rows likely overlap. Report its overall number with that caveat."),
}

ADAPTERS = {
    "hf_whisper": ("mlasr_eval.adapters.hf_whisper", "HFWhisper"),
    "faster_whisper": ("mlasr_eval.adapters.faster_whisper_ct2", "FasterWhisper"),
    "indic_conformer": ("mlasr_eval.adapters.indic_conformer", "IndicConformer"),
    "wav2vec2_ctc": ("mlasr_eval.adapters.wav2vec2_ctc", "Wav2Vec2CTC"),
    "nemo_asr": ("mlasr_eval.adapters.nemo_asr", "NemoASR"),
    "tinyasr": ("mlasr_eval.adapters.tinyasr", "TinyASR"),
}

DEFAULT_PLAN = ["whisper-v2", "fw-v2-int8", "indicconformer-ctc", "koyal", "mms-1b-all", "vrclc-medium",
                "kavya-small"]


def build(name: str, threads: int, model_id: str | None = None, **overrides):
    """Instantiate the adapter for a registry entry (lazy import, so unused engines needn't be installed).

    `model_id` swaps the checkpoint while keeping the entry's engine and settings.
    """
    import importlib
    if name not in MODELS:
        raise KeyError(f"unknown model {name!r}; known: {', '.join(MODELS)}")
    spec = MODELS[name]
    module, cls = ADAPTERS[spec["adapter"]]
    kwargs = {**spec.get("kwargs", {}), **overrides}
    return getattr(importlib.import_module(module), cls)(model_id or spec["model_id"], threads=threads, **kwargs)
