"""Speech recognition (Whisper large-v3-turbo) and beat/tempo analysis (Beat This! + librosa)."""

from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from teb_tools.core.errors import ToolError
from teb_tools.core.models import MODEL_REPOS, ModelSlot, manifest, pick_device, snapshot_path
from teb_tools.core.registry import tool
from teb_tools.core.workspace import relative, resolve_path
from teb_tools.tools.audio_io import load_audio

ASR_SAMPLE_RATE = 16_000


def _load_whisper():
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

    path = snapshot_path(MODEL_REPOS["asr"])
    device = pick_device(3000)
    dtype = torch.float16 if device.startswith("cuda") else torch.float32
    model = AutoModelForSpeechSeq2Seq.from_pretrained(path, dtype=dtype).to(device).eval()
    processor = AutoProcessor.from_pretrained(path)
    asr_pipeline = pipeline("automatic-speech-recognition", model=model, tokenizer=processor.tokenizer,
                            feature_extractor=processor.feature_extractor, dtype=dtype, device=device)
    return asr_pipeline, model, processor, device, torch


WHISPER = ModelSlot(_load_whisper, name="asr", backend="torch",
                   describe=lambda value: {"device": value[3]})


def _detect_language(signal: np.ndarray) -> str | None:
    pipe, model, processor, device, torch = WHISPER.get()
    try:
        features = processor.feature_extractor(signal[: ASR_SAMPLE_RATE * 30], sampling_rate=ASR_SAMPLE_RATE,
                                               return_tensors="pt").input_features.to(device, model.dtype)
        with torch.inference_mode():
            token_ids = model.detect_language(features)
        token = processor.tokenizer.convert_ids_to_tokens(int(token_ids[0]))
        return token.strip("<|>") if token else None
    except (AttributeError, RuntimeError, ValueError):
        return None


@tool("asr", """
Transcribe speech from an audio or video file (Whisper large-v3-turbo; ~100 languages, auto language detection).
Returns the transcript and time-stamped segments (or words). Use start_s/end_s to transcribe only a window
of long recordings. The transcript is a model estimate: names, numbers and homophones can be wrong.
""", kind="model")
def asr(
    path: Annotated[str, Field(description="Workspace audio/video file (wav, mp3, m4a, flac, ogg, mp4, ...)")],
    language: Annotated[str | None, Field(description="Force a language, e.g. 'zh', 'en'; default auto-detect")] = None,
    start_s: Annotated[float, Field(ge=0)] = 0.0,
    end_s: Annotated[float | None, Field(gt=0)] = None,
    timestamps: Annotated[Literal["none", "segment", "word"], Field(description="Granularity of timestamps")] = "segment",
    task: Annotated[Literal["transcribe", "translate"], Field(description="translate = output English")] = "transcribe",
    max_chars: Annotated[int, Field(ge=100, le=200_000)] = 20_000,
) -> dict:
    file_path = resolve_path(path)
    signal, duration = load_audio(file_path, ASR_SAMPLE_RATE, start_s, end_s)
    if len(signal) < ASR_SAMPLE_RATE * 0.1:
        raise ToolError("INVALID_ARGS", "selected audio window is shorter than 0.1 s")
    pipe, model, processor, device, torch = WHISPER.get()
    with WHISPER.run_lock:
        detected = None if language else _detect_language(signal)
        generate_kwargs = {"task": task}
        if language:
            generate_kwargs["language"] = language
        output = pipe({"raw": signal, "sampling_rate": ASR_SAMPLE_RATE},
                      chunk_length_s=30, batch_size=8,
                      return_timestamps={"none": False, "segment": True, "word": "word"}[timestamps],
                      generate_kwargs=generate_kwargs)
    text = output["text"].strip()
    result: dict = {
        "path": relative(file_path), "media_duration_s": round(duration, 3),
        "window": [start_s, end_s if end_s is not None else round(duration, 3)],
        "model": MODEL_REPOS["asr"], "model_revision": manifest().get(MODEL_REPOS["asr"], {}).get("revision"),
        "device": device, "language": language or detected, "language_forced": bool(language),
        "text": text[:max_chars], "text_truncated": len(text) > max_chars,
    }
    if timestamps != "none":
        chunks = []
        for chunk in output.get("chunks", []):
            begin, finish = chunk.get("timestamp", (None, None))
            chunks.append({"start_s": None if begin is None else round(begin + start_s, 2),
                           "end_s": None if finish is None else round(finish + start_s, 2),
                           "text": chunk["text"].strip()})
        result["segments" if timestamps == "segment" else "words"] = chunks[:2000]
    return result


BEAT_SAMPLE_RATE = 22_050


def _load_beat_this():
    from beat_this.inference import Audio2Beats

    device = pick_device(1500)
    return Audio2Beats(checkpoint_path="final0", device=device, dbn=False), device


BEAT_THIS = ModelSlot(_load_beat_this, name="audio_beat", backend="torch",
                     describe=lambda value: {"device": value[1]})


def _tempo_from_beats(beats: np.ndarray) -> dict:
    if len(beats) < 3:
        return {"bpm": None, "ibi_std_s": None}
    intervals = np.diff(beats)
    median = float(np.median(intervals))
    return {"bpm": round(60.0 / median, 2), "ibi_std_s": round(float(intervals.std()), 4)}


def _meter(beats: np.ndarray, downbeats: np.ndarray) -> int | None:
    if len(downbeats) < 3:
        return None
    per_bar = [int(np.sum((beats >= a - 1e-3) & (beats < b - 1e-3))) for a, b in zip(downbeats, downbeats[1:])]
    values, counts = np.unique(per_bar, return_counts=True)
    return int(values[np.argmax(counts)])


@tool("audio_beat", """
Analyse musical rhythm: tempo in BPM, beat and downbeat timestamps, estimated beats per bar, and tempo stability.
engine=beat_this uses the Beat This! neural beat tracker (CPJKU, 2024); engine=librosa uses onset autocorrelation
and dynamic-programming beat tracking; both runs them and reports whether they agree (half/double tempo is the
classic ambiguity). Use start_s/end_s to analyse part of a track.
""", kind="model")
def audio_beat(
    path: Annotated[str, Field(description="Workspace audio/video file")],
    engine: Annotated[Literal["both", "beat_this", "librosa"], Field(description="Beat tracker")] = "both",
    start_s: Annotated[float, Field(ge=0)] = 0.0,
    end_s: Annotated[float | None, Field(gt=0)] = None,
    max_beats: Annotated[int, Field(ge=0, le=5000, description="How many beat timestamps to return")] = 64,
) -> dict:
    import librosa

    file_path = resolve_path(path)
    signal, duration = load_audio(file_path, BEAT_SAMPLE_RATE, start_s, end_s)
    if len(signal) < BEAT_SAMPLE_RATE * 2:
        raise ToolError("INVALID_ARGS", "need at least 2 s of audio for beat tracking")
    result: dict = {"path": relative(file_path), "media_duration_s": round(duration, 3),
                    "window": [start_s, end_s if end_s is not None else round(duration, 3)],
                    "analysed_duration_s": round(len(signal) / BEAT_SAMPLE_RATE, 3)}

    if engine in ("both", "beat_this"):
        tracker, device = BEAT_THIS.get()
        with BEAT_THIS.run_lock:
            beats, downbeats = tracker(signal, BEAT_SAMPLE_RATE)
        beats, downbeats = np.asarray(beats) + start_s, np.asarray(downbeats) + start_s
        result["beat_this"] = {
            **_tempo_from_beats(beats), "device": device, "beat_count": int(len(beats)),
            "downbeat_count": int(len(downbeats)), "beats_per_bar": _meter(beats, downbeats),
            "beats_s": [round(float(b), 3) for b in beats[:max_beats]],
            "downbeats_s": [round(float(b), 3) for b in downbeats[:max_beats]],
        }

    if engine in ("both", "librosa"):
        onset = librosa.onset.onset_strength(y=signal, sr=BEAT_SAMPLE_RATE)
        tempo, frames = librosa.beat.beat_track(onset_envelope=onset, sr=BEAT_SAMPLE_RATE, units="frames")
        beat_times = librosa.frames_to_time(frames, sr=BEAT_SAMPLE_RATE) + start_s
        global_tempo = float(np.atleast_1d(tempo)[0])
        autocorr = librosa.autocorrelate(onset, max_size=int(4 * BEAT_SAMPLE_RATE / 512))
        lags = np.arange(len(autocorr))[1:]
        bpms = 60.0 * BEAT_SAMPLE_RATE / 512 / lags
        valid = (bpms >= 40) & (bpms <= 240)
        order = np.argsort(-autocorr[1:][valid])
        candidates = []
        for bpm in bpms[valid][order]:
            if all(abs(bpm - c) / c > 0.04 for c in candidates):
                candidates.append(float(bpm))
            if len(candidates) == 3:
                break
        result["librosa"] = {
            "bpm": round(global_tempo, 2), **{k: v for k, v in _tempo_from_beats(beat_times).items() if k != "bpm"},
            "bpm_from_beat_intervals": _tempo_from_beats(beat_times)["bpm"],
            "tempo_candidates_bpm": [round(c, 2) for c in candidates],
            "beat_count": int(len(beat_times)), "beats_s": [round(float(b), 3) for b in beat_times[:max_beats]],
        }

    if engine == "both":
        a, b = result["beat_this"]["bpm"], result["librosa"]["bpm"]
        if a and b:
            ratio = a / b
            relation = ("agree" if abs(ratio - 1) < 0.04 else "double" if abs(ratio - 2) < 0.08
                        else "half" if abs(ratio - 0.5) < 0.04 else "disagree")
            result["engines_relation"] = relation
    return result
