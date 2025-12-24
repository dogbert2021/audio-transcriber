"""Command line interface for MLX-based dialogue transcription with diarization."""
from __future__ import annotations

import argparse
import inspect
import json
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional

import mlx.core as mx
from mlx_audio.stt.utils import load_model

GENERATION_STREAM = mx.new_stream(mx.default_device())

LM_STUDIO_ALIAS_CANDIDATES = {
    "whisper-large-v3-turbo-fp16": [
        Path("/Users/alekseiplotnitskii/.lmstudio/models/mlx-community/whisper-large-v3-turbo-fp16"),
        Path("~/.lmstudio/models/mlx-community/whisper-large-v3-turbo-fp16"),
        Path("~/Library/Application Support/LM Studio/models/mlx-community/whisper-large-v3-turbo-fp16"),
    ],
    "whisper-large-v3-8bit": [
        Path("/Users/alekseiplotnitskii/.lmstudio/models/mlx-community/whisper-large-v3-8bit"),
        Path("~/.lmstudio/models/mlx-community/whisper-large-v3-8bit"),
        Path("~/Library/Application Support/LM Studio/models/mlx-community/whisper-large-v3-8bit"),
    ],
    "whisper-large-v3-turbo-8bit": [
        Path("/Users/alekseiplotnitskii/.lmstudio/models/mlx-community/whisper-large-v3-turbo-8bit"),
        Path("~/.lmstudio/models/mlx-community/whisper-large-v3-turbo-8bit"),
        Path("~/Library/Application Support/LM Studio/models/mlx-community/whisper-large-v3-turbo-8bit"),
    ],
}

MODEL_ALIAS_TO_REPO = {
    "whisper-large-v3-turbo-fp16": "mlx-community/whisper-large-v3-turbo",
    "whisper-large-v3-8bit": "mlx-community/whisper-large-v3-8bit",
    "whisper-large-v3-turbo-8bit": "mlx-community/whisper-large-v3-turbo-8bit",
}

DEFAULT_ALIAS_PRIORITY = [
    "whisper-large-v3-turbo-8bit",
    "whisper-large-v3-8bit",
    "whisper-large-v3-turbo-fp16",
]


def _default_model_location() -> str:
    """Use the local LM Studio download if present, otherwise fall back to HF repo id."""
    for alias in DEFAULT_ALIAS_PRIORITY:
        for candidate in LM_STUDIO_ALIAS_CANDIDATES.get(alias, []):
            expanded = candidate.expanduser()
            if expanded.exists():
                return str(expanded)
    return MODEL_ALIAS_TO_REPO["whisper-large-v3-turbo-8bit"]


def _resolve_model_reference(value: str) -> str:
    """Allow pointing at a config file path by returning its parent weights directory."""
    path = Path(value).expanduser()
    if path.is_file() and path.name == "config.json":
        return str(path.parent)
    if path.exists():
        return str(path)
    alias = value.strip().lower()
    if alias in LM_STUDIO_ALIAS_CANDIDATES:
        for candidate in LM_STUDIO_ALIAS_CANDIDATES[alias]:
            expanded = candidate.expanduser()
            if expanded.exists():
                return str(expanded)
    if alias in MODEL_ALIAS_TO_REPO:
        return MODEL_ALIAS_TO_REPO[alias]
    if "/" not in value and not value.startswith("mlx-community/"):
        return f"mlx-community/{value}"
    return value


@dataclass
class Turn:
    """A single speaker turn with timing metadata."""

    speaker: str
    start: float
    end: float
    text: str

    def to_dict(self) -> Dict[str, object]:
        return {
            "speaker": self.speaker,
            "start_seconds": round(self.start, 3),
            "end_seconds": round(self.end, 3),
            "start_timecode": format_timestamp(self.start),
            "end_timecode": format_timestamp(self.end),
            "text": self.text.strip(),
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Transcribe MP3 call logs with whisper-large-v3-turbo-8bit on MLX and "
            "attach speaker labels using a PyAnnote diarization pipeline."
        )
    )
    parser.add_argument(
        "--audio",
        required=True,
        help="Path to the MP3 file you want to transcribe.",
    )
    parser.add_argument(
        "--output",
        default="outputs/transcript",
        help="Output file base path (without extension). Defaults to outputs/transcript.",
    )
    parser.add_argument(
        "--model",
        default=_default_model_location(),
        help="Hugging Face repo or local path for the MLX whisper model (auto-detects LM Studio cache).",
    )
    parser.add_argument(
        "--diarization-model",
        default="pyannote/speaker-diarization-3.1",
        help="PyAnnote pipeline to use for speaker diarization.",
    )
    parser.add_argument(
        "--hf-token",
        help="Hugging Face token for loading diarization weights (fallback: PYANNOTE_AUTH_TOKEN).",
    )
    parser.add_argument(
        "--language",
        default="ru",
        help="Force Whisper decoding language (defaults to Russian).",
    )
    parser.add_argument(
        "--min-speakers",
        type=int,
        help="Lower bound for the number of expected speakers (optional).",
    )
    parser.add_argument(
        "--max-speakers",
        type=int,
        help="Upper bound for the number of expected speakers (optional).",
    )
    parser.add_argument(
        "--format",
        choices=["json", "markdown", "md", "text", "txt"],
        default="markdown",
        help="Additional human-readable output format besides the always-generated JSON report.",
    )
    parser.add_argument(
        "--gap-threshold",
        type=float,
        default=1.5,
        help="Seconds allowed between consecutive segments of the same speaker before a new turn starts.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature for Whisper decoding (0 keeps it deterministic).",
    )
    parser.add_argument(
        "--beam-size",
        type=int,
        default=None,
        help="Beam size for Whisper decoding when temperature is 0 (leave unset to use greedy decoding).",
    )
    parser.add_argument(
        "--verbose-transcription",
        action="store_true",
        help="Print Whisper's per-segment output while decoding.",
    )
    parser.add_argument(
        "--no-diarization",
        action="store_true",
        help="Skip speaker diarization entirely and emit segments as a single-speaker transcript.",
    )
    return parser.parse_args()


def format_timestamp(seconds: float) -> str:
    safe_seconds = max(0.0, seconds)
    total_seconds = int(round(safe_seconds))
    minutes, secs = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def format_duration(seconds: float) -> str:
    safe_seconds = max(0.0, seconds)
    total_seconds = int(round(safe_seconds))
    minutes, secs = divmod(total_seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def run_transcription(
    model_path: str,
    audio_path: Path,
    *,
    language: Optional[str],
    temperature: float,
    beam_size: Optional[int],
    verbose: bool,
):
    resolved_model = _resolve_model_reference(model_path)
    model = load_model(resolved_model)
    kwargs: Dict[str, object] = {
        "word_timestamps": True,
        "temperature": temperature,
        "generation_stream": GENERATION_STREAM,
        "verbose": verbose,
    }
    if language:
        kwargs["language"] = language
    if beam_size and temperature == 0.0:
        kwargs["beam_size"] = beam_size
    return model.generate(str(audio_path), **kwargs)


def load_diarization_pipeline(model_name: str, token: Optional[str]):
    try:
        from pyannote.audio import Pipeline
    except ImportError as err:  # pragma: no cover - import guard for optional dependency
        raise SystemExit(
            "pyannote.audio is required for speaker diarization. Install optional dependencies first."
        ) from err

    resolved_token = token or os.getenv("PYANNOTE_AUTH_TOKEN") or os.getenv("HF_TOKEN")
    if resolved_token is None:
        raise SystemExit(
            "A Hugging Face token is required for pyannote diarization. Set --hf-token or PYANNOTE_AUTH_TOKEN."
        )

    signature = inspect.signature(Pipeline.from_pretrained)
    if "auth_token" in signature.parameters:
        pipeline = Pipeline.from_pretrained(model_name, auth_token=resolved_token)
    elif "token" in signature.parameters:
        pipeline = Pipeline.from_pretrained(model_name, token=resolved_token)
    elif "use_auth_token" in signature.parameters:
        pipeline = Pipeline.from_pretrained(model_name, use_auth_token=resolved_token)
    else:
        pipeline = Pipeline.from_pretrained(model_name)
    return _maybe_move_pipeline_to_mps(pipeline)


def _maybe_move_pipeline_to_mps(pipeline):
    """Move pyannote pipeline to Apple GPU (MPS) when available."""
    try:
        import torch
    except ImportError:
        return pipeline

    if torch.backends.mps.is_available():
        device = torch.device("mps")
        try:
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
            pipeline = pipeline.to(device)
            print("PyAnnote pipeline switched to MPS acceleration.")
        except Exception as exc:
            print(f"PyAnnote pipeline could not switch to MPS: {exc}")
    else:
        print("PyAnnote pipeline running on CPU (MPS unavailable).")
    return pipeline


def _prepare_diarization_input(audio_path: Path):
    """
    Build an in-memory waveform dict for pyannote to avoid torchcodec dependency.
    """
    try:
        import torchaudio

        waveform, sample_rate = torchaudio.load(str(audio_path))
    except Exception:
        import soundfile as sf
        import torch

        data, sample_rate = sf.read(str(audio_path), always_2d=True, dtype="float32")
        waveform = torch.from_numpy(data.T)
    return {"waveform": waveform, "sample_rate": sample_rate, "uri": audio_path.stem}


def diarize_audio(
    pipeline,
    audio_path: Path,
    *,
    min_speakers: Optional[int],
    max_speakers: Optional[int],
) -> List[Dict[str, float]]:
    pipeline_args: Dict[str, int] = {}
    if min_speakers is not None:
        pipeline_args["min_speakers"] = min_speakers
    if max_speakers is not None:
        pipeline_args["max_speakers"] = max_speakers

    diarization_input = _prepare_diarization_input(audio_path)
    annotation = pipeline(diarization_input, **pipeline_args)
    speaker_turns: List[Dict[str, float]] = []
    # pyannote <=3.2 returns Annotation; >=3.3 returns DiarizeOutput
    if hasattr(annotation, "itertracks"):
        iterator = annotation.itertracks(yield_label=True)
    elif hasattr(annotation, "annotation"):
        iterator = annotation.annotation.itertracks(yield_label=True)
    elif hasattr(annotation, "speaker_diarization"):
        iterator = annotation.speaker_diarization.itertracks(yield_label=True)
    else:
        raise SystemExit(
            "Unsupported diarization output type returned by pyannote. Please update the CLI or pyannote.audio."
        )

    for segment, _, speaker in iterator:
        speaker_turns.append(
            {
                "speaker": speaker,
                "start": float(segment.start),
                "end": float(segment.end),
            }
        )
    return sorted(speaker_turns, key=lambda item: item["start"])


def assign_speakers(
    transcript_segments: List[Dict[str, object]],
    diarization_segments: List[Dict[str, float]],
) -> List[Turn]:
    if not diarization_segments:
        raise SystemExit("Diarization returned zero speaker segments. Cannot label transcript.")

    assignments: List[Turn] = []
    for segment in transcript_segments:
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        start = float(segment.get("start", 0.0))
        end = float(segment.get("end", start))
        best_overlap = 0.0
        best_speaker = None
        for diar_seg in diarization_segments:
            overlap = _calc_overlap(start, end, diar_seg["start"], diar_seg["end"])
            if overlap > best_overlap:
                best_overlap = overlap
                best_speaker = diar_seg["speaker"]
        if best_speaker is None:
            best_speaker = diarization_segments[0]["speaker"]
        assignments.append(Turn(best_speaker, start, end, text))
    return assignments


def _calc_overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def turns_from_whisper_segments(segments: List[dict]) -> List[Turn]:
    turns: List[Turn] = []
    for segment in segments:
        text = str(segment.get("text", "")).strip()
        if not text:
            continue
        start = float(segment.get("start", 0.0))
        end = float(segment.get("end", start))
        turns.append(Turn("SPEAKER_STT", start, end, text))
    return turns


def merge_turns(turns: List[Turn], gap_threshold: float) -> List[Turn]:
    if not turns:
        return []
    merged: List[Turn] = []
    for turn in sorted(turns, key=lambda item: item.start):
        if not merged:
            merged.append(turn)
            continue
        last = merged[-1]
        gap = max(0.0, turn.start - last.end)
        if turn.speaker == last.speaker and gap <= gap_threshold:
            merged[-1] = replace(
                last,
                end=max(last.end, turn.end),
                text=f"{last.text} {turn.text}".strip(),
            )
        else:
            merged.append(turn)
    return merged


def build_json_payload(
    *,
    audio_path: Path,
    model_name: str,
    diarization_model: str,
    whisper_output,
    turns: List[Turn],
    processing_time: float,
    stt_time: float,
    diarization_time: float,
) -> Dict[str, object]:
    processing_display = format_duration(processing_time)
    stt_display = format_duration(stt_time)
    diarization_display = format_duration(diarization_time)
    return {
        "audio": str(audio_path),
        "model": model_name,
        "diarization_model": diarization_model,
        "language": whisper_output.language,
        "text": whisper_output.text.strip(),
        "turns": [turn.to_dict() for turn in turns],
        "speaker_count": len({turn.speaker for turn in turns}),
        "processing_time_seconds": round(processing_time, 3),
        "processing_time_display": processing_display,
        "stt_time_seconds": round(stt_time, 3),
        "stt_time_display": stt_display,
        "diarization_time_seconds": round(diarization_time, 3),
        "diarization_time_display": diarization_display,
    }


def render_markdown(turns: List[Turn], metadata: Dict[str, str]) -> str:
    lines = [
        "# Dialogue Transcript",
        f"*Audio:* `{metadata['audio']}`",
        f"*Model:* `{metadata['model']}`",
        f"*Diarization:* `{metadata['diarization_model']}`",
        f"*Processing time:* `{metadata['processing_time']}`",
        f"*STT time:* `{metadata['stt_time']}`",
        f"*Diarization time:* `{metadata['diarization_time']}`",
        "",
        "## Turns",
    ]
    for turn in turns:
        lines.append(
            f"- `{format_timestamp(turn.start)}-{format_timestamp(turn.end)}` **{turn.speaker}**: {turn.text}"
        )
    return "\n".join(lines)


def render_text(turns: List[Turn]) -> str:
    lines = []
    for turn in turns:
        lines.append(
            f"{format_timestamp(turn.start)}-{format_timestamp(turn.end)}  {turn.speaker:<12} {turn.text}"
        )
    return "\n".join(lines)


def ensure_audio_path(path_value: str) -> Path:
    audio_path = Path(path_value).expanduser().resolve()
    if not audio_path.exists():
        raise SystemExit(f"Audio file not found: {audio_path}")
    return audio_path


def determine_output_base(path_value: str) -> Path:
    output_path = Path(path_value).expanduser()
    return output_path if output_path.suffix == "" else output_path.with_suffix("")


def write_outputs(
    base_path: Path,
    *,
    payload: Dict[str, object],
    turns: List[Turn],
    format_choice: str,
) -> Dict[str, Path]:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}
    json_path = base_path.with_suffix(".json")
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    written["json"] = json_path

    if format_choice in {"markdown", "md"}:
        md_path = base_path.with_suffix(".md")
        md_path.write_text(
            render_markdown(
                turns,
                {
                    "audio": payload["audio"],
                    "model": payload["model"],
                    "diarization_model": payload["diarization_model"],
                    "processing_time": payload["processing_time_display"],
                    "stt_time": payload["stt_time_display"],
                    "diarization_time": payload["diarization_time_display"],
                },
            ),
            encoding="utf-8",
        )
        written["markdown"] = md_path
    elif format_choice in {"text", "txt"}:
        txt_path = base_path.with_suffix(".txt")
        txt_path.write_text(render_text(turns), encoding="utf-8")
        written["text"] = txt_path

    return written


def main() -> None:
    args = parse_args()
    process_start = time.perf_counter()
    audio_path = ensure_audio_path(args.audio)
    output_base = determine_output_base(args.output)

    stt_start = time.perf_counter()
    whisper_output = run_transcription(
        args.model,
        audio_path,
        language=args.language,
        temperature=args.temperature,
        beam_size=args.beam_size,
        verbose=args.verbose_transcription,
    )
    stt_time = time.perf_counter() - stt_start
    if not whisper_output.segments:
        raise SystemExit("Whisper did not return any segments. Cannot continue.")

    diarization_time = 0.0
    diarization_label = args.diarization_model
    if args.no_diarization:
        diarization_segments = []
    else:
        pipeline = load_diarization_pipeline(args.diarization_model, args.hf_token)
        diarization_start = time.perf_counter()
        diarization_segments = diarize_audio(
            pipeline,
            audio_path,
            min_speakers=args.min_speakers,
            max_speakers=args.max_speakers,
        )
        diarization_time = time.perf_counter() - diarization_start

    whisper_segments = whisper_output.segments
    if args.no_diarization:
        speaker_turns = turns_from_whisper_segments(whisper_segments)
        merged_turns = speaker_turns
        diarization_label = "disabled"
    else:
        speaker_turns = assign_speakers(whisper_segments, diarization_segments)
        merged_turns = merge_turns(speaker_turns, args.gap_threshold)
    merged_turns = sorted(merged_turns, key=lambda turn: turn.start)
    processing_time = time.perf_counter() - process_start

    payload = build_json_payload(
        audio_path=audio_path,
        model_name=args.model,
        diarization_model=diarization_label,
        whisper_output=whisper_output,
        turns=merged_turns,
        processing_time=processing_time,
        stt_time=stt_time,
        diarization_time=diarization_time,
    )
    written = write_outputs(output_base, payload=payload, turns=merged_turns, format_choice=args.format.lower())

    print("Transcription completed successfully.")
    print(f"Segments decoded: {len(whisper_output.segments)}")
    print(f"Speaker turns: {len(merged_turns)}")
    print(f"Processing time: {payload['processing_time_display']}")
    print(f"  - STT time: {payload['stt_time_display']}")
    print(f"  - Diarization time: {payload['diarization_time_display']}")
    for label, path in written.items():
        print(f"Saved {label} -> {path}")


if __name__ == "__main__":
    main()
