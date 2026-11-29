"""Stage 1: Audio transcription with word-level timestamps and JSON caching."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

from stages.schemas import SentenceSegment, TranscriptResult, WordTimestamp


def get_audio_duration(audio_path: str | Path) -> float:
    """Return exact audio duration in seconds using PyAV."""
    import av

    path = Path(audio_path)
    with av.open(str(path)) as container:
        if container.duration is not None:
            return float(container.duration) / 1_000_000.0
        for stream in container.streams.audio:
            if stream.duration is not None and stream.time_base is not None:
                return float(stream.duration * stream.time_base)
        # Fallback: decode packets to measure end PTS
        max_end = 0.0
        for frame in container.decode(audio=0):
            if frame.pts is not None and frame.time_base is not None:
                end = float(frame.pts * frame.time_base) + float(frame.samples) / float(frame.sample_rate)
                if end > max_end:
                    max_end = end
        if max_end > 0.0:
            return max_end
    raise RuntimeError(f"Could not determine audio duration for {path}")


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def _group_words_into_sentences(
    words: list[WordTimestamp],
    pause_threshold: float = 0.45,
    max_clause_words: int = 12,
) -> list[SentenceSegment]:
    """Group word timestamps into natural spoken clauses/sentences for annotation pacing."""
    if not words:
        return []

    sentences: list[SentenceSegment] = []
    buf: list[WordTimestamp] = []

    for i, w in enumerate(words):
        buf.append(w)
        token = w.word.strip()
        ends_sentence = token.endswith((".", "?", "!", "।"))
        ends_clause = token.endswith((",", ";", ":")) and len(buf) >= 6
        too_long = len(buf) >= max_clause_words and i + 1 < len(words) and words[i + 1].word.strip().lower() in (
            "step",
            "using",
            "so",
            "since",
            "and",
            "which",
            "where",
            "substituting",
        )
        long_pause = False
        if i + 1 < len(words):
            gap = words[i + 1].start - w.end
            if gap >= pause_threshold:
                long_pause = True

        if ends_sentence or ends_clause or too_long or long_pause or i == len(words) - 1:
            text = " ".join(item.word.strip() for item in buf).strip()
            if text:
                sentences.append(
                    SentenceSegment(
                        text=text,
                        start=buf[0].start,
                        end=max(buf[-1].end, buf[0].start + 0.05),
                        words=list(buf),
                    )
                )
            buf = []

    return sentences


def transcribe_audio(
    audio_path: str | Path,
    model_size: str = "base",
    cache_dir: str | Path = ".cache",
    use_cache: bool = True,
    language: Optional[str] = None,
) -> TranscriptResult:
    """Transcribe English/Hindi/Hinglish audio with faster-whisper and word timestamps.

    Caches the validated TranscriptResult to JSON keyed by audio SHA-256 and model size.
    """
    audio_file = Path(audio_path)
    if not audio_file.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_file}")

    cache_root = Path(cache_dir)
    cache_root.mkdir(parents=True, exist_ok=True)
    digest = _file_sha256(audio_file)[:16]
    lang_tag = language or "auto"
    cache_path = cache_root / f"transcript_{digest}_{model_size}_{lang_tag}_v2.json"

    if use_cache and cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        return TranscriptResult.model_validate(data)

    from faster_whisper import WhisperModel
    import av

    # Guard against older PyAV (<12) builds that lack `metadata_errors` without calling inspect.signature on Cython builtins
    if not getattr(av.open, "_compat_wrapped", False):
        _orig_av_open = av.open

        def _compat_av_open(*args, **kwargs):
            try:
                return _orig_av_open(*args, **kwargs)
            except TypeError as exc:
                if "metadata_errors" in str(exc) and "metadata_errors" in kwargs:
                    kwargs = dict(kwargs)
                    kwargs.pop("metadata_errors", None)
                    return _orig_av_open(*args, **kwargs)
                raise

        _compat_av_open._compat_wrapped = True  # type: ignore[attr-defined]
        av.open = _compat_av_open  # type: ignore[assignment]

    exact_duration = get_audio_duration(audio_file)
    whisper_dir = cache_root / "whisper"
    whisper_dir.mkdir(parents=True, exist_ok=True)
    try:
        model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            download_root=str(whisper_dir),
            local_files_only=True,
        )
    except Exception:
        model = WhisperModel(
            model_size,
            device="cpu",
            compute_type="int8",
            download_root=str(whisper_dir),
        )

    # language=None auto-detects English, Hindi, or Hinglish code-switching
    segments, info = model.transcribe(
        str(audio_file),
        language=language,
        word_timestamps=True,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
    )

    words: list[WordTimestamp] = []
    for seg in segments:
        if seg.words:
            for w in seg.words:
                clean = w.word.strip()
                if not clean:
                    continue
                start = max(0.0, min(float(w.start), exact_duration))
                end = max(start + 0.02, min(float(w.end), exact_duration))
                words.append(
                    WordTimestamp(
                        word=clean,
                        start=round(start, 3),
                        end=round(end, 3),
                        probability=round(float(w.probability), 3)
                        if w.probability is not None
                        else None,
                    )
                )
        else:
            # Fallback if word timestamps absent on a segment
            seg_text = seg.text.strip()
            if seg_text:
                tokens = seg_text.split()
                seg_start = max(0.0, float(seg.start))
                seg_end = max(seg_start + 0.05, min(float(seg.end), exact_duration))
                dt = (seg_end - seg_start) / max(len(tokens), 1)
                for idx, tok in enumerate(tokens):
                    words.append(
                        WordTimestamp(
                            word=tok,
                            start=round(seg_start + idx * dt, 3),
                            end=round(seg_start + (idx + 1) * dt, 3),
                        )
                    )

    sentences = _group_words_into_sentences(words)
    result = TranscriptResult(
        language=info.language or "en",
        language_probability=round(float(info.language_probability or 1.0), 4),
        duration=round(float(exact_duration), 3),
        words=words,
        sentences=sentences,
    )

    try:
        cache_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    except OSError:
        pass
    return result
