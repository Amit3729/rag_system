import logging
import os
import re
import tempfile
from dataclasses import dataclass
from typing import Annotated
import asyncio
import json
from fastapi.responses import StreamingResponse

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from faster_whisper import WhisperModel

from app.api._utils import get_owned_room_or_404
from app.db.mongodb import get_database
from app.dependencies.auth import get_current_user
from app.services.chat_service import ChatService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["voice"])

DEFAULT_VOICE = "en-US-AriaNeural"

# ─── Whisper singleton ────────────────────────────────────────────────────────

_whisper: WhisperModel | None = None

WHISPER_MODEL_SIZE = "medium"
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"

def _get_whisper() -> WhisperModel:
    global _whisper
    if _whisper is None:
        logger.info(
            "Loading faster-whisper model (%s / %s / %s)...",
            WHISPER_MODEL_SIZE,
            WHISPER_DEVICE,
            WHISPER_COMPUTE_TYPE,
        )
        _whisper = WhisperModel(
            WHISPER_MODEL_SIZE,
            device=WHISPER_DEVICE,
            compute_type=WHISPER_COMPUTE_TYPE,
        )
        logger.info("faster-whisper ready.")
    return _whisper


# ─── Constants ────────────────────────────────────────────────────────────────

MAX_BYTES = 25 * 1024 * 1024
SUPPORTED_WHISPER_LANGUAGES = ("ne", "en")

ALLOWED_MIME = {
    "audio/webm",
    "audio/ogg",
    "audio/wav",
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/x-m4a",
    "audio/m4a",
    "audio/aac",
    "audio/flac",
    "audio/3gpp",
    "audio/3gpp2",
    "video/webm",
    "video/mp4",
    "application/octet-stream",
}

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
LATIN_RE = re.compile(r"[A-Za-z]")


# ─── Shared helpers ───────────────────────────────────────────────────────────

def _check_mime(file: UploadFile) -> None:
    ct = (file.content_type or "").split(";")[0].strip()
    if ct and ct not in ALLOWED_MIME:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported audio type '{ct}'.",
        )


async def _read_bytes(file: UploadFile) -> bytes:
    data = await file.read()
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Audio file too large (max 25 MB).")
    if not data:
        raise HTTPException(422, "Received empty audio file.")
    return data


@dataclass
class _TranscriptionCandidate:
    language: str
    transcript: str
    info: object
    score: float


def _join_segments(segments: list) -> str:
    return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()


def _ratio(pattern: re.Pattern[str], text: str) -> float:
    if not text:
        return 0.0
    chars = [c for c in text if not c.isspace()]
    if not chars:
        return 0.0
    hits = pattern.findall(text)
    return len(hits) / max(len(chars), 1)


def _script_bonus(transcript: str, language: str) -> float:
    """
    Small bonus to help choose between forced 'ne' and 'en'.
    This does NOT replace model confidence; it only nudges tie-breaks.
    """
    devanagari_ratio = _ratio(DEVANAGARI_RE, transcript)
    latin_ratio = _ratio(LATIN_RE, transcript)

    if language == "ne":
        return (devanagari_ratio * 0.90) - (latin_ratio * 0.20)
    if language == "en":
        return (latin_ratio * 0.55) - (devanagari_ratio * 0.25)
    return 0.0


def _safe_probability(info: object) -> float:
    try:
        return float(getattr(info, "language_probability", 0.0) or 0.0)
    except Exception:
        return 0.0


def _score_segments(segments: list, transcript: str) -> float:
    if not transcript:
        return float("-inf")

    avg_logprobs = []
    no_speech_probs = []

    for segment in segments:
        avg_logprob = getattr(segment, "avg_logprob", None)
        no_speech_prob = getattr(segment, "no_speech_prob", None)

        if avg_logprob is not None:
            avg_logprobs.append(float(avg_logprob))
        if no_speech_prob is not None:
            no_speech_probs.append(float(no_speech_prob))

    score = sum(avg_logprobs) / len(avg_logprobs) if avg_logprobs else 0.0

    if no_speech_probs:
        score -= (sum(no_speech_probs) / len(no_speech_probs)) * 0.25

    if len(transcript.strip()) < 2:
        score -= 2.0

    return score


def _pick_supported_language_from_info(info: object) -> str | None:
    detected_language = str(getattr(info, "language", "") or "").strip().lower()
    if detected_language in SUPPORTED_WHISPER_LANGUAGES:
        return detected_language

    raw_probs = getattr(info, "all_language_probs", None) or []
    best_language: str | None = None
    best_score = float("-inf")

    for item in raw_probs:
        if not isinstance(item, (tuple, list)) or len(item) < 2:
            continue

        language, probability = item[0], item[1]
        language_code = str(language).strip().lower()

        if language_code not in SUPPORTED_WHISPER_LANGUAGES:
            continue

        prob = float(probability)
        if prob > best_score:
            best_language = language_code
            best_score = prob

    return best_language


def _language_prompt(language: str) -> str | None:
    if language == "ne":
        return "यो अडियो नेपाली भाषामा छ।"
    if language == "en":
        return "This audio is in English."
    return None


def _transcribe_candidate(
    model: WhisperModel,
    audio_path: str,
    language: str,
) -> _TranscriptionCandidate:
    segments, info = model.transcribe(
        audio_path,
        language=language,
        task="transcribe",
        beam_size=5,
        best_of=5,
        temperature=0.0,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
        condition_on_previous_text=False,
        initial_prompt=_language_prompt(language),
    )

    segment_list = list(segments)
    transcript = _join_segments(segment_list)

    score = _score_segments(segment_list, transcript)
    score += _script_bonus(transcript, language)
    score += _safe_probability(info) * 0.20

    return _TranscriptionCandidate(
        language=language,
        transcript=transcript,
        info=info,
        score=score,
    )


def _detect_supported_language_hint(model: WhisperModel, audio_path: str) -> str | None:
    """
    Lightweight detection pass used only as a hint.
    Final choice still comes from comparing explicit 'ne' vs 'en' transcriptions.
    """
    try:
        _segments, info = model.transcribe(
            audio_path,
            task="transcribe",
            beam_size=1,
            best_of=1,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500),
            condition_on_previous_text=False,
            language_detection_threshold=0.5,
            language_detection_segments=2,
        )
        return _pick_supported_language_from_info(info)
    except Exception:
        logger.warning("Language hint detection failed; falling back to direct comparison.", exc_info=True)
        return None


def _transcribe_bytes(audio_bytes: bytes) -> str:
    model = _get_whisper()

    with tempfile.NamedTemporaryFile(suffix=".audio", delete=True) as tmp:
        tmp.write(audio_bytes)
        tmp.flush()

        detected_hint = _detect_supported_language_hint(model, tmp.name)

        candidates = [
            _transcribe_candidate(model, tmp.name, "ne"),
            _transcribe_candidate(model, tmp.name, "en"),
        ]

        if detected_hint in SUPPORTED_WHISPER_LANGUAGES:
            for candidate in candidates:
                if candidate.language == detected_hint:
                    candidate.score += 0.25
                    break

        best_candidate = max(candidates, key=lambda candidate: candidate.score)

    logger.info(
        "Transcription done | chosen=%s detected_hint=%s prob=%.2f text_len=%d score=%.4f",
        best_candidate.language,
        detected_hint or "none",
        _safe_probability(best_candidate.info),
        len(best_candidate.transcript),
        best_candidate.score,
    )

    return best_candidate.transcript


async def _run_rag(room_id: str, user_id: str, transcript: str) -> dict:
    db = get_database()
    await get_owned_room_or_404(db, room_id, user_id)
    result = await ChatService().chat(
        room_id=room_id,
        user_id=user_id,
        user_query=transcript,
    )
    return result


async def _synthesize(text: str, voice: str) -> bytes:
    import io
    import edge_tts

    communicate = edge_tts.Communicate(text, voice)
    buf = io.BytesIO()

    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            buf.write(chunk["data"])

    buf.seek(0)
    return buf.read()


# ─── ONLY ENDPOINT: Speech → RAG → Speech ────────────────────────────────────

@router.post("/live", summary="Speech → RAG → Speech")
async def voice_live(
    audio: Annotated[UploadFile, File(description="Voice recording")],
    room_id: Annotated[str, Form(min_length=24, max_length=24)],
    voice: Annotated[str, Form()] = DEFAULT_VOICE,
    current_user: str = Depends(get_current_user),
):
    """
    Speech-to-speech pipeline:
      1. faster-whisper transcribes internally
      2. RAG generates answer
      3. Edge TTS returns answer audio
    """
    import base64

    _check_mime(audio)
    audio_bytes = await _read_bytes(audio)

    try:
        transcript = _transcribe_bytes(audio_bytes)
    except Exception as exc:
        logger.error("voice_live: transcription failed", exc_info=True)
        raise HTTPException(500, "Transcription failed.") from exc

    if not transcript:
        raise HTTPException(422, "No speech detected in the audio.")

    try:
        result = await _run_rag(room_id, current_user, transcript)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("voice_live: RAG failed", exc_info=True)
        raise HTTPException(500, "Failed to process chat.") from exc

    answer = str(result.get("answer", ""))

    audio_b64: str | None = None
    try:
        mp3_bytes = await _synthesize(answer, voice)
        audio_b64 = base64.b64encode(mp3_bytes).decode()
    except Exception:
        logger.warning("voice_live: TTS failed — returning text fallback.", exc_info=True)

    return {
        "transcript": transcript,
        "answer": answer,
        "timestamp": str(result.get("timestamp", "")),
        "used_web_search": bool(result.get("used_web_search", False)),
        "ingested_to_qdrant": bool(result.get("ingested_to_qdrant", False)),
        "quality_score": float(result.get("quality_score") or 0.0),
        "total_docs": int(result.get("total_docs") or 0),
        "audio_base64": audio_b64,
        "audio_mime": "audio/mpeg" if audio_b64 else None,
    }

def __sse_event(event: str, data: dict):
    """Format a  single server-sent event."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"

@router.post("/stream",summary="Speech ->streaming transcript -> Rag->speech")
async def voice_stream(
    audio: Annotated[UploadFile, File(description="Voice recording")],
    room_id: Annotated[str, Form(min_length=24, max_length=24)],
    voice: Annotated[str, Form()] = DEFAULT_VOICE,
    current_user: str = Depends(get_current_user),
):
    """
    Streaming speech-to-speech pipeline via Server-Sent Events.
 
    Events emitted in order:
      lang              – detected language code
      chunk             – one Whisper segment (text, start, end)
      transcription_done – full transcript assembled
      status            – progress message ("Generating answer…")
      answer            – RAG result (answer + metadata)
      audio             – base64-encoded TTS mp3
      done              – stream finished
      error             – something went wrong (stream ends)
    """
    _check_mime(audio)
    audio_bytes = await _read_bytes(audio)
    
    #capture the running event loop so the thread can post back into it
    loop = asyncio.get_event_loop()

    async def generate():
        import base64

        queue: asyncio.Queue = asyncio.Queue()

        #Blocking work run in a thread  so we never stall the event loop

        def _run_transcription():
            try:
                model = _get_whisper()

                with tempfile.NamedTemporaryFile(suffix=".audio", delete=+False) as tmp:
                    tmp.write(audio_bytes)
                    tmp.flush()
                    tmp_path = tmp.name
                try:
                    #Quick language hint
                    detection_lang =(
                        _detect_supported_language_hint(model, tmp_path) or "ne"  # Default to Nepali if unsure

                    )
                    loop.call_soon_threadsafe(queue.put_nowait, ("lang",{"language": detection_lang}),)

                    #Stream segments  lazily
                    #at the time as decoding  progress, so get real chunk
                    segments, info = model.transcribe(
                        tmp_path,
                        language=detection_lang,
                        task="transcribe",
                        beam_size=5,
                        best_of=5,
                        temperature=0.0,
                        vad_filter=True,
                        vad_parameters=dict(min_silence_duration_ms=500),
                        condition_on_previous_text=False,
                        initial_prompt=_language_prompt(detection_lang),
                    )
                    for segment in segments:
                        text = segment.text.strip()
                        if text:
                            loop.call_soon_threadsafe(
                                queue.put_nowait,(
                                    "chunk",
                                    {
                                        "text": text,
                                        "start": round(segment.start,2),
                                        "end": round(segment.end,2),
                                    },
                                )
                            )
                finally:
                    os.unlink(tmp_path)
            except Exception as exc:
                logger.error("voice_stream: transcription failed", exc_info=True)
                loop.call_soon_threadsafe(
                    queue.put_nowait,
                    ("error", {"message": "Transcription failed:{exc}"}),
                )
            finally:
                #Signal async consumer  that the thread is done
                loop.call_soon_threadsafe(queue.put_nowait, ("transcription_done", {}))
        
        transcription_future = loop.run_in_executor(None, _run_transcription)

        #consume  queue events and forward them as SSE

        full_parts: list[str] = []
        error_occurred = False
        while True:
            event_type, data = await queue.get()
            yield __sse_event(event_type, data)

            if event_type == "chunk":
                full_parts.append(data["text"])
            elif event_type == "error":
                error_occurred = True
                break
            elif event_type == "transcription_done":
                break
        #Thread fully exited  before continue
        await transcription_future

        if error_occurred:
            return
        transcript = " ".join(full_parts).strip()
        if not transcript:
            yield __sse_event("error", {"message": "No speech detected in the audio."})
            return
        
        # ── RAG ───────────────────────────────────────────────────────────────
        yield __sse_event("status", {"message": "Generating answer…"})
        try:
            result = await _run_rag(room_id, current_user, transcript)
        except HTTPException as exc:
            yield __sse_event("error", {"message": exc.detail})
            return
        except Exception as exc:
            logger.error("voice_stream: RAG failed", exc_info=True)
            yield __sse_event("error", {"message": "RAG processing failed."})
            return
 
        answer = str(result.get("answer", ""))
        yield __sse_event(
            "answer",
            {
                "answer": answer,
                "transcript": transcript,
                "timestamp": str(result.get("timestamp", "")),
                "used_web_search": bool(result.get("used_web_search", False)),
                "quality_score": float(result.get("quality_score") or 0.0),
                "total_docs": int(result.get("total_docs") or 0),
            },
        )
 
        # ── TTS ───────────────────────────────────────────────────────────────
        yield __sse_event("status", {"message": "Synthesising speech…"})
        try:
            mp3_bytes = await _synthesize(answer, voice)
            audio_b64 = base64.b64encode(mp3_bytes).decode()
            yield __sse_event(
                "audio",
                {"audio_base64": audio_b64, "audio_mime": "audio/mpeg"},
            )
        except Exception:
            logger.warning("voice_stream: TTS failed — text-only fallback.", exc_info=True)
            yield __sse_event("audio", {"audio_base64": None, "audio_mime": None})
 
        yield __sse_event("done", {})
 
    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # disables Nginx buffering if behind proxy
        },
    )
