from datetime import datetime
import base64
import io
import os
import tempfile
import requests
import streamlit as st
import json


# ──────────────────────────────────────────────────────────────────────────────
#   CONFIGURATION
# ──────────────────────────────────────────────────────────────────────────────

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")

AUTH_REGISTER_ENDPOINT = f"{API_BASE_URL}/auth/register"
AUTH_LOGIN_ENDPOINT = f"{API_BASE_URL}/auth/login"

ROOMS_BASE_URL = f"{API_BASE_URL}/rooms"
CREATE_ROOM_ENDPOINT = f"{ROOMS_BASE_URL}/create_room"
LIST_ROOMS_ENDPOINT = f"{ROOMS_BASE_URL}/"

CHAT_ENDPOINT = f"{API_BASE_URL}/chat/"
HISTORY_ENDPOINT_TEMPLATE = f"{API_BASE_URL}/chat/history/{{room_id}}"
TITLE_ENDPOINT_TEMPLATE = f"{ROOMS_BASE_URL}/{{room_id}}/generate_title"
SET_LAST_ROOM_ENDPOINT = f"{API_BASE_URL}/user/me/last_room/{{room_id}}"
HEALTH_ENDPOINT = f"{API_BASE_URL}/health/"

VOICE_LIVE_ENDPOINT = f"{API_BASE_URL}/voice/live"

VOICE_STREAM_ENDPOINT = f"{API_BASE_URL}/voice/stream"

DEBUG = False

from app.kyc.schema import TYPE_IMAGE, UPLOAD_TYPES

KYC_CANCEL_WORDS = {"cancel", "exit", "quit", "stop"}

st.set_page_config(
    page_title="Krishi Sahayogi – कृषि सहयोगी",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
#   SESSION STATE
# ──────────────────────────────────────────────────────────────────────────────

st.session_state.setdefault("messages", [])
st.session_state.setdefault("room_id", None)
st.session_state.setdefault("last_loaded_room_id", None)
st.session_state.setdefault("access_token", None)
st.session_state.setdefault("refresh_token", None)
st.session_state.setdefault("rooms", [])
st.session_state.setdefault("title_generated", False)
st.session_state.setdefault("last_live_mic_id", None)
st.session_state.setdefault("mic_open", False)

st.session_state.setdefault("last_tts_audio_bytes", None)
st.session_state.setdefault("last_tts_audio_mime", None)
st.session_state.setdefault("last_tts_error", None)
st.session_state.setdefault("agent", None)
st.session_state.setdefault("kyc_bank_selection_active", False)
st.session_state.setdefault("kyc_active_room_id", None)
st.session_state.setdefault("kyc_upload_paths", {})
st.session_state.setdefault("kyc_upload_nonce", 0)

# ──────────────────────────────────────────────────────────────────────────────
#   HELPERS
# ──────────────────────────────────────────────────────────────────────────────

def auth_headers():
    if not st.session_state.access_token:
        return {}
    return {"Authorization": f"Bearer {st.session_state.access_token}"}


def api_error_message(resp, fallback: str):
    try:
        payload = resp.json()
    except ValueError:
        payload = None

    if isinstance(payload, dict):
        detail = payload.get("detail")
        if isinstance(detail, str) and detail.strip():
            return detail.strip()

    text = (resp.text or "").strip()
    return text or fallback


def safe_get_rooms():
    if not st.session_state.access_token:
        return []

    try:
        resp = requests.get(LIST_ROOMS_ENDPOINT, headers=auth_headers(), timeout=10)
        if resp.status_code == 200:
            return resp.json() or []
        if resp.status_code == 401:
            st.session_state.access_token = None
            st.session_state.refresh_token = None
            st.warning("Session expired. Please login again.")
            return []
        if resp.status_code == 404:
            return []
        st.warning(f"Could not load rooms ({resp.status_code})")
        return []
    except requests.exceptions.RequestException:
        st.warning("Backend बाट room सूची ल्याउन सकेन।")
        return []


def create_new_room():
    default_name = datetime.now().strftime("Krishi Chat %Y-%m-%d %H:%M")
    try:
        resp = requests.post(
            CREATE_ROOM_ENDPOINT,
            params={"name": default_name},
            headers=auth_headers(),
            timeout=10,
        )
        if resp.status_code in (200, 201):
            data = resp.json() or {}
            new_room_id = data.get("room_id")
            if new_room_id:
                reset_local_kyc_state()
                st.session_state.room_id = new_room_id
                st.session_state.messages = []
                st.session_state.last_loaded_room_id = None
                st.session_state.title_generated = False
                st.session_state.rooms = []
                mark_last_room(new_room_id)
                st.success("नयाँ कुराकानी तयार भयो।")
                st.rerun()
            else:
                st.error("room_id प्राप्त भएन।")
        else:
            st.error(f"Room create failed: {api_error_message(resp, 'Request failed')}")
    except requests.exceptions.RequestException as e:
        st.error(f"Room create error: {str(e)}")


def delete_room(room_id: str):
    try:
        delete_url = f"{ROOMS_BASE_URL}/{room_id}"
        d = requests.delete(delete_url, headers=auth_headers(), timeout=8)
        if d.status_code in (200, 204):
            if st.session_state.room_id == room_id:
                reset_local_kyc_state()
                st.session_state.room_id = None
                st.session_state.messages = []
                st.session_state.last_loaded_room_id = None
                st.session_state.title_generated = False
            st.session_state.rooms = []
            st.success("कुराकानी मेटाइयो।")
            st.rerun()
        else:
            st.error(f"Delete failed: {d.status_code} - {d.text[:120]}")
    except Exception as e:
        st.error(f"त्रुटि: {str(e)}")


def load_history_if_needed():
    if (
        st.session_state.access_token
        and st.session_state.room_id
        and st.session_state.last_loaded_room_id != st.session_state.room_id
    ):
        with st.spinner("Loading previous conversation..."):
            try:
                url = HISTORY_ENDPOINT_TEMPLATE.format(room_id=st.session_state.room_id)
                resp = requests.get(url, headers=auth_headers(), timeout=10)
                if resp.status_code == 200:
                    data = resp.json()
                    if isinstance(data, list):
                        st.session_state.messages = data
                elif resp.status_code == 401:
                    st.session_state.access_token = None
                    st.session_state.refresh_token = None
                    st.warning("Session expired. Please login again.")
                elif resp.status_code == 404:
                    st.session_state.room_id = None
                    st.session_state.messages = []
                    st.warning("Selected room was not found.")
            except requests.exceptions.RequestException:
                pass
        st.session_state.last_loaded_room_id = st.session_state.room_id


def try_generate_title_after_chat(current_room_id: str):
    if st.session_state.get("title_generated", False):
        return
    if len(st.session_state.messages) < 4:
        return

    try:
        title_url = TITLE_ENDPOINT_TEMPLATE.format(room_id=current_room_id)
        r = requests.post(
            title_url,
            json={"max_messages": 6, "max_words": 8},
            headers=auth_headers(),
            timeout=15,
        )
        if r.status_code == 401:
            st.session_state.access_token = None
            st.session_state.refresh_token = None
            st.warning("Session expired. Please login again.")
            return
        if r.status_code == 404:
            st.session_state.room_id = None
            st.session_state.messages = []
            st.session_state.rooms = []
            st.toast("Room not found. Create a new conversation.", icon="⚠️")
            return
        if r.status_code != 200:
            st.toast(
                f"Title gen failed: {api_error_message(r, f'Status {r.status_code}')}",
                icon="⚠️",
            )
            return

        new_title = (r.json().get("title") or "").strip()
        if new_title:
            st.session_state.title_generated = True
            st.session_state.rooms = []
            st.toast(f"शीर्षक सेट भयो: {new_title}", icon="✅")
            st.rerun()
    except Exception as e:
        st.toast(f"Title Error: {str(e)}", icon="⚠️")


def mark_last_room(room_id):
    if not st.session_state.access_token or not room_id:
        return
    try:
        url = SET_LAST_ROOM_ENDPOINT.format(room_id=room_id)
        requests.patch(url, headers=auth_headers(), timeout=6)
    except Exception:
        pass


def reset_local_kyc_state():
    st.session_state.agent = None
    st.session_state.kyc_bank_selection_active = False
    st.session_state.kyc_active_room_id = None
    st.session_state.kyc_upload_paths = {}
    st.session_state.kyc_upload_nonce += 1


def sync_local_kyc_room():
    active_room_id = st.session_state.get("kyc_active_room_id")
    current_room_id = st.session_state.get("room_id")
    if active_room_id and active_room_id != current_room_id:
        reset_local_kyc_state()


def get_kyc_intent_detector():
    from app.chains.kyc_router import detect_kyc_intent

    return detect_kyc_intent


def get_kyc_runtime():
    from app.kyc.agent import KYCAgent
    from app.kyc.api import fetch_kyc_schema, get_kyc_details, submit_kyc_form

    return KYCAgent, fetch_kyc_schema, get_kyc_details, submit_kyc_form


def get_kyc_bank_helpers():
    from app.services.kyc_service import (
        bank_api_unreachable_message,
        format_bank_menu,
        get_banks,
        resolve_bank_id,
    )

    return get_banks, format_bank_menu, resolve_bank_id, bank_api_unreachable_message


def kyc_markdown(text: str) -> str:
    """KYC replies are plain text with single newlines; make Markdown keep them as line breaks."""
    return "\n".join(line + "  " if line.strip() else line for line in (text or "").split("\n"))


def get_kyc_upload_fields(agent) -> dict:
    if not agent:
        return {}
    return {
        key: meta
        for key, meta in agent.schema.items()
        if meta.get("type") in UPLOAD_TYPES
    }


def is_kyc_upload_saved(agent, key: str) -> bool:
    if not agent:
        return False
    path = agent.collected_data.get(key)
    return isinstance(path, str) and os.path.isfile(path)


def get_pending_required_kyc_uploads(agent) -> list[str]:
    pending = []
    for key, meta in get_kyc_upload_fields(agent).items():
        if meta.get("required") and not is_kyc_upload_saved(agent, key):
            pending.append(key)
    return pending


def persist_kyc_upload(uploaded_file, room_id: str, field_key: str) -> str:
    original_name = uploaded_file.name or field_key
    _, ext = os.path.splitext(original_name)
    base_dir = os.path.join(tempfile.gettempdir(), "krishi_kyc_uploads", room_id)
    os.makedirs(base_dir, exist_ok=True)
    target_path = os.path.join(base_dir, f"{field_key}{ext or '.bin'}")

    with open(target_path, "wb") as handle:
        handle.write(uploaded_file.getbuffer())

    return target_path


def submit_local_kyc_submission(completion_ack: str | None = None) -> str:
    agent = st.session_state.get("agent")
    if not agent:
        return "No active KYC session. Say 'kyc' to start."

    pending_required = get_pending_required_kyc_uploads(agent)
    if pending_required:
        labels = ", ".join(agent.schema[key].get("label") or key for key in pending_required)
        return f"Please upload the required documents first: {labels}."

    if completion_ack is None:
        completion_ack = agent.pop_completion_ack()

    _, _, _, submit_kyc_form = get_kyc_runtime()

    try:
        result = submit_kyc_form(
            data=agent.collected_data,
            bank_id=agent.bank_id,
            schema={"fields": agent.schema},
        )
    except Exception as e:
        if completion_ack:
            return f"{completion_ack}\n❌ Submission failed: {e}"
        return f"❌ Submission failed: {e}"

    reset_local_kyc_state()

    if result.get("success"):
        missing = result.get("missing_required", [])
        msg = "✅ KYC submitted successfully!"
        if missing:
            msg += f"\n⚠️ Still missing: {', '.join(missing)}"
        if completion_ack:
            msg = f"{completion_ack}\n{msg}"
        return msg

    if completion_ack:
        return f"{completion_ack}\n⚠️ Submission response: {result}"
    return f"⚠️ Submission response: {result}"


def start_local_kyc_session(room_id: str, bank_id: str, banks: dict[str, str]) -> str:
    bank_name = banks.get(bank_id, f"Bank {bank_id}")

    try:
        KYCAgent, fetch_kyc_schema, _, _ = get_kyc_runtime()
        schema = fetch_kyc_schema(bank_id=bank_id)
        agent = KYCAgent(schema, bank_id=bank_id)
    except Exception as e:
        return f"❌ Could not start KYC for {bank_name}: {e}"

    st.session_state.agent = agent
    st.session_state.kyc_bank_selection_active = False
    st.session_state.kyc_active_room_id = room_id
    st.session_state.kyc_upload_paths = {}

    upload_fields = get_kyc_upload_fields(agent)
    first_q = agent.next_step()

    if not first_q and not upload_fields:
        reset_local_kyc_state()
        return f"✅ KYC already complete for {bank_name}."

    if first_q and upload_fields:
        return (
            f"Starting KYC for {bank_name}.\n"
            f"{first_q}\n"
            "This bank also requires document upload. Use the KYC Documents section below."
        )

    if first_q:
        return f"Starting KYC for {bank_name}.\n{first_q}"

    return (
        f"Starting KYC for {bank_name}.\n"
        "This bank requires document upload. Use the KYC Documents section below, then submit KYC."
    )


def handle_local_kyc_turn(room_id: str, prompt: str) -> str | None:
    detect_kyc_intent = get_kyc_intent_detector()
    raw_prompt = prompt.strip()
    lowered = raw_prompt.lower()

    if lowered in KYC_CANCEL_WORDS and (
        st.session_state.get("agent") or st.session_state.get("kyc_bank_selection_active")
    ):
        reset_local_kyc_state()
        return "KYC session cancelled."

    if st.session_state.get("kyc_bank_selection_active"):
        get_banks, format_bank_menu, resolve_bank_id, unreachable = get_kyc_bank_helpers()
        try:
            banks = get_banks()
        except Exception as e:
            return unreachable(e)
        bank_id = resolve_bank_id(raw_prompt, banks)
        if not bank_id:
            return f"I didn't recognize that bank.\n{format_bank_menu(banks)}"
        return start_local_kyc_session(room_id, bank_id, banks)

    agent = st.session_state.get("agent")
    if agent:
        reply = agent.process_user_input(raw_prompt)
        if reply is not None:
            return reply

        completion_ack = agent.pop_completion_ack()
        upload_fields = get_kyc_upload_fields(agent)
        pending_required = get_pending_required_kyc_uploads(agent)

        if pending_required:
            labels = ", ".join(agent.schema[key].get("label") or key for key in pending_required)
            message = f"Please upload the required documents below: {labels}."
            return f"{completion_ack}\n{message}" if completion_ack else message

        if upload_fields:
            message = "Text details are complete. Upload any remaining documents below, then submit KYC."
            return f"{completion_ack}\n{message}" if completion_ack else message

        return submit_local_kyc_submission(completion_ack=completion_ack)

    intent = detect_kyc_intent(raw_prompt)

    if intent["intent"] == "view":
        try:
            _, _, get_kyc_details, _ = get_kyc_runtime()
            return get_kyc_details()
        except Exception as e:
            return f"Could not fetch KYC details: {e}"

    if intent["intent"] == "start":
        get_banks, format_bank_menu, resolve_bank_id, unreachable = get_kyc_bank_helpers()
        try:
            banks = get_banks()
        except Exception as e:
            return unreachable(e)
        bank_id = resolve_bank_id(raw_prompt, banks)
        if not bank_id:
            st.session_state.kyc_bank_selection_active = True
            st.session_state.kyc_active_room_id = room_id
            return format_bank_menu(banks)
        return start_local_kyc_session(room_id, bank_id, banks)

    return None


def render_kyc_upload_section():
    agent = st.session_state.get("agent")
    if not agent:
        return

    # Show the upload section only if this bank's form has image or file fields.
    schema_fields = st.session_state.agent.schema
    needs_file = any(v.get("type") in UPLOAD_TYPES for v in schema_fields.values())
    if not needs_file:
        return

    upload_fields = get_kyc_upload_fields(agent)
    pending_required = get_pending_required_kyc_uploads(agent)

    st.markdown("---")
    st.subheader("KYC Documents")

    if pending_required:
        labels = ", ".join(agent.schema[key].get("label") or key for key in pending_required)
        st.info(f"Required upload(s): {labels}")
    else:
        st.success("Required KYC uploads are ready.")

    for key, meta in upload_fields.items():
        is_image = meta.get("type") == TYPE_IMAGE
        is_required = bool(meta.get("required"))
        label = meta.get("label") or key
        help_text = "Upload an image file." if is_image else "Upload a document file."
        if is_required:
            help_text = f"Required. {help_text}"

        uploader_key = (
            f"kyc_upload_{st.session_state.kyc_upload_nonce}_"
            f"{st.session_state.room_id}_{key}"
        )
        uploaded_file = st.file_uploader(
            f"{label}{' *' if is_required else ''}",
            type=["png", "jpg", "jpeg", "webp"] if is_image else None,
            accept_multiple_files=False,
            key=uploader_key,
            help=help_text,
        )

        if uploaded_file is not None:
            try:
                saved_path = persist_kyc_upload(uploaded_file, st.session_state.room_id, key)
                st.session_state.kyc_upload_paths[key] = saved_path
                agent.collected_data[key] = saved_path
                st.caption(f"Saved: {uploaded_file.name}")
                if is_image:
                    st.image(
                        uploaded_file.getvalue(),
                        caption=uploaded_file.name,
                        use_container_width=True,
                    )
            except Exception as e:
                st.error(f"Could not save {label}: {e}")
        elif is_kyc_upload_saved(agent, key):
            st.caption(f"Saved: {os.path.basename(str(agent.collected_data.get(key)))}")

    ready_to_submit = agent._current_field is None and not pending_required
    if ready_to_submit:
        if st.button("Submit KYC", type="primary", use_container_width=True, key=f"submit_kyc_{st.session_state.kyc_upload_nonce}"):
            with st.spinner("Submitting KYC..."):
                answer = submit_local_kyc_submission()
            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.rerun()
    elif agent._current_field is None:
        st.warning("Upload the required documents before submitting KYC.")


# ──────────────────────────────────────────────────────────────────────────────
#   VOICE HELPERS
# ──────────────────────────────────────────────────────────────────────────────

EXT_MAP = {
    "audio/webm": "voice.webm",
    "audio/mp4": "voice.mp4",
    "audio/x-m4a": "voice.m4a",
    "audio/m4a": "voice.m4a",
    "audio/ogg": "voice.ogg",
    "audio/wav": "voice.wav",
    "audio/mpeg": "voice.mp3",
    "audio/aac": "voice.aac",
    "video/webm": "voice.webm",
    "video/mp4": "voice.mp4",
}


def _build_audio_file(audio_bytes: bytes, mime: str):
    ct = (mime or "audio/wav").split(";")[0].strip().lower()
    filename = EXT_MAP.get(ct, "voice.webm")
    return (filename, io.BytesIO(audio_bytes), ct)


# def send_voice_get_voice(audio_bytes: bytes, room_id: str, mime: str, voice: str) -> dict | None:
#     try:
#         r = requests.post(
#             VOICE_LIVE_ENDPOINT,
#             files={"audio": _build_audio_file(audio_bytes, mime)},
#             data={"room_id": room_id, "voice": voice},
#             headers=auth_headers(),
#             timeout=120,
#         )
#         if r.status_code == 200:
#             return r.json()
#         elif r.status_code == 401:
#             st.session_state.access_token = None
#             st.error("Session expired — please login again.")
#         elif r.status_code == 422:
#             st.warning("आवाज पहिचान गर्न सकिएन। फेरि प्रयास गर्नुहोस्।")
#         else:
#             detail = r.json().get("detail", r.status_code) if r.content else r.status_code
#             st.error(f"Live voice error: {detail}")
#     except requests.exceptions.Timeout:
#         st.error("Request timed out — try again.")
#     except Exception as e:
#         st.error(f"Connection error: {e}")
#     return None
def send_voice_streaming(
    audio_bytes: bytes,
    room_id: str,
    mime: str,
    voice: str,
) -> dict | None:
    """
    POST to /voice/stream and consume the SSE response line-by-line,
    updating Streamlit placeholders in real time.
 
    Returns a dict with keys: transcript, answer, audio_base64, audio_mime
    or None on failure.
    """
    transcript_ph = st.empty()   # grows as chunks arrive
    status_ph = st.empty()       # shows current pipeline stage
 
    full_parts: list[str] = []
    answer: str | None = None
    audio_b64: str | None = None
    audio_mime = "audio/mpeg"
 
    try:
        with requests.post(
            VOICE_STREAM_ENDPOINT,
            files={"audio": _build_audio_file(audio_bytes, mime)},
            data={"room_id": room_id, "voice": voice},
            headers=auth_headers(),
            stream=True,
            timeout=180,
        ) as resp:
            if resp.status_code == 401:
                st.session_state.access_token = None
                st.error("Session expired — please login again.")
                return None
            if resp.status_code == 422:
                st.warning("आवाज पहिचान गर्न सकिएन। फेरि प्रयास गर्नुहोस्।")
                return None
            if resp.status_code != 200:
                st.error(f"Stream error {resp.status_code}: {resp.text[:200]}")
                return None
 
            current_event: str | None = None
 
            # SSE format: alternating "event: <name>" and "data: <json>" lines,
            # separated by blank lines.
            for raw_line in resp.iter_lines():
                line: str = (
                    raw_line.decode("utf-8") if isinstance(raw_line, bytes) else raw_line
                )
 
                if not line:
                    current_event = None   # blank line = frame boundary
                    continue
 
                if line.startswith("event:"):
                    current_event = line[6:].strip()
                    continue
 
                if not line.startswith("data:"):
                    continue
 
                try:
                    data: dict = json.loads(line[5:].strip())
                except json.JSONDecodeError:
                    continue
 
                # ── Handle each event type ────────────────────────────────
                if current_event == "lang":
                    lang = data.get("language", "?")
                    flag = "🇳🇵" if lang == "ne" else "🇬🇧"
                    status_ph.caption(f"{flag} Detected language: **{lang}**")
 
                elif current_event == "chunk":
                    full_parts.append(data.get("text", ""))
                    # Show growing transcript in real time
                    transcript_ph.markdown(
                        f"🎙️ *{' '.join(full_parts)}*"
                    )
 
                elif current_event == "transcription_done":
                    status_ph.caption("✅ Transcription complete")
 
                elif current_event == "status":
                    status_ph.caption(f"⏳ {data.get('message', '')}")
 
                elif current_event == "answer":
                    answer = data.get("answer", "")
                    # Clear the interim transcript display — the chat bubble
                    # will show both transcript and answer properly.
                    transcript_ph.empty()
                    status_ph.empty()
 
                elif current_event == "audio":
                    audio_b64 = data.get("audio_base64")
                    audio_mime = data.get("audio_mime") or "audio/mpeg"
 
                elif current_event == "error":
                    transcript_ph.empty()
                    status_ph.empty()
                    st.error(f"❌ {data.get('message', 'Unknown error')}")
                    return None
 
                elif current_event == "done":
                    transcript_ph.empty()
                    status_ph.empty()
                    break
 
    except requests.exceptions.Timeout:
        transcript_ph.empty()
        status_ph.empty()
        st.error("Request timed out — try again.")
        return None
    except Exception as exc:
        transcript_ph.empty()
        status_ph.empty()
        st.error(f"Streaming connection error: {exc}")
        return None
 
    if answer is None:
        return None
 
    return {
        "transcript": " ".join(full_parts).strip(),
        "answer": answer,
        "audio_base64": audio_b64,
        "audio_mime": audio_mime,
    }
 


def store_tts_audio_from_base64(audio_b64: str | None, audio_mime: str | None = "audio/mpeg") -> None:
    st.session_state.last_tts_audio_bytes = None
    st.session_state.last_tts_audio_mime = None
    st.session_state.last_tts_error = None

    if not audio_b64:
        st.session_state.last_tts_error = "TTS audio unavailable — showing text answer only."
        return

    try:
        st.session_state.last_tts_audio_bytes = base64.b64decode(audio_b64)
        st.session_state.last_tts_audio_mime = audio_mime or "audio/mpeg"
    except Exception as e:
        st.session_state.last_tts_audio_bytes = None
        st.session_state.last_tts_audio_mime = None
        st.session_state.last_tts_error = f"TTS audio decode failed: {str(e)}"


def render_last_tts_audio() -> None:
    if st.session_state.last_tts_error:
        st.warning(st.session_state.last_tts_error)

    if st.session_state.last_tts_audio_bytes:
        st.audio(
            st.session_state.last_tts_audio_bytes,
            format=st.session_state.last_tts_audio_mime or "audio/mpeg",
            autoplay=True
        )


# ──────────────────────────────────────────────────────────────────────────────
#   SIDEBAR
# ──────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("Krishi Sahayogi 🌾")
    st.caption("AI कृषि सहयोगी")

    st.markdown("---")
    st.caption("Backend status")
    try:
        r = requests.get(HEALTH_ENDPOINT, timeout=3)
        if r.status_code == 200:
            st.success("Backend running")
        else:
            st.warning(f"Backend responded {r.status_code}")
    except Exception:
        st.error("Cannot reach backend")

    st.markdown("---")
    st.subheader("Authentication")

    if st.session_state.access_token:
        st.success("Logged in")
        if st.button("Logout", use_container_width=True):
            reset_local_kyc_state()
            st.session_state.access_token = None
            st.session_state.refresh_token = None
            st.session_state.room_id = None
            st.session_state.messages = []
            st.session_state.rooms = []
            st.session_state.last_loaded_room_id = None
            st.session_state.title_generated = False
            st.session_state.last_live_mic_id = None
            st.session_state.mic_open = False
            st.session_state.last_tts_audio_bytes = None
            st.session_state.last_tts_audio_mime = None
            st.session_state.last_tts_error = None
            st.rerun()
    else:
        email = st.text_input("Email", key="auth_email")
        password = st.text_input("Password", type="password", key="auth_password")
        col1, col2 = st.columns(2)

        with col1:
            if st.button("Login", use_container_width=True):
                try:
                    resp = requests.post(
                        AUTH_LOGIN_ENDPOINT,
                        json={"email": email, "password": password},
                        timeout=10,
                    )
                    if resp.status_code == 200:
                        data = resp.json()
                        st.session_state.access_token = data.get("access_token")
                        st.session_state.refresh_token = data.get("refresh_token")
                        reset_local_kyc_state()
                        st.session_state.messages = []
                        st.session_state.room_id = data.get("last_room_id")
                        st.session_state.rooms = []
                        st.session_state.last_loaded_room_id = None
                        st.session_state.title_generated = False
                        st.success("Login सफल भयो.")
                        st.rerun()
                    else:
                        st.error(f"Login failed: {api_error_message(resp, 'Login request failed')}")
                except requests.exceptions.RequestException as e:
                    st.error(f"Login error: {str(e)}")

        with col2:
            if st.button("Register", use_container_width=True):
                try:
                    resp = requests.post(
                        AUTH_REGISTER_ENDPOINT,
                        json={"email": email, "password": password},
                        timeout=10,
                    )
                    if resp.status_code in (200, 201):
                        st.success("Register सफल भयो. अब Login गर्नुहोस्.")
                    else:
                        st.error(f"Register failed: {api_error_message(resp, 'Registration request failed')}")
                except requests.exceptions.RequestException as e:
                    st.error(f"Register error: {str(e)}")

    st.markdown("---")
    st.subheader("Conversations")

    if not st.session_state.access_token:
        st.info("कुराकानी सुरु गर्न Login गर्नुहोस्.")
    else:
        if st.button("➕ नयाँ कुराकानी", use_container_width=True, type="primary"):
            create_new_room()

        if not st.session_state.rooms:
            st.session_state.rooms = safe_get_rooms()
        rooms = st.session_state.rooms or []

        search = st.text_input("Search chats", key="room_search", placeholder="Search...")
        filtered = rooms
        if search.strip():
            s = search.strip().lower()
            filtered = [
                rr for rr in rooms
                if s in (rr.get("name") or "").lower() or s in (rr.get("id") or "").lower()
            ]

        if not filtered:
            st.info("अहिलेसम्म कुनै room छैन।")
        else:
            for rr in filtered:
                rid = rr.get("id")
                rname = rr.get("name") or rid
                is_active = rid == st.session_state.room_id
                label = f"➡️ {rname}" if is_active else rname
                col_a, col_b = st.columns([6, 1])

                with col_a:
                    if st.button(label, key=f"open_room_{rid}", use_container_width=True):
                        if rid != st.session_state.room_id:
                            reset_local_kyc_state()
                            st.session_state.room_id = rid
                            st.session_state.messages = []
                            st.session_state.last_loaded_room_id = None
                            st.session_state.title_generated = False
                            mark_last_room(rid)
                            st.rerun()

                with col_b:
                    if st.button("🗑️", key=f"del_room_{rid}", use_container_width=True):
                        delete_room(rid)

# ──────────────────────────────────────────────────────────────────────────────
#   MAIN AREA
# ──────────────────────────────────────────────────────────────────────────────

st.title("Krishi Sahayogi")
st.markdown("नेपाली तथा अंग्रेजीमा कृषि सम्बन्धी प्रश्न सोध्नुहोस्")

load_history_if_needed()
sync_local_kyc_room()

for msg in st.session_state.messages:
    role = msg.get("role", "assistant")
    content = msg.get("content", "")
    with st.chat_message("user" if role == "user" else "assistant"):
        st.markdown(content)

render_last_tts_audio()

local_kyc_active = bool(st.session_state.get("agent")) or bool(st.session_state.get("kyc_bank_selection_active"))

if st.session_state.access_token and st.session_state.room_id and not local_kyc_active:
    mic_label = "🎙️ Voice" if not st.session_state.mic_open else "✖️ Close mic"
    if st.button(mic_label, key="mic_toggle"):
        st.session_state.mic_open = not st.session_state.mic_open
        st.rerun()
elif st.session_state.access_token and st.session_state.room_id and local_kyc_active:
    st.caption("Voice input is disabled during KYC.")

if st.session_state.get("mic_open") and st.session_state.access_token and st.session_state.room_id and not local_kyc_active:
    VOICE_OPTIONS = {
        "English – Aria (Female)": "en-US-AriaNeural",
        "English – Guy (Male)": "en-US-GuyNeural",
        "Nepali – Hemkala (Female)": "ne-NP-HemkalaNeural",
        "Nepali – Sagar (Male)": "ne-NP-SagarNeural",
    }

    selected_label = st.selectbox(
        "AI voice",
        options=list(VOICE_OPTIONS.keys()),
        key="live_voice_select",
    )
    selected_voice = VOICE_OPTIONS[selected_label]

    audio_file = st.audio_input(
        "🔊 Click mic to record, click again to stop — AI will speak back",
        key="audio_input_live",
    )

    # if audio_file is not None:
    #     audio_id = id(audio_file)
    #     if audio_id != st.session_state.last_live_mic_id:
    #         st.session_state.last_live_mic_id = audio_id
    #         audio_file.seek(0)
    #         raw = audio_file.read()

    #         if raw:
    #             mime = getattr(audio_file, "type", "audio/wav") or "audio/wav"
    #             with st.spinner("🎙️ Thinking + speaking…"):
    #                 result = send_voice_get_voice(
    #                     raw,
    #                     st.session_state.room_id,
    #                     mime,
    #                     selected_voice,
    #                 )

    #             if result:
    #                 answer = result.get("answer", "")
    #                 audio_b64 = result.get("audio_base64")
    #                 audio_mime = result.get("audio_mime", "audio/mpeg")

    #                 transcript = str(result.get("transcript") or "").strip()
    #                 user_message = transcript or "🎤 Voice message"

    #                 st.session_state.messages.append({
    #                     "role": "user",
    #                     "content": user_message
    #                 })
                    
    #                 st.session_state.messages.append({
    #                     "role": "assistant",
    #                     "content": answer
    #                 })

    #                 store_tts_audio_from_base64(audio_b64, audio_mime)

    #                 try_generate_title_after_chat(st.session_state.room_id)
    #                 st.session_state.mic_open = False
    #                 st.rerun()
    if audio_file is not None:
        audio_id = id(audio_file)
        if audio_id != st.session_state.last_live_mic_id:
            st.session_state.last_live_mic_id = audio_id
            audio_file.seek(0)
            raw = audio_file.read()
    
            if raw:
                mime = getattr(audio_file, "type", "audio/wav") or "audio/wav"
    
                # No spinner — the streaming placeholders are the progress UI
                result = send_voice_streaming(
                    raw,
                    st.session_state.room_id,
                    mime,
                    selected_voice,
                )
    
                if result:
                    transcript = str(result.get("transcript") or "").strip()
                    answer     = result.get("answer", "")
                    audio_b64  = result.get("audio_base64")
                    audio_mime = result.get("audio_mime", "audio/mpeg")
    
                    st.session_state.messages.append({
                        "role": "user",
                        "content": transcript or "🎤 Voice message",
                    })
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                    })
    
                    store_tts_audio_from_base64(audio_b64, audio_mime)
                    try_generate_title_after_chat(st.session_state.room_id)
                    st.session_state.mic_open = False
                    st.rerun()
 
render_kyc_upload_section()

prompt_placeholder = "तपाईंको प्रश्न लेख्नुहोस् ... (धान, मकै, मल, मौसम, बिरुवा रोग आदि)"
if local_kyc_active:
    prompt_placeholder = "KYC का लागि उत्तर लेख्नुहोस् ... (stop to cancel)"

prompt = st.chat_input(prompt_placeholder, key="main_chat_input")

if not st.session_state.access_token:
    if prompt:
        st.warning("पहिले Login गर्नुहोस्.")
elif not st.session_state.room_id:
    if prompt:
        st.warning("Sidebar बाट नयाँ room बनाएर वा चयन गरेर सुरु गर्नुहोस्.")
else:
    if prompt:
        current_room_id = st.session_state.room_id

        st.session_state.last_tts_audio_bytes = None
        st.session_state.last_tts_audio_mime = None
        st.session_state.last_tts_error = None

        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            ph = st.empty()
            ph.markdown("**सोच्दै छु...** 🌱")

            used_local_kyc = False
            try:
                answer = handle_local_kyc_turn(current_room_id, prompt)
                used_local_kyc = answer is not None
            except Exception as e:
                answer = f"❌ KYC frontend error: {e}"
                used_local_kyc = True

            if used_local_kyc:
                answer = kyc_markdown(answer)

            if answer is None:
                payload = {"room_id": current_room_id, "message": prompt}
                try:
                    resp = requests.post(
                        CHAT_ENDPOINT,
                        json=payload,
                        headers=auth_headers(),
                        timeout=60,
                    )

                    if resp.status_code == 200:
                        data = resp.json() or {}
                        answer = data.get("answer", "No answer received")
                        sources = data.get("sources", [])
                        ph.markdown(answer)

                        if sources:
                            with st.expander("स्रोतहरू (Sources)"):
                                for s in sources:
                                    source_name = s.get("source") if isinstance(s, dict) else str(s)
                                    page = s.get("page") if isinstance(s, dict) else None
                                    st.write(f"- {source_name}" + (f" (page {page})" if page else ""))

                    elif resp.status_code == 401:
                        answer = "Unauthorized: कृपया Login फेरि गर्नुहोस्।"
                        st.session_state.access_token = None
                        st.session_state.refresh_token = None
                        reset_local_kyc_state()

                    elif resp.status_code == 404:
                        answer = "Room not found. कृपया नयाँ room छान्नुहोस्।"
                        reset_local_kyc_state()
                        st.session_state.room_id = None
                        st.session_state.rooms = []
                        st.session_state.last_loaded_room_id = None

                    else:
                        answer = f"Error {resp.status_code}: {api_error_message(resp, 'Chat request failed')}"

                except requests.exceptions.RequestException as e:
                    answer = f"Connection error: {str(e)}"

            ph.markdown(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        if used_local_kyc:
            # Redraw so the KYC Documents section sits below the newest messages.
            st.rerun()
        try_generate_title_after_chat(current_room_id)
