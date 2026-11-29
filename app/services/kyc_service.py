"""
app/services/kyc_service.py
"""
from typing import Optional

from app.core.config import settings
from app.kyc.agent import KYCAgent
from app.kyc.api import fetch_kyc_schema, get_kyc_details, list_banks, submit_kyc_form

CANCEL_WORDS = {"cancel", "exit", "quit", "stop"}

# Per-room KYC state
_sessions: dict[str, KYCAgent] = {}
_bank_selection_rooms: set[str] = set()


def _clear_session(room_id: str):
    _sessions.pop(room_id, None)
    _bank_selection_rooms.discard(room_id)


def get_banks() -> dict[str, str]:
    """{bank_id: bank_name} from the bank API. Raises if the API is unreachable."""
    return {str(bank["id"]): bank["name"] for bank in list_banks()}


def bank_api_unreachable_message(error: Exception) -> str:
    return (
        f"❌ Could not reach the KYC bank API at {settings.KYC_API_BASE}: {error}\n"
        "For the demo bank, run: uvicorn app.kyc.demo_bank:app --port 8001"
    )


def format_bank_menu(banks: dict[str, str]) -> str:
    lines = ["Select your bank to start KYC:"]
    for bank_id, bank_name in banks.items():
        lines.append(f"{bank_id}. {bank_name}")
    example = next(iter(banks.values()), "the bank name")
    lines.append("")
    lines.append(f"Reply with the bank number or name, such as {example}.")
    lines.append("Type stop to cancel.")
    return "\n".join(lines)


def resolve_bank_id(text: str | None, banks: dict[str, str]) -> str | None:
    """Match a reply like "1", "savings" or "Demo Savings Bank" to one bank id."""
    normalized = " ".join((text or "").strip().lower().split())
    if not normalized:
        return None
    if normalized in banks:
        return normalized

    matches = [
        bank_id for bank_id, name in banks.items()
        if name.lower() in normalized or (len(normalized) >= 3 and normalized in name.lower())
    ]
    return matches[0] if len(matches) == 1 else None


def _start_kyc_for_bank(room_id: str, bank_id: str, banks: dict[str, str]) -> str:
    bank_name = banks.get(bank_id, f"Bank {bank_id}")

    try:
        schema = fetch_kyc_schema(bank_id=bank_id)
    except Exception as e:
        return f"❌ Could not fetch KYC form for {bank_name}: {e}"

    try:
        agent = KYCAgent(schema, bank_id=bank_id)
    except Exception as e:
        return f"❌ Could not start KYC for {bank_name}: {e}"

    _bank_selection_rooms.discard(room_id)
    _sessions[room_id] = agent

    if not agent.get_missing_fields():
        _clear_session(room_id)
        return f"✅ Your KYC is already complete for {bank_name}."

    first_q = agent.next_step()
    if not first_q:
        _clear_session(room_id)
        return f"✅ KYC already complete for {bank_name}."
    return f"Starting KYC for {bank_name}.\n{first_q}"


def start_kyc(room_id: str, bank_choice: str | None = None) -> str:
    _clear_session(room_id)
    try:
        banks = get_banks()
    except Exception as e:
        return bank_api_unreachable_message(e)

    bank_id = resolve_bank_id(bank_choice, banks)
    if not bank_id:
        _bank_selection_rooms.add(room_id)
        return format_bank_menu(banks)
    return _start_kyc_for_bank(room_id, bank_id, banks)


def process_kyc_message(room_id: str, user_message: str) -> tuple[str, bool]:
    """
    Returns (response, is_complete).
    Call this for every message when is_kyc_active() is True.
    """
    if user_message.strip().lower() in CANCEL_WORDS:
        _clear_session(room_id)
        return "KYC session cancelled.", True

    if room_id in _bank_selection_rooms:
        try:
            banks = get_banks()
        except Exception as e:
            return bank_api_unreachable_message(e), False
        bank_id = resolve_bank_id(user_message, banks)
        if not bank_id:
            return f"I didn't recognize that bank.\n{format_bank_menu(banks)}", False
        return _start_kyc_for_bank(room_id, bank_id, banks), False

    agent = _sessions.get(room_id)
    if not agent:
        return "No active KYC session. Say 'kyc' to start.", False

    reply = agent.process_user_input(user_message)

    if reply is None:
        schema = {"fields": agent.schema}
        completion_ack = agent.pop_completion_ack()
        try:
            result = submit_kyc_form(
                data=agent.collected_data,
                bank_id=agent.bank_id,
                schema=schema,
            )
            _clear_session(room_id)
            if result.get("success"):
                missing = result.get("missing_required", [])
                msg = "✅ KYC submitted successfully!"
                if missing:
                    msg += f"\n⚠️ Still missing: {', '.join(missing)}"
                if completion_ack:
                    msg = f"{completion_ack}\n{msg}"
                return msg, True
            if completion_ack:
                return f"{completion_ack}\n⚠️ Submission response: {result}", True
            return f"⚠️ Submission response: {result}", True
        except Exception as e:
            _clear_session(room_id)
            if completion_ack:
                return f"{completion_ack}\n❌ Submission failed: {e}", True
            return f"❌ Submission failed: {e}", True

    return reply, False


def is_kyc_active(room_id: str) -> bool:
    return room_id in _sessions or room_id in _bank_selection_rooms


def view_kyc() -> str:
    try:
        return get_kyc_details()
    except Exception as e:
        return f"Could not fetch KYC details: {e}"


def get_kyc_session(room_id: str) -> Optional[KYCAgent]:
    return _sessions.get(room_id)
