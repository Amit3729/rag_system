from app.services import kyc_service
from app.kyc import agent as kyc_agent_module


class NoopLLM:
    def invoke(self, messages):
        raise AssertionError("LLM should not be called in this test")


DEMO_BANKS = [
    {"id": "1", "name": "Demo Savings Bank"},
    {"id": "2", "name": "Demo Farmers Co-op"},
]


class DummyAgent:
    def __init__(self, schema: dict, bank_id: str = "1"):
        self.schema = schema.get("fields", {})
        self.bank_id = bank_id

    def get_missing_fields(self) -> list[str]:
        return ["full_name"]

    def next_step(self) -> str:
        return "What is your full name?"


def test_start_kyc_fetches_form_for_named_bank(monkeypatch) -> None:
    calls: list[str] = []

    def fake_fetch_kyc_schema(bank_id: str = "1") -> dict:
        calls.append(bank_id)
        return {"fields": {"full_name": {"type": "text", "required": True, "label": "Full Name"}}}

    room_id = "room-bank-start"
    kyc_service._clear_session(room_id)

    monkeypatch.setattr(kyc_service, "list_banks", lambda: DEMO_BANKS)
    monkeypatch.setattr(kyc_service, "fetch_kyc_schema", fake_fetch_kyc_schema)
    monkeypatch.setattr(kyc_service, "KYCAgent", DummyAgent)

    response = kyc_service.start_kyc(room_id, bank_choice="start kyc for demo farmers co-op")

    assert calls == ["2"]
    assert response == "Starting KYC for Demo Farmers Co-op.\nWhat is your full name?"
    assert room_id in kyc_service._sessions

    kyc_service._clear_session(room_id)


def test_start_kyc_shows_bank_menu_when_no_bank_named(monkeypatch) -> None:
    room_id = "room-bank-menu"
    kyc_service._clear_session(room_id)
    monkeypatch.setattr(kyc_service, "list_banks", lambda: DEMO_BANKS)

    response = kyc_service.start_kyc(room_id, bank_choice="kyc")

    assert "1. Demo Savings Bank" in response
    assert "2. Demo Farmers Co-op" in response
    assert kyc_service.is_kyc_active(room_id)

    kyc_service._clear_session(room_id)


def test_start_kyc_explains_when_bank_api_is_down(monkeypatch) -> None:
    def unreachable():
        raise ConnectionError("connection refused")

    monkeypatch.setattr(kyc_service, "list_banks", unreachable)

    response = kyc_service.start_kyc("room-bank-down", bank_choice="kyc")

    assert "Could not reach the KYC bank API" in response
    assert "uvicorn app.kyc.demo_bank:app --port 8001" in response
    assert not kyc_service.is_kyc_active("room-bank-down")


def test_resolve_bank_id() -> None:
    banks = {b["id"]: b["name"] for b in DEMO_BANKS}

    assert kyc_service.resolve_bank_id("2", banks) == "2"
    assert kyc_service.resolve_bank_id("savings", banks) == "1"
    assert kyc_service.resolve_bank_id("Demo Farmers Co-op", banks) == "2"
    assert kyc_service.resolve_bank_id("demo", banks) is None  # matches both
    assert kyc_service.resolve_bank_id("kyc", banks) is None


def _build_disability_schema() -> dict:
    return {
        "fields": {
            "disability": {
                "type": kyc_agent_module.TYPE_CONDITIONAL,
                "required": True,
                "label": "Disability",
                "options": [
                    {"name": "yes", "value": "yes"},
                    {"name": "no", "value": "no"},
                ],
                "follow_ups": {
                    "yes": [
                        {
                            "key": "disability_type",
                            "label": "Type of Disability",
                            "type": kyc_agent_module.TYPE_RADIO,
                            "required": True,
                            "options": [
                                {"name": "Physical", "value": "physical"},
                                {"name": "Behavioral", "value": "behavioral"},
                            ],
                        }
                    ]
                },
            }
        }
    }


def _fake_parse(self, user_input: str, key: str, meta: dict) -> dict:
    normalized = user_input.strip().lower()
    if key == "disability":
        if normalized in {"yes", "no"}:
            return {"status": "ok", "value": normalized}
        return {"status": "error", "message": "Please answer yes or no"}

    if key == "disability_type":
        if normalized in {"1", "physical"}:
            return {"status": "ok", "value": "physical"}
        if normalized in {"2", "behavioral"}:
            return {"status": "ok", "value": "behavioral"}
        return {"status": "error", "message": "Please choose a valid disability type"}

    raise AssertionError(f"Unexpected field {key}")


def _fake_ack(self, key: str, meta: dict, value) -> str:
    if key == "disability" and value == "no":
        return "Noted, no disability listed."
    if key == "disability_type" and value == "physical":
        return "Physical disability noted."
    return f"Saved {key}: {value}"


def test_process_kyc_message_submits_immediately_when_extra_field_is_no(monkeypatch) -> None:
    room_id = "room-disability-no"
    kyc_service._clear_session(room_id)

    monkeypatch.setattr(kyc_agent_module, "get_fast_llm", lambda: NoopLLM())
    monkeypatch.setattr(kyc_agent_module.KYCAgent, "_parse", _fake_parse)
    monkeypatch.setattr(kyc_agent_module.KYCAgent, "_llm_acknowledge", _fake_ack)
    monkeypatch.setattr(
        kyc_service,
        "submit_kyc_form",
        lambda data, bank_id, schema: {"success": True},
    )

    agent = kyc_agent_module.KYCAgent(_build_disability_schema(), bank_id="0")
    first_question = agent.next_step()
    kyc_service._sessions[room_id] = agent

    assert "Disability" in first_question

    response, is_done = kyc_service.process_kyc_message(room_id, "no")

    assert is_done is True
    assert response == "Noted, no disability listed.\n✅ KYC submitted successfully!"
    assert room_id not in kyc_service._sessions


def test_process_kyc_message_submits_after_last_nested_extra_field(monkeypatch) -> None:
    room_id = "room-disability-yes"
    kyc_service._clear_session(room_id)

    monkeypatch.setattr(kyc_agent_module, "get_fast_llm", lambda: NoopLLM())
    monkeypatch.setattr(kyc_agent_module.KYCAgent, "_parse", _fake_parse)
    monkeypatch.setattr(kyc_agent_module.KYCAgent, "_llm_acknowledge", _fake_ack)
    monkeypatch.setattr(
        kyc_service,
        "submit_kyc_form",
        lambda data, bank_id, schema: {"success": True},
    )

    agent = kyc_agent_module.KYCAgent(_build_disability_schema(), bank_id="0")
    agent.next_step()
    kyc_service._sessions[room_id] = agent

    response, is_done = kyc_service.process_kyc_message(room_id, "yes")

    assert is_done is False
    assert response == "Saved disability: yes\nType of Disability:\n  1. Physical\n  2. Behavioral"
    assert room_id in kyc_service._sessions

    response, is_done = kyc_service.process_kyc_message(room_id, "physical")

    assert is_done is True
    assert response == "Physical disability noted.\n✅ KYC submitted successfully!"
    assert room_id not in kyc_service._sessions
