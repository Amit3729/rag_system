import json
from pathlib import Path

import pytest

from app.kyc import agent as kyc_agent_module

ADDRESS_FILE = Path(__file__).resolve().parents[1] / "app" / "kyc" / "address_data.json"


class NoLLM:
    def invoke(self, messages):
        raise AssertionError("address matching should not need the LLM here")


@pytest.fixture
def agent(monkeypatch):
    monkeypatch.setattr(kyc_agent_module, "get_fast_llm", lambda: NoLLM())
    monkeypatch.setattr(kyc_agent_module.KYCAgent, "_llm_acknowledge", lambda *a: "Saved.")
    schema = {"fields": {"permanent": {"type": "address", "required": True, "label": "Address"}}}
    a = kyc_agent_module.KYCAgent(schema)
    a.next_step()
    return a


def test_address_data_is_a_consistent_tree() -> None:
    rows = json.loads(ADDRESS_FILE.read_text(encoding="utf-8"))
    ids = {r["id"] for r in rows}

    assert len(ids) == len(rows)
    assert all(isinstance(r["id"], str) and isinstance(r["parent_id"], str) for r in rows)
    assert all(r["parent_id"] == "0" or r["parent_id"] in ids for r in rows)
    assert len([r for r in rows if r["parent_id"] == "0"]) == 7
    assert len([r for r in rows if r["id"].count("-") == 1]) == 77


@pytest.mark.parametrize("typed", ["Bagmati", "bagmati province", "बागमती प्रदेश", "बागमती"])
def test_province_matches_english_and_nepali(agent, typed: str) -> None:
    reply = agent.process_user_input(typed)

    assert "District" in reply
    assert agent._addr_buf["permanent_province"] == "P3"


def test_old_province_name_still_matches(agent) -> None:
    agent.process_user_input("प्रदेश नं ५")

    assert agent._addr_buf["permanent_province"] == "P5"  # Lumbini


def test_full_address_is_stored_as_ids(agent) -> None:
    rows = json.loads(ADDRESS_FILE.read_text(encoding="utf-8"))
    district = next(r for r in rows if r["parent_id"] == "P3" and r["name"] == "भक्तपुर")
    municipality = next(r for r in rows if r["parent_id"] == district["id"])

    agent.process_user_input("Bagmati")
    agent.process_user_input(district["name"])
    agent.process_user_input(municipality["name"])

    assert agent.collected_data == {
        "permanent_province": "P3",
        "permanent_district": district["id"],
        "permanent_municipality": municipality["id"],
    }
