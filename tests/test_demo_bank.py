from fastapi.testclient import TestClient

from app.kyc import api, demo_bank
from app.kyc.schema import ALL_TYPES

AUTH = {"Authorization": f"Bearer {demo_bank.DEMO_TOKEN}"}
client = TestClient(demo_bank.app)


def test_requests_without_token_are_rejected() -> None:
    assert client.get("/banks").status_code == 401
    assert client.get("/health").status_code == 200


def test_every_demo_form_uses_known_field_types() -> None:
    def walk(fields):
        for field in fields:
            yield field
            for nested in (field.get("follow_ups") or {}).values():
                yield from walk(nested)

    for bank in client.get("/banks", headers=AUTH).json():
        form = client.get(f"/forms/{bank['id']}", headers=AUTH).json()
        assert form["fields"], bank
        assert {f["type"] for f in walk(form["fields"])} <= ALL_TYPES


def test_submit_reports_missing_required_follow_ups() -> None:
    resp = client.post("/submissions/1", headers=AUTH, data={
        "full_name": "Sita Rai", "date_of_birth": "1990-04-12", "gender": "female",
        "mobile_number": "9800000000", "occupation": "farmer",
        "permanent_province": "3", "permanent_district": "27", "permanent_municipality": "301",
        "existing_loan": "yes",
    })

    body = resp.json()
    assert body["success"] is False
    assert body["missing_required"] == ["loan_provider", "loan_amount"]


def test_api_client_round_trip_against_demo_bank(monkeypatch, tmp_path) -> None:
    """list banks -> fetch form -> submit with a file -> view, through app.kyc.api.

    httpx.Client is swapped for a TestClient, so the real client code runs
    against the demo bank app in-process instead of over the network.
    """
    monkeypatch.setattr(api.httpx, "Client", lambda *args, **kwargs: TestClient(demo_bank.app))
    monkeypatch.setattr(api, "USE_MCP", False)
    monkeypatch.setattr(api.settings, "KYC_API_BASE", "http://testserver")
    monkeypatch.setattr(api.settings, "KYC_API_TOKEN", demo_bank.DEMO_TOKEN)

    banks = api.list_banks()
    assert {"id": "2", "name": "Demo Farmers Co-op"} in banks

    schema = api.fetch_kyc_schema("2")
    assert schema["fields"]["id_photo"]["type"] == "image"

    photo = tmp_path / "id.jpg"
    photo.write_bytes(b"fake-image")
    result = api.submit_kyc_form(
        data={
            "full_name": "Hari Thapa", "mobile_number": "9811111111",
            "permanent_province": "3", "permanent_district": "27", "permanent_municipality": "301",
            "farm_land": {"landtype": "R", "area": "2.4.0"},
            "id_photo": str(photo),
        },
        bank_id="2",
        schema=schema,
    )
    assert result["success"] is True, result

    details = api.get_kyc_details()
    assert "Demo Farmers Co-op" in details
    assert "Hari Thapa" in details
    assert "id.jpg (10 bytes)" in details
