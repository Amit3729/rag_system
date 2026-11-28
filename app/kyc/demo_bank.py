"""
app/kyc/demo_bank.py

A fake bank KYC API, so the KYC chat flow runs end to end without a real bank.
The banks, forms and submissions are all made up. Submissions are kept in
memory and are lost when the service stops.

Run it:
    uvicorn app.kyc.demo_bank:app --port 8001

Endpoints (all need `Authorization: Bearer <KYC_API_TOKEN>`, default "demo-token"):
    GET  /banks                      list of demo banks
    GET  /forms/{bank_id}            that bank's KYC form (fields in app/kyc/schema.py format)
    POST /submissions/{bank_id}      submit a filled form (multipart form-data)
    GET  /submissions/latest         the latest submission per bank
    GET  /health                     no token needed
"""
import os
import uuid
from datetime import datetime, timezone

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from starlette.datastructures import UploadFile

from app.kyc.schema import (
    TYPE_ADDRESS, TYPE_CONDITIONAL, TYPE_DATE, TYPE_DROPDOWN, TYPE_FILE,
    TYPE_IMAGE, TYPE_LAND_AREA, TYPE_LOCATION_GPS, TYPE_MULTI_SELECT,
    TYPE_RADIO, TYPE_TEXT,
)

ADDRESS_PARTS = ("province", "district", "municipality")

DEMO_TOKEN = os.getenv("KYC_API_TOKEN", "demo-token")

YES_NO = [{"name": "Yes / हो", "value": "yes"}, {"name": "No / होइन", "value": "no"}]

_FULL_NAME = {"key": "full_name", "label": "Full name / पूरा नाम", "type": TYPE_TEXT,
              "required": True, "hint": "Ram Bahadur Thapa"}
_MOBILE = {"key": "mobile_number", "label": "Mobile number / मोबाइल नम्बर", "type": TYPE_TEXT,
           "required": True, "hint": "98XXXXXXXX"}
_ADDRESS = {"key": "permanent", "label": "Permanent address / स्थायी ठेगाना", "type": TYPE_ADDRESS,
            "required": True}
_LAND = {"key": "farm_land", "label": "Farm land area / खेत जग्गाको क्षेत्रफल", "type": TYPE_LAND_AREA,
         "required": False}

BANKS: dict[str, dict] = {
    "1": {
        "name": "Demo Savings Bank",
        "fields": [
            _FULL_NAME,
            {"key": "date_of_birth", "label": "Date of birth / जन्म मिति", "type": TYPE_DATE,
             "required": True},
            {"key": "gender", "label": "Gender / लिङ्ग", "type": TYPE_RADIO, "required": True,
             "options": [{"name": "Male / पुरुष", "value": "male"},
                         {"name": "Female / महिला", "value": "female"},
                         {"name": "Other / अन्य", "value": "other"}]},
            _MOBILE,
            {"key": "occupation", "label": "Occupation / पेशा", "type": TYPE_DROPDOWN, "required": True,
             "options": [{"name": "Farmer / किसान", "value": "farmer"},
                         {"name": "Business / व्यापार", "value": "business"},
                         {"name": "Salaried job / जागिर", "value": "salaried"},
                         {"name": "Student / विद्यार्थी", "value": "student"},
                         {"name": "Other / अन्य", "value": "other"}]},
            _ADDRESS,
            {"key": "crops_grown", "label": "Crops you grow / लगाउने बाली", "type": TYPE_MULTI_SELECT,
             "required": False,
             "options": [{"name": "Rice / धान", "value": "rice"},
                         {"name": "Maize / मकै", "value": "maize"},
                         {"name": "Wheat / गहुँ", "value": "wheat"},
                         {"name": "Vegetables / तरकारी", "value": "vegetables"},
                         {"name": "Fruits / फलफूल", "value": "fruits"},
                         {"name": "Livestock / पशुपालन", "value": "livestock"}]},
            _LAND,
            {"key": "existing_loan", "label": "Do you have an existing loan? / अहिले ऋण छ?",
             "type": TYPE_CONDITIONAL, "required": True, "options": YES_NO,
             "follow_ups": {"yes": [
                 {"key": "loan_provider", "label": "Loan from which bank or co-op? / कुन संस्थाबाट ऋण?",
                  "type": TYPE_TEXT, "required": True},
                 {"key": "loan_amount", "label": "Loan amount in NPR / ऋण रकम (रु.)",
                  "type": TYPE_TEXT, "required": True, "hint": "50000"},
             ]}},
            {"key": "farm_location", "label": "Farm GPS location / खेतको स्थान", "type": TYPE_LOCATION_GPS,
             "required": False},
        ],
    },
    "2": {
        "name": "Demo Farmers Co-op",
        "fields": [
            _FULL_NAME,
            _MOBILE,
            _ADDRESS,
            {**_LAND, "required": True},
            {"key": "id_photo", "label": "ID card photo / परिचयपत्रको फोटो", "type": TYPE_IMAGE,
             "required": True},
            {"key": "land_certificate", "label": "Land ownership certificate / लालपुर्जा",
             "type": TYPE_FILE, "required": False},
        ],
    },
}

app = FastAPI(title="Demo Bank KYC API", description="Fake bank API for the KYC chat demo.")

# submission_id -> submission, newest last
_submissions: dict[str, dict] = {}


def _require_token(authorization: str | None = Header(default=None)) -> None:
    if authorization != f"Bearer {DEMO_TOKEN}":
        raise HTTPException(status_code=401, detail="Invalid or missing demo token")


def _get_bank(bank_id: str) -> dict:
    bank = BANKS.get(bank_id)
    if not bank:
        raise HTTPException(status_code=404, detail=f"Unknown demo bank {bank_id!r}")
    return bank


def _missing_required(fields: list[dict], values: dict) -> list[str]:
    """Required keys not in `values`, including follow-ups the answers unlocked."""
    missing = []
    for field in fields:
        key = field["key"]
        if field.get("type") == TYPE_ADDRESS:
            if field.get("required"):
                missing += [f"{key}_{part}" for part in ADDRESS_PARTS
                            if not values.get(f"{key}_{part}")]
            continue
        if field.get("required") and not values.get(key):
            missing.append(key)
        follow_ups = (field.get("follow_ups") or {}).get(str(values.get(key, "")))
        if follow_ups:
            missing += _missing_required(follow_ups, values)
    return missing


def _label_map(fields: list[dict]) -> dict[str, str]:
    labels = {}
    for field in fields:
        label = field.get("label") or field["key"]
        labels[field["key"]] = label
        if field.get("type") == TYPE_ADDRESS:
            for part in ADDRESS_PARTS:
                labels[f"{field['key']}_{part}"] = f"{label} ({part} id)"
        for nested in (field.get("follow_ups") or {}).values():
            labels.update(_label_map(nested))
    return labels


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "banks": len(BANKS)}


@app.get("/banks", dependencies=[Depends(_require_token)])
def list_banks() -> list[dict]:
    return [{"id": bank_id, "name": bank["name"]} for bank_id, bank in BANKS.items()]


@app.get("/forms/{bank_id}", dependencies=[Depends(_require_token)])
def get_form(bank_id: str) -> dict:
    bank = _get_bank(bank_id)
    return {"bank_id": bank_id, "bank_name": bank["name"], "fields": bank["fields"]}


@app.post("/submissions/{bank_id}", dependencies=[Depends(_require_token)])
async def submit(bank_id: str, request: Request) -> dict:
    bank = _get_bank(bank_id)
    form = await request.form()

    values: dict = {}
    for key, value in form.multi_items():
        if isinstance(value, UploadFile):
            content = await value.read()
            values[key] = f"{value.filename} ({len(content)} bytes)"
        else:
            values[key] = value

    missing = _missing_required(bank["fields"], values)
    if missing:
        return {"success": False, "message": "Required fields are missing.", "missing_required": missing}

    submission_id = uuid.uuid4().hex[:8]
    _submissions[submission_id] = {
        "submission_id": submission_id,
        "bank_id":       bank_id,
        "bank_name":     bank["name"],
        "submitted_at":  datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "values":        values,
    }
    return {"success": True, "submission_id": submission_id, "missing_required": []}


@app.get("/submissions/latest", dependencies=[Depends(_require_token)])
def latest_submissions() -> dict:
    latest_per_bank: dict[str, dict] = {}
    for submission in _submissions.values():
        latest_per_bank[submission["bank_id"]] = submission

    result = []
    for submission in latest_per_bank.values():
        labels = _label_map(BANKS[submission["bank_id"]]["fields"])
        result.append({
            **submission,
            "values": {labels.get(k, k): v for k, v in submission["values"].items()},
        })
    return {"submissions": result}
