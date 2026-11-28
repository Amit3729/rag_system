"""
app/kyc/schema.py

Field types and the field format shared by the KYC agent, the API client,
the demo bank API and the Streamlit frontend. No app imports here, so the
frontend can import it without loading settings.

A form field, as the bank API sends it:
    {
        "key": "full_name",
        "label": "Full name / पूरा नाम",
        "type": "text",
        "required": true,
        "hint": "Ram Bahadur Thapa",                 # optional
        "options": [{"name": "Yes", "value": "yes"}],  # choice types only
        "follow_ups": {"yes": [<field>, ...]}          # conditional type only
    }
"""

TYPE_TEXT         = "text"
TYPE_RADIO        = "radio"
TYPE_DROPDOWN     = "dropdown"
TYPE_DATE         = "date"
TYPE_ADDRESS      = "address"       # province → district → municipality
TYPE_MULTI_SELECT = "multi_select"
TYPE_IMAGE        = "image"
TYPE_CONDITIONAL  = "conditional"   # a choice that can reveal follow-up fields
TYPE_FILE         = "file"
TYPE_LAND_AREA    = "land_area"     # Ropani-Aana-Paisa or Bigha-Kattha-Dhur
TYPE_LOCATION_GPS = "gps"

ALL_TYPES = {
    TYPE_TEXT, TYPE_RADIO, TYPE_DROPDOWN, TYPE_DATE, TYPE_ADDRESS,
    TYPE_MULTI_SELECT, TYPE_IMAGE, TYPE_CONDITIONAL, TYPE_FILE,
    TYPE_LAND_AREA, TYPE_LOCATION_GPS,
}

# Uploads are collected by the frontend's upload section, not asked in chat.
UPLOAD_TYPES = (TYPE_IMAGE, TYPE_FILE)


def field_meta(field: dict) -> dict:
    """Turn one API field into the metadata dict the agent keeps per key."""
    field_type = field.get("type") or TYPE_TEXT
    if field_type not in ALL_TYPES:
        raise ValueError(f"Unknown field type {field_type!r} for field {field.get('key')!r}")
    key = field.get("key")
    return {
        "type":       field_type,
        "required":   bool(field.get("required")),
        "label":      field.get("label") or key,
        "hint":       field.get("hint") or "",
        "options":    field.get("options") or [],
        "follow_ups": field.get("follow_ups"),
    }
