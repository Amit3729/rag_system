"""
app/kyc/agent.py

Conversational form filler: asks one field at a time, parses each reply with
an LLM into a validated value, and resolves addresses by fuzzy matching.
"""
import json
import re
import difflib
from pathlib import Path
from app.core.config import settings
from app.llms.groq_llm import get_fast_llm
from app.kyc.schema import (
    TYPE_TEXT, TYPE_RADIO, TYPE_DROPDOWN, TYPE_DATE, TYPE_ADDRESS,
    TYPE_MULTI_SELECT, TYPE_IMAGE, TYPE_CONDITIONAL, TYPE_FILE,
    TYPE_LAND_AREA, TYPE_LOCATION_GPS, UPLOAD_TYPES, field_meta,
)

ADDRESS_STEPS = [
    ("province",     "Province name (e.g. Bagmati / बागमती प्रदेश)"),
    ("district",     "District name (e.g. Kathmandu / काठमाडौँ)"),
    ("municipality", "Municipality name (e.g. Kathmandu / काठमाण्डौ महानगरपालिका)"),
]

PARSE_SYSTEM_PROMPT = """You are a KYC data parser. Parse the user answer and return ONLY JSON.

If valid:   {"status": "ok", "value": <parsed_value>}
If invalid: {"status": "error", "message": "<short friendly correction>"}

Rules by type:
  radio / dropdown -> match answer to option by name or number; return that option "value" field exactly
  multi_select     -> return JSON list of matched "value" strings; user may use numbers or names
  conditional      -> match to option "value"; accept yes/no, हो/होइन, ho/hoina as aliases
  gps              -> return {"lat": float, "lng": float}
  others           -> return string as-is"""

ADDRESS_PARSE_SYSTEM_PROMPT = """You match a user-typed place name to ONE candidate from a restricted list.
Return ONLY JSON.

If matched:       {"status":"ok","id":"<candidate_id>"}
If multiple good: {"status":"ambiguous","ids":["<id1>","<id2>"],"message":"<short message>"}
If no safe match: {"status":"error","message":"<short message>"}

Rules:
- Use ONLY ids from the provided candidates.
- Accept Nepali, English, transliterated Nepali, and small typos.
- Never invent a place."""

AWARE_SYSTEM_PROMPT = """You are a friendly KYC assistant. Give a very short (1 sentence max),
natural acknowledgment of what was just entered. Keep it warm and brief. No questions.
Examples: "Got it!", "Perfect, noted.", "Great crop selection!", "Address saved."
Never more than one short sentence."""


def _strip_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def _normalize_place_name(text: str) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"[^\w\s\u0900-\u097F]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    removable = [
        "province", "district", "municipality", "metropolitan",
        "sub metropolitan", "sub-metropolitan", "rural municipality",
        "vdc", "ward", "pradesh", "प्रदेश", "जिल्ला",
        "महानगरपालिका", "उपमहानगरपालिका", "नगरपालिका",
        "गाउँपालिका", "गा पा", "न पा",
    ]
    for token in removable:
        text = text.replace(token, " ")
    return re.sub(r"\s+", " ", text).strip()


class KYCAgent:
    def __init__(self, schema: dict, bank_id: str = "1"):
        self.schema: dict = schema.get("fields", {})
        self.bank_id: str = bank_id
        self.collected_data: dict = {}
        self._field_queue: list = list(self.schema.keys())
        self._pending_follow_ups: list = []

        self._current_field: str | None = None
        self._current_type: str = TYPE_TEXT
        self._completion_ack: str | None = None

        self._addr_step: int = 0
        self._addr_buf: dict = {}

        self._land_step: int = 0
        self._land_unit: str = ""
        self._land_buf: list = []

        self._llm = get_fast_llm()
        self._address_by_parent: dict[str, list[dict]] = {}

        if any(field.get("type") == TYPE_ADDRESS for field in self.schema.values()):
            self._load_address_data()

    def _load_address_data(self) -> None:
        address_path = Path(settings.KYC_ADDRESS_DATA_PATH)
        if not address_path.is_absolute() and not address_path.is_file():
            module_relative_path = Path(__file__).resolve().parent / address_path
            if module_relative_path.is_file():
                address_path = module_relative_path

        if not address_path.is_file():
            raise FileNotFoundError(
                f"Address file not found: {address_path}. "
                "Set KYC_ADDRESS_DATA_PATH or place address_data.json beside agent.py"
            )

        with address_path.open("r", encoding="utf-8") as f:
            address_items = json.load(f)

        for item in address_items:
            parent_id = str(item.get("parent_id", "")).strip()
            name      = str(item.get("name", "")).strip()
            # Every name the user may type: Nepali, English, older official names.
            names = [name, item.get("name_en"), *(item.get("aliases") or [])]
            row = {
                "id":    str(item.get("id", "")).strip(),
                "name":  name,
                "names": [str(n).strip() for n in names if n],
            }
            self._address_by_parent.setdefault(parent_id, []).append(row)

    # ── Public interface ───────────────────────────────────────────────

    def get_missing_fields(self) -> list:
        missing = []
        for k, m in self.schema.items():
            if not m.get("required"):
                continue
            if m.get("type") == TYPE_ADDRESS:
                for suffix, _ in ADDRESS_STEPS:
                    sub = f"{k}_{suffix}"
                    if sub not in self.collected_data:
                        missing.append(sub)
            elif m.get("type") in UPLOAD_TYPES:
                continue
            elif k not in self.collected_data:
                missing.append(k)
        for field in self._pending_follow_ups:
            if field.get("required") and field["key"] not in self.collected_data:
                missing.append(field["key"])
        return missing

    def next_step(self) -> str | None:
        key = self._pick_next_field()
        if key is None:
            self._current_field = None
            self._current_type = TYPE_TEXT
            return None
        self._completion_ack = None
        self._current_field = key
        self._current_type  = self.schema[key].get("type", TYPE_TEXT)
        self._addr_step = 0
        self._addr_buf  = {}
        self._land_step = 0
        self._land_unit = ""
        self._land_buf  = []
        return self._ask(key, self.schema[key])

    def process_user_input(self, user_input: str) -> str | None:
        if self._current_field is None:
            return self.next_step()

        key  = self._current_field
        meta = self.schema[key]
        t    = self._current_type

        # ── Address ────────────────────────────────────────────────────
        if t == TYPE_ADDRESS:
            suffix, _ = ADDRESS_STEPS[self._addr_step]
            sub_key   = f"{key}_{suffix}"

            parent_id = (
                "0" if suffix == "province"
                else str(self._addr_buf.get(f"{key}_province", "")) if suffix == "district"
                else str(self._addr_buf.get(f"{key}_district", ""))
            )
            candidates = self._address_by_parent.get(parent_id, [])
            resolved   = self._resolve_address_candidate(
                user_input=user_input,
                candidates=candidates,
                label=suffix,
                required=meta.get("required", False),
            )

            if resolved.get("status") in ("error", "ambiguous"):
                return resolved["message"]

            self._addr_buf[sub_key] = resolved.get("id", "")
            self._addr_step += 1

            if self._addr_step < len(ADDRESS_STEPS):
                return self._ask(key, meta)

            for k2, v2 in self._addr_buf.items():
                self.collected_data[k2] = v2
            ack    = self._llm_acknowledge(key, meta, "address saved")
            self._addr_buf  = {}
            self._addr_step = 0
            return self._advance_after_answer(ack)

        # ── Land area ──────────────────────────────────────────────────
        if t == TYPE_LAND_AREA:
            return self._handle_land_input(key, meta, user_input)

        # ── All other types ────────────────────────────────────────────
        parsed = self._parse(user_input, key, meta)
        if parsed.get("status") == "error":
            return parsed.get("message", "Please try again.")

        value = parsed.get("value")
        self._store(key, value, meta)
        ack    = self._llm_acknowledge(key, meta, value)
        return self._advance_after_answer(ack)

    # ── Address resolution ─────────────────────────────────────────────

    def _format_candidate_names(self, candidates: list[dict], limit: int = 8) -> str:
        return ", ".join(c["name"] for c in candidates[:limit])

    def _resolve_address_with_llm(self, user_input: str, candidates: list[dict]) -> dict:
        resp = self._llm.invoke([
            {"role": "system", "content": ADDRESS_PARSE_SYSTEM_PROMPT},
            {"role": "user", "content": (
                f'User input: "{user_input}"\n'
                f"Candidates: {json.dumps(candidates, ensure_ascii=False)}\n"
                "Return JSON only."
            )},
        ])
        raw = resp.content.strip()
        try:
            data = _strip_json(raw)
        except Exception:
            return {"status": "error", "message": "Could not understand the place. Please try again."}

        valid_ids = {c["id"] for c in candidates}
        if data.get("status") == "ok":
            matched_id = str(data.get("id", "")).strip()
            if matched_id in valid_ids:
                return {"status": "ok", "id": matched_id}
            return {"status": "error", "message": "Could not safely match that place. Please try again."}

        if data.get("status") == "ambiguous":
            ids     = [str(x) for x in data.get("ids", []) if str(x) in valid_ids]
            matched = [c for c in candidates if c["id"] in ids]
            if not matched:
                return {"status": "error", "message": "Multiple possibilities found. Please be more specific."}
            return {
                "status": "ambiguous",
                "message": f"Multiple matches found. Please choose one: {self._format_candidate_names(matched)}",
            }

        return {"status": "error", "message": data.get("message") or "Could not match that place. Please try again."}

    def _resolve_address_candidate(self, user_input: str, candidates: list[dict],
                                   label: str, required: bool) -> dict:
        raw = user_input.strip()
        if not raw:
            if required:
                return {"status": "error", "message": f"{label.capitalize()} is required."}
            return {"status": "ok", "id": ""}

        if not candidates:
            return {"status": "error", "message": f"No valid {label} options available."}

        norm = _normalize_place_name(raw)
        raw_lower = raw.lower()

        def names(c: dict) -> list[str]:
            return c.get("names") or [c["name"]]

        def norm_names(c: dict) -> list[str]:
            return [n for n in (_normalize_place_name(x) for x in names(c)) if n]

        # 1) exact match
        exact = [c for c in candidates if any(n.lower() == raw_lower for n in names(c))]
        if len(exact) == 1:
            return {"status": "ok", "id": exact[0]["id"]}

        # 2) normalized exact match
        norm_exact = [c for c in candidates if norm in norm_names(c)]
        if len(norm_exact) == 1:
            return {"status": "ok", "id": norm_exact[0]["id"]}

        # 3) contains / partial match
        contains = [
            c for c in candidates
            if norm and any(norm in n or n in norm for n in norm_names(c))
        ]
        if len(contains) == 1:
            return {"status": "ok", "id": contains[0]["id"]}
        if len(contains) > 1:
            return {"status": "ambiguous",
                    "message": f"Multiple matches. Please choose: {self._format_candidate_names(contains)}"}

        # 4) fuzzy match
        normalized_map = {n: c for c in candidates for n in norm_names(c)}
        close = difflib.get_close_matches(norm, list(normalized_map.keys()), n=3, cutoff=0.75)
        close_ids = {normalized_map[n]["id"] for n in close}
        if len(close_ids) == 1:
            return {"status": "ok", "id": close_ids.pop()}

        # 5) LLM fallback
        llm_result = self._resolve_address_with_llm(raw, candidates)
        if llm_result.get("status") in ("ok", "ambiguous"):
            return llm_result

        return {
            "status": "error",
            "message": (
                f"Could not match '{raw}' to a valid {label}. "
                f"Try one of: {self._format_candidate_names(candidates)}"
            ),
        }

    # ── Land area handler ──────────────────────────────────────────────

    def _handle_land_input(self, key: str, meta: dict, user_input: str) -> str | None:
        text  = user_input.strip()
        label = meta.get("label") or key

        if self._land_step == 0:
            unit_raw = text.upper()
            if unit_raw in ("R", "ROPANI"):
                self._land_unit = "R"
                self._land_step = 1
                return f"{label} — Enter Ropani:"
            elif unit_raw in ("B", "BIGHA", "BIGAA"):
                self._land_unit = "B"
                self._land_step = 1
                return f"{label} — Enter Bigha:"
            else:
                return f"Please enter R (Ropani) or B (Bigha) for {label}:"

        elif self._land_step == 1:
            if not text.isdigit():
                return f"Please enter a valid number for {'Ropani' if self._land_unit == 'R' else 'Bigha'}:"
            self._land_buf  = [text]
            self._land_step = 2
            return f"{label} — Enter {'Aana' if self._land_unit == 'R' else 'Kattha'}:"

        elif self._land_step == 2:
            if not text.isdigit():
                return f"Please enter a valid number for {'Aana' if self._land_unit == 'R' else 'Kattha'}:"
            self._land_buf.append(text)
            self._land_step = 3
            return f"{label} — Enter {'Paisa' if self._land_unit == 'R' else 'Dhur'}:"

        elif self._land_step == 3:
            if not text.isdigit():
                return f"Please enter a valid number for {'Paisa' if self._land_unit == 'R' else 'Dhur'}:"
            self._land_buf.append(text)
            area  = ".".join(self._land_buf)
            value = {"landtype": self._land_unit, "area": area}
            self._store(key, value, meta)
            ack    = self._llm_acknowledge(key, meta, value)
            self._land_step = 0
            self._land_unit = ""
            self._land_buf  = []
            return self._advance_after_answer(ack)

    # ── Question builder ───────────────────────────────────────────────

    def _ask(self, key: str, meta: dict) -> str:
        t     = meta.get("type", TYPE_TEXT)
        label = meta.get("label") or key
        opt_s = "" if meta.get("required") else " (optional — press Enter to skip)"

        if t == TYPE_ADDRESS:
            _, sub_label = ADDRESS_STEPS[self._addr_step]
            return f"{label} — {sub_label}{opt_s}:"

        if t in (TYPE_RADIO, TYPE_DROPDOWN):
            opts  = meta.get("options", [])
            lines = "\n".join(
                f"  {i+1}. {o['name']}" if isinstance(o, dict) else f"  {i+1}. {o}"
                for i, o in enumerate(opts)
            )
            return f"{label}{opt_s}:\n{lines}"

        if t == TYPE_MULTI_SELECT:
            opts  = meta.get("options", [])
            items = ",  ".join(
                f"{i+1}. {o['name']}" if isinstance(o, dict) else f"{i+1}. {o}"
                for i, o in enumerate(opts)
            )
            return f"{label}{opt_s} (select multiple, comma-separated):\n{items}"

        if t == TYPE_CONDITIONAL:
            opts    = meta.get("options", [])
            choices = " / ".join(
                o["name"] if isinstance(o, dict) else str(o) for o in opts
            )
            return f"{label}{opt_s}: {choices}"

        if t == TYPE_LAND_AREA:
            return f"{label}{opt_s}:\n  Enter R (Ropani) or B (Bigha):"

        if t == TYPE_LOCATION_GPS:
            return f"{label}{opt_s} (e.g. 27.7172, 85.3240):"

        if t in UPLOAD_TYPES:
            return f"{label}{opt_s} — enter file path:"

        if t == TYPE_DATE:
            return f"{label}{opt_s} (YYYY-MM-DD):"

        hint = meta.get("hint", "")
        hint_str = f" (e.g. {hint})" if hint not in ("+977-", "", None) else ""
        return f"{label}{opt_s}:{hint_str}"

    # ── LLM acknowledgment ─────────────────────────────────────────────

    def _llm_acknowledge(self, key: str, meta: dict, value) -> str:
        label = meta.get("label") or key
        try:
            value_str = (
                ", ".join(str(v) for v in value) if isinstance(value, list)
                else json.dumps(value, ensure_ascii=False) if isinstance(value, dict)
                else str(value)
            )
            resp = self._llm.invoke([
                {"role": "system", "content": AWARE_SYSTEM_PROMPT},
                {"role": "user",   "content": f"Field: {label}\nValue: {value_str}"},
            ])
            return resp.content.strip()

        except Exception:
            return "Got it!"

    def _advance_after_answer(self, ack: str) -> str | None:
        next_q = self.next_step()
        if next_q:
            return f"{ack}\n{next_q}" if ack else next_q
        self._completion_ack = ack
        return None

    def pop_completion_ack(self) -> str | None:
        ack = self._completion_ack
        self._completion_ack = None
        return ack

    # ── LLM parser ────────────────────────────────────────────────────

    def _parse(self, user_input: str, key: str, meta: dict) -> dict:
        t = meta.get("type", TYPE_TEXT)
        if t in (TYPE_TEXT, TYPE_DATE, TYPE_IMAGE, TYPE_FILE):
            val = user_input.strip()
            if not val and meta.get("required"):
                return {"status": "error",
                        "message": f"{meta.get('label') or key} is required."}
            return {"status": "ok", "value": val}

        opts = meta.get("options", [])
        ctx  = {
            "key":     key,
            "label":   meta.get("label") or key,
            "type":    t,
            "options": (
                [{"name": o.get("name"), "value": o.get("value")} for o in opts]
                if opts and isinstance(opts[0], dict) else opts
            ),
        }
        resp = self._llm.invoke([
            {"role": "system", "content": PARSE_SYSTEM_PROMPT},
            {"role": "user",   "content":
                f"Field: {json.dumps(ctx, ensure_ascii=False)}\n"
                f"User answered: \"{user_input}\"\nReturn JSON only."},
        ])
        raw = resp.content.strip()
        try:
            return _strip_json(raw)
        except (json.JSONDecodeError, ValueError):
            return {"status": "ok", "value": user_input.strip()}

    # ── Storage ────────────────────────────────────────────────────────

    def _store(self, key: str, value, meta: dict):
        self.collected_data[key] = value
        if meta.get("type") == TYPE_CONDITIONAL:
            follow_ups = meta.get("follow_ups") or {}
            trigger    = str(value).lower() if isinstance(value, bool) else str(value)
            nested     = follow_ups.get(trigger) or follow_ups.get(str(value))
            if nested:
                self._pending_follow_ups = list(nested) + self._pending_follow_ups

    def _pick_next_field(self) -> str | None:
        while self._pending_follow_ups:
            field = self._pending_follow_ups.pop(0)
            key   = field["key"]
            if key in self.collected_data:
                continue
            self.schema[key] = field_meta(field)
            if self.schema[key]["type"] in UPLOAD_TYPES:
                continue  # shown in the frontend's upload section
            return key

        while self._field_queue:
            key = self._field_queue.pop(0)
            if self.schema[key].get("type") in UPLOAD_TYPES:
                continue
            if key not in self.collected_data:
                return key
        return None
