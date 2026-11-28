import json
import time
import re
from typing import Dict, Optional, Tuple

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Agriculture anchors (if none exist, do NOT try to extract crop)
AGRI_ANCHORS_EN = re.compile(
    r"\b(crop|plant|cultivation|farming|seed|sowing|nursery|fertilizer|manure|pest|disease|spray|irrigation|yield|harvest)\b",
    re.I,
)
AGRI_ANCHORS_NP = re.compile(
    r"(बाली|खेती|रोपाइँ|बिउ|नर्सरी|मल|खाद|किरा|रोग|औषधि|छर्क|सिँचाइ|उत्पादन|फल|फूल|कटानी)",
    re.I,
)

# Follow-up signals (so we only reuse old crop when it's truly a follow-up)
FOLLOWUP_EN = re.compile(r"\b(it|this|that|these|those|they|them|its)\b", re.I)
FOLLOWUP_NP = re.compile(r"(यो|त्यो|यसको|त्यसको|उही|यसमा|त्यसमा|अनि|त्यसपछि|फेरि|के गर्ने|कसरी)", re.I)

# Stopwords / non-crops that often get falsely captured
STOPWORDS_EN = {
    "soil","terai","tarai","madesh","nepal","kathmandu","pokhara","chitwan","rupandehi",
    "hilly","hill","mountain","inner",
    "disease","pest","insect","fungus","virus","bacteria",
    "fertilizer","manure","spray","medicine","control","management","dose","rate","spacing",
    "seed","seed rate","nursery","irrigation","water","yield","variety","weather","season",
}
STOPWORDS_NP = {
    "माटो","तराई","मधेश","नेपाल","काठमाडौँ","पोखरा","चितवन","रुपन्देही","नवलपरासी",
    "पहाड","हिमाल",
    "रोग","किरा","कीरा","फफूँद","ढुसी","भाइरस","ब्याक्टेरिया",
    "मल","खाद","औषधि","छर्क","नियन्त्रण","उपाय","मात्रा","डोज","दर","दुरी",
    "पानी","सिँचाइ","उत्पादन","बाली","खेती","मौसम","ऋतु",
}

# location hints (optional)
LOC_HINTS = [
    "terai", "madesh", "kathmandu", "pokhara", "chitwan", "rupandehi",
    "tarai", "hilly", "hill", "mountain", "inner terai"
]
LOC_HINTS_NP = ["तराई", "मधेश", "पहाड", "हिमाल", "काठमाडौँ", "चितवन", "रुपन्देही", "नवलपरासी"]

# stage hints
STAGE_EN = ["nursery", "seedling", "transplant", "vegetative", "flowering", "fruiting", "harvest"]
STAGE_NP = ["नर्सरी", "बेर्ना", "रोपाइँ", "फूल", "फल", "कटानी"]

ISSUE_HINTS_EN = [
    "disease","pest","insect","fungus","virus","bacteria",
    "fertilizer","manure","dose","spacing","seed rate","irrigation","soil",
    "variety","yield","spray","medicine","control"
]
ISSUE_HINTS_NP = [
    "रोग","किरा","कीरा","फफूँद","ढुसी","भाइरस","ब्याक्टेरिया",
    "मल","खाद","मात्रा","डोज","दुरी","बीउ","बिउ दर","सिँचाइ","माटो",
    "जात","उत्पादन","औषधि","छर्क","नियन्त्रण","उपाय"
]

def _now() -> int:
    return int(time.time())

def _clean(s: str) -> str:
    return " ".join((s or "").strip().split())

def _has_agri_anchor(text: str) -> bool:
    return bool(AGRI_ANCHORS_EN.search(text or "") or AGRI_ANCHORS_NP.search(text or ""))

def _looks_like_followup(text: str) -> bool:
    t = _clean(text)
    if not t:
        return False
    # short OR pronoun/starter signals
    if len(t.split()) <= 4:
        return True
    if FOLLOWUP_EN.search(t) or FOLLOWUP_NP.search(t):
        return True
    return False

def _is_bad_crop_candidate(c: str) -> bool:
    if not c:
        return True
    low = c.lower().strip()
    # remove punctuation-ish
    low = re.sub(r"[^a-z\u0900-\u097F ]+", "", low).strip()
    if not low:
        return True
    if low in STOPWORDS_EN:
        return True
    if c in STOPWORDS_NP:
        return True
    # very generic single token
    if low in {"crop", "plant", "farming"}:
        return True
    return False

class TopicMemory:
    """
    Stores SMALL "active topic" per session.
    Robust rules:
    - Extract crop only when agriculture context is present
    - Block common false crops via stopwords
    - Carry crop forward only for true follow-ups (short/pronoun)
    """

    def __init__(self, redis_client, ttl_seconds: int = 20 * 60):
        self.redis = redis_client
        self.ttl = ttl_seconds

    def _key(self, session_id: str) -> str:
        return f"topic:session:{session_id}"

    def get(self, session_id: str) -> Dict:
        if not self.redis:
            return {}
        try:
            raw = self.redis.get(self._key(session_id))
            return json.loads(raw) if raw else {}
        except Exception:
            return {}

    def set(self, session_id: str, state: Dict):
        if not self.redis:
            return
        try:
            state = dict(state or {})
            state["updated_at"] = _now()
            self.redis.set(self._key(session_id), json.dumps(state, ensure_ascii=False))
            self.redis.expire(self._key(session_id), self.ttl)
        except Exception:
            pass

    def detect_lang(self, text: str) -> str:
        return "ne" if DEVANAGARI_RE.search(text or "") else "en"

    def is_fresh(self, state: Dict) -> bool:
        ts = int((state or {}).get("updated_at") or 0)
        return bool(ts and (_now() - ts) <= self.ttl)

    def extract_issue(self, text: str) -> Optional[str]:
        t = (text or "").lower()
        for w in ISSUE_HINTS_EN:
            if w in t:
                return w
        for w in ISSUE_HINTS_NP:
            if w in (text or ""):
                return w
        return None

    def extract_stage(self, text: str) -> Optional[str]:
        t = (text or "").lower()
        for w in STAGE_EN:
            if w in t:
                return w
        for w in STAGE_NP:
            if w in (text or ""):
                return w
        return None

    def extract_location(self, text: str) -> Optional[str]:
        t = (text or "").lower()
        for w in LOC_HINTS:
            if w in t:
                return w
        for w in LOC_HINTS_NP:
            if w in (text or ""):
                return w
        return None

    def extract_crop(self, text: str) -> Tuple[Optional[str], float, str]:
        """
        Returns: (crop, confidence, source)
        Confidence matters so we don't overwrite with weak guesses.
        """

        raw = _clean(text)
        low = raw.lower()

        # Require agri anchors to avoid capturing random nouns as crops
        if not _has_agri_anchor(raw):
            return None, 0.0, "no_anchor"

        # 1) Explicit label: "crop: tomato" / "बाली: धान"
        m = re.search(r"(crop|बाली)\s*[:\-]\s*([^\n,]+)", raw, re.I)
        if m:
            cand = _clean(m.group(2))[:30]
            if not _is_bad_crop_candidate(cand):
                return cand, 0.95, "explicit"

        # 2) EN: "fertilizer for X", "disease in X"
        m = re.search(r"\bfor\s+([a-z][a-z\- ]{2,30})\b", low)
        if m:
            cand = " ".join(m.group(1).strip().split()[:2])
            if not _is_bad_crop_candidate(cand):
                return cand, 0.75, "for"

        m = re.search(r"\bin\s+([a-z][a-z\- ]{2,30})\b", low)
        if m:
            cand = " ".join(m.group(1).strip().split()[:2])
            if not _is_bad_crop_candidate(cand):
                return cand, 0.65, "in"

        # 3) NP: "X मा मल", "X को रोग" (capture first devanagari token before मा/को/का/की)
        m = re.search(r"([\u0900-\u097F]{2,20})\s*(मा|को|का|की)\b", raw)
        if m:
            cand = m.group(1).strip()
            if not _is_bad_crop_candidate(cand):
                return cand, 0.75, "np_case"

        return None, 0.0, "none"

    def update_from_user_text(self, session_id: str, user_text: str) -> Dict:
        prev = self.get(session_id)
        prev_fresh = self.is_fresh(prev)

        lang = self.detect_lang(user_text)
        is_followup = _looks_like_followup(user_text)

        new_crop, crop_conf, crop_src = self.extract_crop(user_text)
        new_issue = self.extract_issue(user_text)
        new_stage = self.extract_stage(user_text)
        new_loc = self.extract_location(user_text)

        # start state
        state = dict(prev) if prev_fresh else {}

        prev_crop = (state.get("crop") or "").strip()
        prev_conf = float(state.get("crop_confidence") or 0.0)

        # ✅ Crop update rules:
        # - Accept new crop only if it exists and confidence is strong OR better than previous
        # - Carry previous crop ONLY if follow-up AND fresh AND no new crop detected
        if new_crop and crop_conf >= max(0.70, prev_conf + 0.05):
            if new_crop != prev_crop:
                state["crop"] = new_crop
                state["crop_confidence"] = crop_conf
                state["crop_source"] = crop_src
                # reset to avoid contamination
                state["issue"] = ""
                state["stage"] = ""
        else:
            # carry crop only if follow-up
            if (not new_crop) and prev_fresh and is_followup:
                state["crop"] = prev_crop
                state["crop_confidence"] = prev_conf
                state["crop_source"] = state.get("crop_source", "carry")
            # if not followup, do NOT carry crop (prevents "Masuro" -> rice contamination)
            if not is_followup:
                # keep location, but don't force crop
                state["crop"] = ""
                state["crop_confidence"] = 0.0
                state["crop_source"] = "cleared_new_topic"

        # Update other fields if detected
        if new_issue:
            state["issue"] = new_issue
        if new_stage:
            state["stage"] = new_stage
        if new_loc:
            state["location"] = new_loc

        state["lang"] = lang
        state["is_followup_hint"] = bool(is_followup)

        clean_state = {
            "crop": state.get("crop", ""),
            "crop_confidence": float(state.get("crop_confidence") or 0.0),
            "crop_source": state.get("crop_source", ""),
            "issue": state.get("issue", ""),
            "stage": state.get("stage", ""),
            "location": state.get("location", ""),
            "lang": state.get("lang", lang),
            "is_followup_hint": bool(state.get("is_followup_hint", False)),
        }

        self.set(session_id, clean_state)
        return clean_state
