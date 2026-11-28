from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, Optional, Literal, Tuple
import json
import logging

logger = logging.getLogger(__name__)



DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

# Broad agri keywords (NOT crop-specific)
AGRI_KEYWORDS = re.compile(
    r"\b("
    r"agriculture|farming|cultivation|kheti|krishi|बाली|खेती|खेत|"
    r"fertilizer|manure|compost|urea|dap|npk|मल|खाद|युरिया|डिएपी|"
    r"pest|insect|disease|fungus|virus|kira|रोग|किरा|फफूँद|ढुसी|"
    r"spray|medicine|औषधि|दवा|छर्क|"
    r"irrigation|water|soil|ph|सिँचाइ|पानी|माटो|"
    r"seed|seed rate|nursery|transplant|spacing|बीउ|नर्सरी|रोपाइँ|दुरी|"
    r"yield|production|उत्पादन"
    r")\b",
    re.I,
)

AMBIGUOUS_SHORT = re.compile(
    r"^(how|what|why|when|where|which)\b.*\?$|^(solution|fix|help|steps?|tips?)\??$",
    re.I,
)

FOLLOWUP_EN = re.compile(r"\b(it|this|that|these|those|they|them|its)\b", re.I)
FOLLOWUP_NP_PRONOUN = re.compile(r"(यो|त्यो|यसको|त्यसको|उही|यसमा|त्यसमा)", re.I)
FOLLOWUP_NP_STARTER = re.compile(r"(कसरी|के गर्ने|अनि|त्यसपछि)", re.I)

FollowUpReason = Literal["pronoun", "starter", "short_with_topic", "short_with_history", "none"]
FORBIDDEN_RE = re.compile(r"\b(marijuana|cannabis|weed|ganja|hash|hemp)\b", re.I)

Intent = Literal["agri", "general", "unclear", "forbidden"]
Action = Literal["retrieve", "web", "retrieve_then_web", "clarify", "refuse"]

# Clarify gate for risky agri questions
AGRI_NEEDS_DETAILS = re.compile(
    r"\b("
    r"मल|fertilizer|urea|dap|npk|"
    r"medicine|औषधि|दवा|spray|छर्क|"
    r"fungus|फङ्गस|ढुसी|"
    r"disease|रोग|"
    r"pest|किरा|insect|"
    r"control|manage|उपाय|नियन्त्रण|"
    r"best\b"
    r")\b",
    re.I,
)

SYMPTOM_HINTS = re.compile(
    r"(दाग|धब्बा|पहेंलो|सुक्यो|कुहियो|सेतो\s*तह|धुलो|झर्ने|मुर्छा|गल्ने|"
    r"spots?|yellow|wilts?|rot|mold|powder|blight|lesion)",
    re.I,
)

def _clean(s: str) -> str:
    return " ".join((s or "").strip().split())

def _contains_devanagari(s: str) -> bool:
    return bool(DEVANAGARI_RE.search(s or ""))

def _has_any_topic(topic_state: Optional[Dict]) -> bool:
    topic_state = topic_state or {}
    return bool(
        (topic_state.get("crop") or "").strip()
        or (topic_state.get("issue") or "").strip()
        or (topic_state.get("stage") or "").strip()
        or (topic_state.get("location") or "").strip()
    )

def _agri_missing_critical_details(uq: str, topic_state: Optional[Dict]) -> Tuple[bool, str]:
    topic_state = topic_state or {}
    q = _clean(uq).lower()
    crop = _clean(topic_state.get("crop", ""))
    stage = _clean(topic_state.get("stage", ""))
    issue = _clean(topic_state.get("issue", ""))

    if AGRI_NEEDS_DETAILS.search(q):
        # If crop unknown AND query itself doesn't mention any agri keyword, clarify.
        # (This keeps it crop-agnostic but still safe.)
        if not crop: #and not AGRI_KEYWORDS.search(q):
            return True, "Missing crop for recommendation (fertilizer/medicine/control)."

        # Stage often required for dose/timing questions
        if not stage and re.search(r"\b(मल|fertilizer|spray|छर्क|medicine|औषधि|fungus|रोग|किरा)\b", q, re.I):
            return True, "Missing crop stage (nursery/transplanted/flowering/etc.)."

        # Disease/pest questions need symptom hints unless issue already known
        if re.search(r"\b(रोग|disease|fungus|फङ्गस|किरा|pest|insect)\b", q, re.I) and not SYMPTOM_HINTS.search(q):
            if not issue:
                return True, "Missing symptoms/signs for disease/pest/fungus question."

    return False, ""

@dataclass
class RouteDecision:
    intent: Intent
    action: Action
    is_followup: bool
    followup_reason: FollowUpReason
    user_query: str
    retrieval_query_seed: str
    web_query: str
    reason: str

def _infer_language(query: str, topic_state: Optional[Dict] = None) -> Literal["ne", "en"]:
    topic_state = topic_state or {}
    if _contains_devanagari(query):
        return "ne"
    if (topic_state.get("lang") or "").lower().startswith("ne"):
        return "ne"
    return "en"

def infer_intent(query: str, history: str = "", topic_state: Optional[Dict] = None) -> Intent:
    topic_state = topic_state or {}
    q = _clean(query).lower()
    if FORBIDDEN_RE.search(q):
        return "forbidden"

    has_topic = bool((topic_state.get("crop") or "").strip() or (topic_state.get("issue") or "").strip())
    has_agri_kw = bool(AGRI_KEYWORDS.search(q))
    if has_agri_kw or has_topic:
        return "agri"

    if len(q.split()) <= 4:
        return "unclear"

    return "general"

def infer_followup(query: str, history: str = "", topic_state: Optional[Dict] = None) -> Tuple[bool, FollowUpReason]:
    topic_state = topic_state or {}
    q = _clean(query).lower()
    if not q:
        return False, "none"

    if FOLLOWUP_EN.search(q) or FOLLOWUP_NP_PRONOUN.search(q):
        return True, "pronoun"

    has_topic = bool((topic_state.get("crop") or "").strip() or (topic_state.get("issue") or "").strip())

    if FOLLOWUP_NP_STARTER.search(q) and (has_topic or bool(history)):
        return True, "starter"

    if has_topic and len(q.split()) <= 4:
        return True, "short_with_topic"

    if history and len(q.split()) <= 4 and (AMBIGUOUS_SHORT.search(q) or q.startswith("?")):
        return True, "short_with_history"

    return False, "none"

def build_retrieval_query(user_query: str, topic_state: Optional[Dict] = None, is_followup: bool = False) -> str:
    topic_state = topic_state or {}
    q = _clean(user_query)
    if not q:
        return ""

    # ✅ only anchor on follow-up
    if not is_followup:
        return q

    crop = _clean(topic_state.get("crop", ""))
    issue = _clean(topic_state.get("issue", ""))
    stage = _clean(topic_state.get("stage", ""))
    location = _clean(topic_state.get("location", ""))

    # keep it short to avoid polluting embedding query too much
    if len(q.split()) <= 8 and (crop or issue or stage or location):
        return _clean(f"{crop} {issue} {stage} {location} {q}")

    return q

def build_web_query(user_query: str, intent: Intent, topic_state: Optional[Dict] = None, is_followup: bool = False) -> str:
    topic_state = topic_state or {}
    q = _clean(user_query)
    if not q:
        return ""

    # only expand short queries when follow-up
    if is_followup and len(q.split()) <= 5:
        crop = _clean(topic_state.get("crop", ""))
        issue = _clean(topic_state.get("issue", ""))
        stage = _clean(topic_state.get("stage", ""))
        location = _clean(topic_state.get("location", ""))

        parts = [q]
        for x in (crop, issue, stage, location):
            if x:
                parts.append(x)

        if intent == "agri":
            parts.append("agriculture crop management")

        return " ".join(parts).rstrip("?").strip()

    return q.rstrip("?").strip()

def decide_route(
    user_query: str,
    history: str = "",
    topic_state: Optional[Dict] = None,
    enable_web_fallback: bool = True,
) -> RouteDecision:
    topic_state = topic_state or {}
    uq = _clean(user_query)

    intent = infer_intent(uq, history=history, topic_state=topic_state)
    is_follow, why_follow = infer_followup(uq, history=history, topic_state=topic_state)

    if intent == "unclear" and not topic_state.get("crop") and not history:
        return RouteDecision(
            intent=intent,
            action="clarify",
            is_followup=False,
            followup_reason="none",
            user_query=uq,
            retrieval_query_seed=uq,
            web_query="",
            reason="Query short/ambiguous + no topic/history → clarify.",
        )

    if intent == "agri":
        need_clarify, why = _agri_missing_critical_details(uq, topic_state=topic_state)
        if need_clarify and not _has_any_topic(topic_state) and not history:
            return RouteDecision(
                intent=intent,
                action="clarify",
                is_followup=is_follow,
                followup_reason=why_follow,
                user_query=uq,
                retrieval_query_seed=build_retrieval_query(uq, topic_state=topic_state, is_followup=is_follow),
                web_query="",
                reason=f"Agri clarify gate → {why}",
            )
    
    if intent == "forbidden":
        return RouteDecision(
            intent=intent,
            action="refuse",
            is_followup=False,
            followup_reason="none",
            user_query=uq,
            retrieval_query_seed="",
            web_query="",
            reason="Forbidden topic → refuse.",
        )
    

    web_query = build_web_query(uq, intent=intent, topic_state=topic_state, is_followup=is_follow)
    retrieval_seed = build_retrieval_query(uq, topic_state=topic_state, is_followup=is_follow)

    if intent == "general":
        action: Action = "web" if enable_web_fallback else "retrieve"
    else:
        action = "retrieve_then_web" if enable_web_fallback else "retrieve"

    return RouteDecision(
        intent=intent,
        action=action,
        is_followup=is_follow,
        followup_reason=why_follow,
        user_query=uq,
        retrieval_query_seed=retrieval_seed,  # ✅ keep the follow-up-aware seed
        web_query=web_query,
        reason=f"intent={intent}, followup={is_follow}({why_follow}), action={action}, web_query={web_query!r}",
    )

class AgricultureEntityExtractor:
    """
    Uses a fast LLM to dynamically extract agriculture entities from roman Nepali/Devanagari and 
    translate them into standaralized English tags.
    """
    def __init__(self,llm):
        self.llm = llm

    def extract(self, query: str, current_state:Optional[Dict]= None)->Dict:
        current_state = current_state or {}

        #Don't need to extract  if the query is extremely short and greeting
        if len(query.split())<2:
            return current_state
        system_prompt = (
            "You are an expert Agricultural AI Data Extractor.\n"
            "Read the user's query (which may be in Nepali, Roman Nepali, or English).\n"
            "Extract the key agricultural entities and translate them into standardized ENGLISH.\n"
            "Output ONLY a valid JSON object with the following keys. Use null if the entity is not present.\n"
            "KEYS:\n"
            '- "crop": The plant, fruit, or vegetable (e.g., "tomato", "wheat", "eggplant").\n'
            '- "issue": The disease, pest, or goal (e.g., "late blight", "price", "fertilizer").\n'
            '- "region": The geographic region if mentioned (e.g., "terai", "pahad").\n'
            '- "stage": The growth stage if mentioned (e.g., "nursery", "flowering").\n'
        )
        user_prompt = f"User Query:{query}\n\nOutput only JSON:"
        
        try:
            #use invode to get llm response
            response = self.llm.invoke([
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ])
            #Clean the output in case LLM markedown'''jason....'''
            raw_text = getattr(response, "content", str(response)).strip()
            # raw_text = raw_text.strip("`").removeprefix("json").strip()
            #json finder
            import re
            match = re.search(r'\{.*\}', raw_text, re.DOTALL)

            if match:
                clean_json = match.group(0)
                extracted_data =json.loads(clean_json)

                #merge with current state(so don't overwirte known things with nulls)
                for key in["crop","issue","region","stage"]:
                    if extracted_data.get(key):
                        current_state[key] = str(extracted_data[key]).lower()
                
                logger.info(f"[EXtractor] Updated Topic state: {current_state}")
            else:
                logger.warning(f'[Extractor] No Json found in output : {raw_text}')
            return current_state
        except Exception as e:
            logger.error(f"[Extractor] failed to parse JSON from LLM: {e}")
            return current_state
        
