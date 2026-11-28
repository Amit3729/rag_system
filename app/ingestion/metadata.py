import re
from langchain_core.documents import Document
import logging
logger = logging.getLogger(__name__)
import json
from typing import Dict
from app.llms.groq_llm import get_fast_llm

logger = logging.getLogger(__name__)

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")


#Allow English letters, digits , Devanagari, whitespace and a few puncation mark

_WEIRD = re.compile(r"[^a-zA-Z0-9\u0900-\u097F\s\.,:%\-\(\)/\|\+\=\–—•]")  # allow more table symbols
_LETTERS = re.compile(r"[a-zA-Z\u0900-\u097F]")
_MANY_PUNCT = re.compile(r"[\!\@\#\$\%\^\&\*\<\>\~]{6,}")  # long punct runs
_NUM = re.compile(r"\b\d[\d,\.]*\b")

_STOPWORDS = {
    "the","a","an","and","or","to","of","in","on","for","with","is","are","was","were",
    "what","which","when","where","why","how","according"
}
_TOKEN_RE = re.compile(r"[a-zA-Z\u0900-\u097F0-9]+")


BAD_MARKERS = [
    "Error code:", "Request too large", "Traceback", "Internal Server Error",
    "RuntimeError:", "Exception:", "HTTP/1.1"
]



def detect_lang(text: str)->str:
    return "ne"  if DEVANAGARI_RE.search(text or "") else "en"

def infer_doc_type(suffix:str)->str:
    suffix = (suffix or "").lower()
    if suffix == ".pdf":
        return "pdf_chunk"
    if suffix in [".txt", ".md"]:
        return "text_chunk"
    if suffix == ".csv":
        return "chunk"
    return "chunk"
def infer_intent_simple(text: str)->str:
    t_raw = text or ""
    t_low = t_raw.lower()
    
    if any (k in t_raw for k in["रोग", "ढुसी", "फफूंदी", "फङ्गस"]) or \
        any(k in t_low for k in ["pest", "insect", "aphid", "borer", "mite", "fly", "weevil"]):
        return "pest"
    
    if any(k in t_raw for k in ["मल", "खाद", "गोबर", "कम्पोस्ट"]) or \
       any(k in t_low for k in ["fertilizer", "urea", "dap", "npk", "compost", "manure"]):
        return "fertilizer"

    if any(k in t_raw for k in ["रोपाइँ", "रोपाई", "नर्सरी", "ब्याड", "बीउ", "बिउ", "समय", "महिना", "कहिले"]) or \
       any(k in t_low for k in ["transplant", "nursery", "seed rate", "spacing", "planting time", "sowing time"]):
        return "cultivation"

    return "general"

def looks_garbled(text: str, weird_threshold:float = 0.10, min_letter_ratio:float = 0.15)->bool:
    '''
    Return True if the text looks like broken OCR/encoding noise.
    we measure ratio of weird character of total length
    '''
    t = (text or "").strip()
    if not t:
        return True
    
    #if very short,don't call it garbled(let other checks decide)
    if len(t) < 120:
        return False
    
    weird = len(_WEIRD.findall(t))
    weird_ratio = weird/max(1,len(t))

    letters = len(_LETTERS.findall(t))
    letter_ratio = letters / max(1, len(t))
    #Junk: long puncations streaks
    if _MANY_PUNCT.search(t):
        return True
    
    #Too weird  and not enough  streaks
    if weird_ratio > weird_threshold and letter_ratio < min_letter_ratio:
        return True
    return False

def needs_number(query:str)->bool:
    '''
    Detect if user query likely expects a numeric / statistical answer.

    '''
    q = (query or "").lower()
    nep = query or ""

    english_hits = any(k in q for k in[
         "production", "volume", "quantity", "yield", "area", "total",
        "how many", "number", "statistics", "data",
        "mt", "ton", "tons", "tonnes",
        "fiscal year"
    ])
    nepal_hits = any(k in nep for k in[
        "उत्पादन", "परिमाण", "मात्रा", "आकडा", "कति", "जम्मा",
        "क्षेत्रफल", "टन", "मेट्रिक टन", "आर्थिक वर्ष", "नवीनतम", "तथ्यांक"
    ])

    return english_hits or nepal_hits

#Improved ingestion gate 
def should_ingest_doc(doc:Document)->bool:
    meta = doc.metadata or {}
    src = (meta.get("source")or "").lower()
    text = (doc.page_content or "").strip()
    
    if not text or len(text) < 80:
        return False
    
    #Block errors/logs
    if any (m in text for m in BAD_MARKERS):
        logger.info("INGEST_SKIP: bad_marker source=%s", src)
        return False
    
    #If it's grabled, only keep it if it still has strong evidance (numbers/letters)
    if looks_garbled(text):
        has_letters = bool(_LETTERS.search(text))
        has_nums = bool(_NUM.search(text))
        if not (has_letters and has_nums):
            logger.info("INGEST_SKIP: garbled source=%s", src)
            return False
        
    return True

def token_coverage(query: str, context:str, min_token_len: int = 3)->float:
    '''
    Fraction of (non stopword) query tokens that appear in context.
    Domain-agnostic grounding signal.
    '''
    q = (query or "").lower()
    c = (context or "").lower()

    q_tokens = [t for t in _TOKEN_RE.findall(q) if len(t) >= min_token_len and t not in _STOPWORDS]
    if not q_tokens:
        return 0.0
    
    hit = 0
    for t in set(q_tokens):
        if t in c:
            hit +=1
    return hit/ max(1, len(set(q_tokens)))

def doc_trust_score(docs, trusted_sources = None)->float:
    '''
    Returns ratio of docs whose metadata source is trusted.
    Domain-agnostic as long as you define trusted sources list.
    '''
    trusted_sources = trusted_sources or {"user_upload", "web"}
    if not docs:
        return 0.0
    good = 0
    for d in docs:
        src = ((d.metadata or {}).get("source") or "").lower()
        if src in trusted_sources:
            good += 1
    return good / (max(1, len(docs)))

#LLM Metadata Tagger
class DocumentMetadataTagger:
    def __init__(self):
        self.llm = get_fast_llm()

    def tag_chunk(self,text:str):
        '''
        Read a chunk of text and extract the core africulture entities
        '''
        if len(text.split()) < 10:
            return{"crop": "" , "region": "", "issue": ""}
        system_prompt = (
            "You are an expert Agricultural Data Tagger.\n"
            "Read the following text from an agricultural manual (which may be in Nepali/Devanagari or English).\n"
            "Identify the primary crop, region, and issue being discussed.\n"
            "Translate the concepts to standard ENGLISH.\n"
            "Output ONLY a raw JSON object. Do not add markdown or conversational text.\n\n"
            "KEYS:\n"
            '- "crop": The main crop (e.g., "tomato", "wheat", "rice"). If none, use "".\n'
            '- "region": The specific region (e.g., "terai", "pahad", "himalaya"). If none, use "".\n'
            '- "issue": The topic (e.g., "fertilizer", "late blight", "planting time"). If none, use "".\n'
        )
        user_prompt = f"TEXT TO TAG:\n{text[:1500]}\n\nOUTPUT ONLY JSON:"

        try:
            response = self.llm.invoke([
                {"role":"system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]

            )
            raw_text = getattr(response, "content", str(response))
            match = re.search(r'\{.*\}', raw_text, re.DOTALL)

            if match:
                clean_json =match.group(0)
                extracted_data = json.loads(clean_json)
                return{
                    "crop": str(extracted_data("crop", "")).lower().strip(),
                    "region": str(extracted_data("region", "")).lower().strip(),
                    "issue": str(extracted_data("issue", "")).lower().strip(),
                }
            return {
                "crop": "",
                "region": "",
                "issue": ""
            }
        except Exception as e:
            logger.error(f"[Tagger] failed to tag document chunk;: {e}")
            return {"crop": "", "region": "", "issue": ""}
        
    def process_document(self, docs:list[Document])-> list[Document]:
        '''
        Loops through a list of split documents  and attaches the sticky notes.
        ''' 
        logger.info(f'Starting LLM Metadata Tagging for {len(docs)} chunks...')
        for i, doc in enumerate(docs):
            tags = self.tag_chunk(doc.page_content)

            if not doc.metadata:
                doc.metadata = {}
            if tags["crop"]: doc.metadata["crop"] = tags["crop"]
            if tags["region"]: doc.metadata["region"] = tags["region"]
            if tags["issue"]: doc.metadata["issue"] = tags["issue"]

            if i % 10 == 0 and i>0:
                logger.info(f"Tagged {i}/{len(docs)} chunks...")

        logger.info(f"Finished  tagging all documents")
        return docs


        
        