import logging
import re
from typing import List, Dict, Optional
from datetime import datetime

from langchain_core.documents import Document

from app.llms.groq_llm import get_fast_llm
from app.core.deps import get_advanced_retriever
from app.services.web_service import WebScrapingService
from app.retrievers.contextual_query_rewriter import ContextualQueryRewriter
from app.chains.prompt_templates import RAG_PROMPT
from app.utils.helpers import format_docs
from app.chains.router import decide_route, build_web_query, infer_intent, build_retrieval_query, AgricultureEntityExtractor
from app.ingestion.metadata import looks_garbled, token_coverage, doc_trust_score
from app.retrievers.multi_query import MultiQueryExpander
from qdrant_client.http import models


logger = logging.getLogger(__name__)


# -------------------------
# Language + follow-up helpers
# -------------------------
DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
# FOLLOWUP_EN = re.compile(r"\b(it|this|that|these|those|they|them|its)\b", re.I)
# FOLLOWUP_NP = re.compile(r"(यो|त्यो|यसको|त्यसको|उही|यसमा|त्यसमा|कसरी|के गर्ने)", re.I)

# NEW: Robust Roman Nepali Trigger Words (Grammar Particles + Common Words)
ROMAN_TRIGGERS = {
    # Grammar/Particles
    "k", "ke", "ko", "ma", "cha", "chha", "ho", "haina", "hola",
    "kasari", "kaha", "kati", "kahile", "kun", "kina", 
    "garne", "garnu", "gare", "garda", "gardai", "garchu",
    "lagi", "lai", "le", "bata", "sanga", "sit", "ma",
    # Agri Words
    "kheti", "bali", "rog", "kira", "mal", "biu", "dhulo", "paani", "jara", "pat",
    # Greetings/Pronouns
    "namaste", "dhanyabad", "hajur", "tapai", "timi", "yo", "tyo"
}

# ⚠️ IMPORTANT: remove single-letter "k" if it causes false positives
ROMAN_NEPALI_RE = re.compile(
    r"\b(kha|k cha|kasari|kheti|rog|mal|pani|phal|kira)\b",
    re.I
)
GREET_RE = re.compile(
    r"^\s*(hi|hello|hey|hlo|namaste|namaskar|नमस्ते|नमस्कार|salam|yo)\s*[\!\.\?]*\s*$",
    re.I
)

FORBIDDEN_RE = re.compile(
    r"(?i)\b("
    r"marijuana|marihuana|cannabis|weed|ganja|gaja|charas|chares|hash|hashish|bhang|bhaang|hemp|"
    r"opium\s*poppy|poppy|opium|afim|"
    r"coca|coca\s*bush|coca\s*plant"
    r")\b|"
    r"(गाँजा|गांजा|भाङ|भांग|चरेस|अफिम|कोका)"
)

class RAGChain:
    def __init__(
        self,
        min_docs_threshold: int = 2,
        enable_web_fallback: bool = True,
        auto_ingest: bool = True,
        top_k: int = 8,
        max_context_chars: int = 15000,
    ):
        print("✅ RAGChain merged (Follow-up rewrite → Qdrant → Web fallback → Auto-ingest)")

        self.retriever = get_advanced_retriever()
        self.llm = get_fast_llm()
        self.prompt = RAG_PROMPT
        self.web_scraper = WebScrapingService(max_results=3)
        self.contextual_rewriter = ContextualQueryRewriter(self.llm)
        self.multi_query_expander = MultiQueryExpander(self.llm)
        self.entity_extractor = AgricultureEntityExtractor(self.llm)

        self.min_docs_threshold = min_docs_threshold
        self.enable_web_fallback = enable_web_fallback
        self.auto_ingest = auto_ingest

        self.top_k = top_k
        self.max_context_chars = max_context_chars

    # -------------------------
    # Normalization
    # -------------------------
    def normalize_query(self, query: str) -> str:
        if not query:
            return ""
        q = " ".join(query.strip().split())
        if not DEVANAGARI_RE.search(q):
            q = q.lower()
        return q

    # -------------------------
    # Language decision
    # -------------------------
    def should_answer_nepali(self, query: str) -> bool:
        '''
        Determines if the query is in nepali(Devannagari or Roman).
        Uses a set intersection strategy for Roman Nepali to AVOID regex failure
        '''
        if not query:
            return False
        #1. check devanagari(easy)
        if DEVANAGARI_RE.search(query):
            return True
        #2. Check Roman Nepali Triggers
        q_lower = query.lower()
        words = set(re.findall(r"\b\w+\b", q_lower))
        # Find intersection between query words and our trigger set
        matches = words.intersection(ROMAN_TRIGGERS)

        #If 2 or more trigger words found ->It's Nepali 
        if len(matches) >= 2:
            return True
        return False
        # q = query or ""
        # return bool(DEVANAGARI_RE.search(q) or ROMAN_NEPALI_RE.search(q.lower()))

    def _contains_devanagari(self, text: str) -> bool:
        return bool(DEVANAGARI_RE.search(text or ""))
    
    def _contains_roman_nepali(self,text: str)->bool:
        return bool(ROMAN_NEPALI_RE.search((text or "").lower()))
    

    # -------------------------
    # Output cleanup
    # -------------------------
    def _clean_model_output(self, text: str) -> str:
        if not text:
            return ""
        t = text.strip()
        # Safely remove known headers if they exist at the very start
        headers = ["AGRICULTURE QUESTION", "GREETING / SMALL TALK", "OFFENSIVE / VULGAR", "UNKNOWN / UNCLEAR"]
        for h in headers:
            if t.upper().startswith(h):
                # Remove the header and any leading whitespace/newlines
                t = t[len(h):].lstrip()
        t = re.sub(r"^Output Language:\s*.*\n+", "", t, flags=re.IGNORECASE)

        # Remove repeated question echo
        lines = [ln.strip() for ln in t.splitlines()]
        nonempty = [ln for ln in lines if ln]
        if len(nonempty) >= 2 and nonempty[0].endswith("?") and nonempty[1] == nonempty[0]:
            lines.remove(nonempty[0])

        # Keep single blank lines: Markdown needs them to end a list before a new paragraph.
        return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()

    # -------------------------
    # Deduplication
    # -------------------------
    def _normalize_for_dedupe(self, text: str) -> str:
        text = (text or "").lower()
        text = re.sub(r"\s+", " ", text)
        text = re.sub(r"[^\w\s\u0900-\u097F]", "", text)
        return text.strip()

    def dedupe_docs(self, docs: List[Document]) -> List[Document]:
        seen = set()
        unique = []
        for d in docs:
            content = str(getattr(d, "page_content", "") or "").strip()
            key = self._normalize_for_dedupe(content)[:300]
            if not key:
                key = str(getattr(d, "metadata", {}))
            if key in seen:
                continue
            seen.add(key)
            unique.append(d)
        return unique


    def _dedupe_repeated_lines(self, text: str, max_repeat: int = 1) -> str:
        counts = {}
        out = []
        for line in (text or "").splitlines():
            s = line.strip()
            if not s:
                continue
            counts[s] = counts.get(s, 0) + 1
            if counts[s] <= max_repeat:
                out.append(line)
        return "\n".join(out)
  
    # -------------------------
    # Poor answer detection (for web retry)
    # -------------------------
    def is_poor_answer(self, answer: str) -> bool:
        if not answer or len(answer.strip()) < 30:
            return True

        low = answer.lower()
        bad_phrases = [
            "not enough information",
            "documents do not mention",
            "information is not available",
            "cannot answer",
            "i don't know",
            "not specified",
            "does not provide",
            "context does not provide",
        ]
        return any(p in low for p in bad_phrases)

    # -------------------------
    # Web query simplifier
    # -------------------------
    def simplify_for_web(self, query: str,topic_state: Optional[Dict]) -> str:
        topic_state = topic_state or {}
        q = (query or "").strip()
        #if very short , do not strip . Add topic hints
        if len(q.split()) <=4:
            crop = topic_state.get('crop')
            return f"{q} {crop}"
        prefixes = ["what is", "what are", "tell me about", "explain", "describe", "how to"]
        for p in prefixes:
            if q.startswith(p):
                q = q[len(p):]
        return q.rstrip("?").strip()

    # -------------------------
    # Web search + metadata
    # -------------------------
    async def web_search(self, query: str, topic_state: Dict = None, intent:str ='agri') -> List[Document]:
        topic_state = topic_state or {}

        lang = "ne" if self.should_answer_nepali(query) else "en"

        #use  router-style web query expansion 
        intent = infer_intent(query, topic_state=topic_state)
        # clean_query = build_web_query(query, intent=intent, topic_state= topic_state)
        clean_query = (query or "").strip()

        logger.info(f"🌐 Web search: {clean_query} [{lang}],intent = {intent}" )
        return await self.web_scraper.search_and_scrape(clean_query, lang=lang, intent=intent)
        

        # clean_query = self.simplify_for_web(query,topic_state=topic_state)
        # logger.info(f"🌐 Web search: {clean_query} [{lang}]")
        # return await self.web_scraper.search_and_scrape(clean_query, lang=lang)

    def enrich_web_docs_metadata(self, docs: List[Document], query: str) -> List[Document]:
        lang = "ne" if self.should_answer_nepali(query) else "en"
        enriched = []

        for doc in docs:
            existing = (doc.metadata or {}).copy()

            # try to keep the real URL as source
            url = existing.get("source") or existing.get("url") or "unknown"

            meta = {
                # ✅ keep URL in source (so sources are meaningful + cache detection works)
                "source": url,
                "url": url,

                # ✅ add explicit origin label
                "origin": "web",

                "title": existing.get("title", "Web Document"),
                "language": lang,
                "search_engine": existing.get("search_engine", "duckduckgo"),
                "file_type": ".html",

                # ✅ keep doc_type stable for cache detector
                "doc_type": "web_scraped",

                "scraped_date": datetime.utcnow().isoformat(),
                "query": query,
            }

            # keep any other existing fields
            for k, v in existing.items():
                if k not in meta:
                    meta[k] = v

            enriched.append(Document(page_content=doc.page_content, metadata=meta))

        return enriched


    # -------------------------
    # Ingest into Qdrant
    # -------------------------
    def ingest_to_qdrant(self, docs: List[Document]) -> bool:
        if any(FORBIDDEN_RE.search((d.page_content or "")) for d in docs):
            logger.info("SAFETY_GUARD: skipping ingest of forbidden content")
            return False
        if not docs:
            return False
        try:
            from app.ingestion.splitter import split_documents
            from app.ingestion.indexer import create_qdrant_index

            chunks = split_documents(docs)
            if not chunks:
                return False

            create_qdrant_index(chunks)
            logger.info(f"✅ Ingested {len(chunks)} chunks into Qdrant")
            return True

        except Exception:
            logger.exception("❌ Qdrant ingestion failed")
            return False
    
    def _is_greeting_only(self, query: str) -> bool:
        return bool(GREET_RE.match((query or "").strip()))
    def _is_web_doc(self, d: Document) -> bool:
        m = d.metadata or {}

        # 1) Your explicit flags
        if (m.get("doc_type") == "web_scraped") or (m.get("origin") == "web"):
            return True

        # 2) Sometimes you store URL in source/url fields
        src = f"{m.get('source','')} {m.get('url','')}".lower()
        return ("http://" in src) or ("https://" in src)
    def ingest_final_answer(self, query:str, answer:str, topic_state:Dict):
        '''
       only catch substantial answer
        '''
        if len(answer) < 80 or "docs doesn't contain this information" in answer.lower():
            return
        cache_doc = Document(
            page_content=f"User Question: {query}\n\nExpert Response: {answer}",
            metadata ={
            "source": "Synthetic_cache",
            "doc_type": "cached_answer",
            "crop": topic_state.get('crop'),
            "issue": topic_state.get('issue'),
            "file_type": ".txt"
            }
            
        )
       
      
        #exiting ingestion method
        self.ingest_to_qdrant([cache_doc])
        logger.info(f"💾 Saved answer to Qdrant for query: {query[:30]}...")
    # -------------------------
    # MAIN RUN (merged)
    # -------------------------
    async def run(self, query: str, history: str = "", topic_state: Dict = None, filters: Optional[Dict] = None) -> Dict:
        req_id = datetime.utcnow().strftime("%Y%m%d-%H%M%S-%f")  # request id for logs

        def log(msg):
            logger.info(f"[RAG][{req_id}] {msg}")

        log(f"QUERY(user) = {query!r}")
        if FORBIDDEN_RE.search(query or ""):
            msg = "I can’t help with cultivating marijuana or other illegal drugs. If you meant a legal crop, tell me the crop name (धान/गहुँ/तरकारी) and stage."
            log("SAFETY_GUARD: blocked forbidden request (no retrieve/web/LLM).")
            return {
                "answer": msg,
                "sources": [],
                "used_web_search": False,
                "ingested_to_qdrant": False,
                "total_docs": 0,
                "answered_from": "safety_guard",
                "retrieval_query": "",
                "has_web_cached_in_qdrant": False,
                "req_id": req_id,
            }
        log(f"history_len = {len(history or '')}")
        topic_state = topic_state or {}

        #let LLM brain extract the exact crop/issue before routing
        topic_state = self.entity_extractor.extract(query, current_state=topic_state)
        log(f"Extracted topic state: {topic_state}")



        route = decide_route(
            user_query=query, 
            history=history,
            topic_state=topic_state,
            enable_web_fallback=self.enable_web_fallback
        )
        log(f'Route: {route.reason}')

        #Greating should Not tigger
        if self._is_greeting_only(query):
            if self.should_answer_nepali(query):
                answer = "नमस्कार 🙏 तपाईंलाई कुन बाली (धान/गहुँ/तरकारी) वा कुन कृषि समस्यामा सहयोग चाहिएको हो?"
            else:
                  answer = "Hello! What crop (rice/wheat/vegetables) or agriculture issue can I help you with?"
            log("GREETING: short-circuit (no retrieval/web).")
            return {
                "answer": answer,
                "sources": [],
                "used_web_search": False,
                "ingested_to_qdrant": False,
                "total_docs": 0,
                "answered_from": "greeting",
                "retrieval_query": "",
                "has_web_cached_in_qdrant": False,
                "req_id": req_id,
            }
        user_query = route.user_query  
        retrieval_query = route.retrieval_query_seed or user_query
        web_query = route.web_query or user_query


        # --- Follow-up rewrite (ONLY for retrieval) ---
        is_follow = bool(route.is_followup)
        
        log(f"is_followup = {is_follow} reason ={route.followup_reason}")

        if route.action == "clarify":
            if self.should_answer_nepali(query):
                msg =  "तपाईंको प्रश्न अलि स्पष्ट भएन। कुन बाली (धान/गहुँ/तरकारी) र कुन समस्या/अवस्था (नर्सरी/रोपाइँपछि) हो"
            
            else:
                msg = "Your question isn't clear yet. Which crop (rice/wheat/vegetables) and which stage/issue is it? Please describe symptoms."

            log("ROUTER: clarify triggered.")
            return {
                "answer": msg,
                "sources": [],
                "used_web_search": False,
                "ingested_to_qdrant": False,
                "total_docs": 0,
                "answered_from": "clarify",
                "retrieval_query": retrieval_query,
                "has_web_cached_in_qdrant": False,
                "req_id": req_id,
            }
        if route.action == "refuse":

            msg = "I can’t help with cultivating marijuana or other illegal drugs. If you meant a legal crop, tell me the crop name (धान/गहुँ/तरकारी) and stage."
            log("ROUTER: refuse triggered.")
            return { "answer": msg,
                "sources": [],
                "used_web_search": False,
                "ingested_to_qdrant": False,
                "total_docs": 0,
                "answered_from": "clarify",
                "retrieval_query": retrieval_query,
                "has_web_cached_in_qdrant": False,
                "req_id": req_id,}
        
        
        if is_follow:
            parts = []
            for k in ("crop", "issue", "lang", "location", "stage"):
                v = topic_state.get(k)
                if v:
                    parts.append(f"{k}={v}")
            topic_txt = ", ".join(parts)


        # if is_follow:
        #     topic_txt = f"crop = {topic_state.get('crop')}, issue={topic_state.get('issue')}, lang = {topic_state.get('lang')}"
        if is_follow and route.followup_reason in ("pronoun", "starter", "short_with_history"):
            rewritten = self.contextual_rewriter.rewrite(user_query, history, topic_txt)
            log(f"rewrite_raw = {rewritten!r}")
            if rewritten and rewritten.strip():
                retrieval_query = rewritten

        cleaned = self.normalize_query(retrieval_query)
        log(f"QUERY(retrieval) = {retrieval_query!r}")
        log(f"QUERY(cleaned)   = {cleaned!r}")

        #Expand Query into English and Nepali
        log("Expanding query for dual-language search")
        expanded = self.multi_query_expander.expand(cleaned)
        eng_query = expanded.get("english_query", cleaned)
        nep_query = expanded.get("nepali_query", cleaned)

        log(f"Searching Qdrant (English): {eng_query}")
        log(f"Searching Qdrant (Nepali): {nep_query}")

        #parallel retrive form Qdrant
        # raw_eng = self.retriever.retrieve(query=eng_query,filters=filters, top_k=self.top_k, skip_rewrite=True)
        # raw_nep = self.retriever.retrieve(query=nep_query,filters=filters, top_k=self.top_k, skip_rewrite=True)
        
        qdrant_filters = []
        if topic_state.get("crop"):
            qdrant_filters.append(
                models.FieldCondition(
                    key="metadata.crop", 
                    match=models.MatchValue(value=topic_state["crop"])
                )
            )

        if topic_state.get("region"):
            qdrant_filters.append(
                models.FieldCondition(
                    key="metadata.region", 
                    match=models.MatchValue(value=topic_state["region"])
                )
            )
        final_filter = models.Filter(must=qdrant_filters) if qdrant_filters else None
        raw_docs = self.retriever.retrieve_dual(
            eng_query=  eng_query,
            nep_query=nep_query,
            orginal_query=cleaned,
            filters=final_filter,
            top_k=self.top_k
        )

        # --- Retrieve from Qdrant ---
        #Change tuple resulsts in documents
        # raw = self.retriever.retrieve(query=cleaned, filters=filters, top_k=self.top_k,skip_rewrite=True)
        # raw =raw_eng + raw_nep
        # docs = []
        # for item in raw:
        #     if isinstance(item,tuple) and len(item) == 2 and isinstance(item[0],Document):

        #         doc, score = item
        #         doc.metadata = doc.metadata or {}
        #         doc.metadata['vec_score'] = float(score)
        #         docs.append(doc)
        #     elif isinstance(item, Document):
        #         docs.append(item)
        docs = self.dedupe_docs(raw_docs)
        # ✅ NEW: BROAD SEARCH FALLBACK
        if not docs and final_filter:
            log("Empty results with strict filters. Retrying with broad search...")
            raw_docs_broad = self.retriever.retrieve_dual(
                eng_query=eng_query,
                nep_query=nep_query,
                orginal_query=cleaned,
                filters=None, # <--- Try again with NO filters
                top_k=self.top_k
            )
            docs = self.dedupe_docs(raw_docs_broad)
            log(f"qdrant_docs (broad) = {len(docs)}")

        log(f"qdrant_docs = {len(docs)} (after dedupe)")

        best_vec = 0.0
        for d in docs:
            try:
                best_vec = max(best_vec,float((d.metadata or {}).get("vec_score",0.0)))
            except Exception:
                pass
        log(f"best_vec_score = {best_vec}")
        #Answerability Gate Signals(domain-agnoistic)
        top_for_gate = docs[:min(8, len(docs))]
        preview_text = " ".join([(d.page_content or "")[:900]for d in top_for_gate])

        #vec stats
        vecs =[]
        for d in top_for_gate:
            try:
                vecs.append(float((d.metadata or {}).get("vec_score",0.0)))
            except Exception:
                pass

        vecs.sort(reverse=True)
        best = vecs[0] if vecs else 0.0
        second = vecs[1] if len(vecs) > 1 else 0.0
        mean_top = (sum(vecs)/ max(1, len(vecs))) if vecs else 0.0
        gap = best- second

        garbled = looks_garbled(preview_text)
        coverage = token_coverage(user_query, preview_text)

        #trust : only user upload and web are trusted KB sources
        trust = doc_trust_score(top_for_gate, trusted_sources={"user_upload", "web"}) 

        log(f"[GATE] best={best:.3f} mean={mean_top:.3f} gap={gap:.3f} cov={coverage:.2f} grabled={garbled} trust={trust:.2f}")


        # Debug: show top docs sources/types
        for i, d in enumerate(docs[:3]):
            meta = d.metadata or {}
            log(f"doc[{i}] source={meta.get('source')} doc_type={meta.get('doc_type')} title={meta.get('title')}")
            preview = (d.page_content or "").replace("\n", " ")[:180]
            log(f"doc{i} ] preview= {preview!r}")
     


        # ✅ KEY: detect if Qdrant already contains previously web-ingested chunks
        has_web_cached = any(self._is_web_doc(d) for d in docs)
        log(f"has_web_cached_in_qdrant = {has_web_cached}")

        used_web_search = False
        ingested = False

        # --- Web fallback decision (IMPORTANT CHANGE) ---
        # If Qdrant already has web_scraped docs, DO NOT web search again.
        # ---- Generic thresholds for cosine similarity + normalized embeddings ----
        # Keep these conservative; tune with logs
        VEC_FLOOR = 0.40          # already use this as hard floor
        MEAN_MIN = 0.52           # average should be decent if context is real match
        GAP_MIN  = 0.02           # top result should stand out a bit
        COV_MIN  = 0.18           # at least some query grounding in retrieved text
        TRUST_MIN = 0.50          # at least half of top docs from trusted sources
        retrieval_weak = (best < VEC_FLOOR) or (mean_top < MEAN_MIN) or (gap < GAP_MIN)
        not_grounded   = (coverage < COV_MIN)
        not_trusted    = (trust < TRUST_MIN)
        quality_bad    = garbled
        
        # should_web_fallback = (
        #     self.enable_web_fallback
        #     and (not has_web_cached)            # ✅ prevents repeated web forever
        #     and ((len(docs) < self.min_docs_threshold) or quality_bad or retrieval_weak or not_grounded or not_trusted)
        # )
        should_web_fallback = False
        if self.enable_web_fallback:
            if len(docs) < self.min_docs_threshold:
                should_web_fallback = True
            elif quality_bad:#garbled text
                should_web_fallback = True
            elif retrieval_weak: #socre < 0.50 (irrevalent docs)
                should_web_fallback = True
                if has_web_cached:
                    log("WEB_FALLBACK: forcing retry because cached web docs are weak mataches")
        


        log(f"should_web_fallback = {should_web_fallback}(answarability gate)")

        if should_web_fallback:
            log("WEB_FALLBACK: starting web search...")
            web_docs = await self.web_search(eng_query,topic_state=topic_state, intent=route.intent)
            log(f"web_docs = {len(web_docs)}")

            if web_docs:
                web_docs = self.enrich_web_docs_metadata(web_docs, user_query)

                # ✅ IMPORTANT: ingest MUST UPSERT / ADD, not recreate index
                if self.auto_ingest:
                    ingested = self.ingest_to_qdrant(web_docs)
                    log(f"ingested_to_qdrant = {ingested}")

                docs.extend(web_docs)
                docs = self.dedupe_docs(docs)
                used_web_search = True

        if not docs:
              #Ask for minimal clarification instead of apology
            if route.intent == "agri" and route.is_followup:
                 msg = "अनि कुन बाली (धान/गहुँ/तरकारी) र कुन अवस्था (नर्सरी/रोपाइँपछि) हो? लक्षण पनि भन्नुहोस्।"if self.should_answer_nepali(query) \
                    else "Can you asked  clearly what you want to questions!"
                 log("No_docs: Followup clarity.")
                 return{
                    "answer": msg,
                    "sources": [],
                    "used_web_search": used_web_search,
                    "ingested_to_qdrant": ingested,
                    "total_docs": 0,
                    "answered_from": "none",
                    "retrieval_query": retrieval_query,
                 }  
            
            
            
            msg = "माफ गर्नुहोस्, यस प्रश्नको लागि पर्याप्त जानकारी उपलब्ध छैन।" if self.should_answer_nepali(query) \
                  else "Sorry, I don't have enough information to answer this question."
            log("NO_DOCS: returning fallback message.")
            return {
                "answer": msg,
                "sources": [],
                "used_web_search": used_web_search,
                "ingested_to_qdrant": ingested,
                "total_docs": 0,
                "answered_from": "none",
                "retrieval_query": retrieval_query,
            }

        # --- Build context ---
        context = format_docs(docs)
        context = self._dedupe_repeated_lines(context)[:self.max_context_chars]
        context = context[: self.max_context_chars]
        log(f"context_chars = {len(context)}")

       
       # --- Answer ---
        final_question = retrieval_query if is_follow else user_query
        messages = self.prompt.format_messages(context=context, question=final_question)
        
        user_is_nepali = self.should_answer_nepali(query)
        target_language = "NEPALI (Devanagari script)" if user_is_nepali else "ENGLISH"

        # ✅ FIXED: Added 'f' to make it an f-string, and removed conflicting "Think in English" rule
        system_instruction = (
            f"\n\nIMPORTANT INTERNAL INSTRUCTION:\n"
            f"1. Read the Context carefully. The Context may be in English OR Nepali (Devanagari).\n"
            f"2. You MUST output your final answer strictly in {target_language}.\n"
            f"3. STAY GROUNDED: Base your answer primarily on the provided context. If the context has partial information, provide what you know instead of completely refusing. Only say 'I don't have enough information' if the context is completely unrelated."
            f"4. PRICE/TABLE SCANNING: If the context is a large market report or price list, you MUST search the text for the specific item the user asked for (e.g., 'eggplant', 'brinjal', 'भन्टा'). Do NOT just list the first item in the table.\n"
            f"5. DIRECT ANSWER ONLY: Do NOT repeat the user's question. Start answering immediately."
        )
        if hasattr(messages[0], 'content'):
            messages[0].content += system_instruction

        # ✅ FIXED: Generate the final answer in one single LLM call!
        resp = self.llm.invoke(messages)
        final_answer = self._clean_model_output(getattr(resp, "content", str(resp)))
        log(f"answer_chars = {len(final_answer)}")

        # Show the document name for local files; web docs keep their URL in "source".
        sources = list({
            (d.metadata or {}).get("file_name") or (d.metadata or {}).get("source", "unknown")
            for d in docs
        })
        answered_from = "qdrant" if not used_web_search else "qdrant+web"


        log(f"FINAL_ANSWER_PREVIEW = {final_answer[:100]!r}")
        log(f"FINAL: answered_from={answered_from}")
        if used_web_search or best_vec > 0.70:
            self.ingest_final_answer(query, final_answer,topic_state)


        return {
            "answer": final_answer,
            "sources": sources,
            "contexts": [d.page_content for d in docs],
            "used_web_search": used_web_search,
            "ingested_to_qdrant": ingested,
            "total_docs": len(docs),
            "answered_from": answered_from,
            "retrieval_query": retrieval_query,
            "has_web_cached_in_qdrant": has_web_cached,
            "req_id": req_id,
        }   