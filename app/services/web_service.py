import logging
import asyncio
from typing import List
from langchain_core.documents import Document
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse
import re
from datetime import datetime


logger = logging.getLogger(__name__)

# --- Strong guards ---
BANNED_DOMAINS = {
    "health.com", "webmd.com", "mayoclinic.org", "nhs.uk", "clevelandclinic.org",
    "medlineplus.gov", "medicalnewstoday.com", "drugs.com","facebook.com", "twitter.com", "instagram.com", "amazon.com", "daraz.com.np"
}

# Human-health / non-agri signals
NON_AGRI_HINTS = re.compile(
    r"\b(toenail|skin|patient|doctor|hospital|symptom|capsule|tablet|dose for humans|"
    r"itraconazole|terbinafine|fluconazole|clotrimazole|oral medication)|"
    r"\b(toenail|skin|patient|doctor|lyrics|song|music|video|chords|mp3)\b", # Added lyrics keywords
    re.I
)

AGRI_HINTS = re.compile(
    r"\b(crop|plant|leaf|stem|root|blight|mildew|rot|fungicide|pesticide|insect|pest|IPM|Kheti|"
    r"fertilizer|urea|dap|npk|nursery|transplant|yield|soil|farm| खेती|कृषि|बाली|धान|मकै|तरकारी|रोग|किरा|मल|ढुसी|फफूँदी)\b",
    re.I
)

TRUSTED_AGRI_DOMAINS = {
    "wikipedia.org", "researchgate.net", "fao.org", "plantwise.org", 
    "sciencedirect.com", "edu.np", "gov.np", 
    "plantix.net", "pestsdiseases.com",
}

INTENT_RULES = [
    ("fertilizer", re.compile(r"\b(fertilizer|urea|dap|npk|manure|compost|मल|खाद|युरिया|डीएपी)\b", re.I)),
    ("pest",       re.compile(r"\b(pest|insect|aphid|mite|borer|किरा|कीरा)\b", re.I)),
    ("disease",    re.compile(r"\b(disease|fungus|blight|rot|mildew|रोग|ढुसी|फफूँदी)\b", re.I)),
    ("irrigation", re.compile(r"\b(irrigation|water|पानी|सिंचाइ)\b", re.I)),
]

def infer_intent(text:str):
    t = text or ""
    for name, rx  in INTENT_RULES:
        if rx.search(t):
            return name
    return "general"
    
def domain_of(url:str):
    try:
        host = urlparse(url).netloc.lower()
        host = host.replace("www.", "")
        return host
    except Exception:
        return ""
    

class WebScrapingService:
    def __init__(self, max_results: int = 3,timeout:int = 12):
        self.max_results = max_results
        self.timeout = timeout
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        }

    def _is_allowed_result(self, url:str, title:str, snippet:str, query:str, intent:str='agri')->bool:
        dom = domain_of(url)
        # New Rule: If it's a known scientific/gov source, let it through!
        if any(trusted in dom for trusted in TRUSTED_AGRI_DOMAINS):
            return True
        if dom in BANNED_DOMAINS:
            return False
        blob = f"{title} {snippet} {query}".strip()

        #if strongly look like human health->reject
        if NON_AGRI_HINTS.search(blob):
            return False
        
        #allow general Info
        if intent == 'general':
            return True
        #Require agriculture hints 
        
        if not AGRI_HINTS.search(blob):
            return False
        return True
    
    def _scrape_text(self, url:str)->str:
        r = requests.get(url, headers=self.headers, timeout=self.timeout)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")

    #remove scripts/styles
        for tag in soup(["script", "style","noscript","nav","footer","header"]):
            tag.decompose()
        #Table formating fix for prices
        for cell in soup.find_all(['td','th']):
            cell.insert_after(" | ")
        for row in soup.find_all('tr'):
            row.insert_after("\n")


        text = " ".join(soup.get_text(" ").split())
        return text

    
    async def search_and_scrape(self, query: str, lang: str = "en", intent:str ="agri") -> List[Document]:
        logger.info(f"Web search for '{query}' (language={lang},intent={intent})")
        
        try:
            from ddgs import DDGS
            
            region = 'np-np' if lang == 'ne' else 'wt-wt'
            
            with DDGS() as ddgs:
                search_results = list(ddgs.text(
                    query=query,
                    region=region,
                    safesearch='moderate',
                    max_results=self.max_results
                ))
            
            if not search_results:
                logger.warning("No search results found")
                return []
            
            logger.info(f"Found {len(search_results)} search results")
            
            docs : list[Document] = []
            for result in search_results:
                    url = result.get('href') or result.get('link', '') or ""
                    title = result.get('title', '') or ""
                    snippet = result.get('body', '') or ""
                    
                    if not url:
                        continue

                    if not self._is_allowed_result(url, title, snippet, query, intent=intent):
                        logger.info(f"Skip non-agri or baneed {url}")
                        continue
                    try:
                        text = self._scrape_text(url)


                        #only check the body content for agri-keywords if intent is not general
                        if intent != 'general':
                            if NON_AGRI_HINTS.search(text[:2500]) and not AGRI_HINTS.search(text[:2500]):
                                logger.info(f"SKIP non- agri page content: {url}")
                                continue
                        #shorten content(avoid token explosion)
                        content = text[:6000]

                        docs.append(Document(
                            page_content=content,
                            metadata ={
                                "source" : "web" ,
                                "url" : url ,
                                "title" : title,
                                "snippet": snippet,
                                "language" : lang,
                                "doc_type" : "web_scraped",
                                "domain": "agri",
                                "intent": infer_intent(f"{query}' {title}, {snippet}"),
                                "scraped_date": datetime.utcnow().isoformat(),
                                "query": query,
                                "search_engine" : "duckduckgo",
                                "file_type": ".html"
                            }
                        ))
                    except Exception as e:
                        logger.warning(f"Failed to scrape {url}: {e}")
                    

                    
                
            
            logger.info(f"Successfully scraped {len(docs)} documents")
            return docs
            
        except ImportError:
            logger.error("'ddgs' package not installed. Run: pip install ddgs")
            return []
        except Exception as e:
            logger.error(f"Web search failed: {e}", exc_info=True)
            return []
    
    