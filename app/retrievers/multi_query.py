from langchain_core.prompts import ChatPromptTemplate
import json
import re
HINDI_WORDS = re.compile(r"(क्या|कौन|कैसे|है|हैं|में|का|की|को|से)")

class MultiQueryExpander:
    def __init__(self,llm,):
        self.llm = llm
        self.prompt = ChatPromptTemplate.from_messages([
           ("system",
             "You are an expert agricultural search query optimizer for Nepal.\n"
             "Your task is to convert user input (Roman Nepali, English, or Devanagari) "
             "into two optimized keyword search queries.\n\n"
             "RULES:\n"
             "1. Extract only the most important agricultural keywords (3–6 words).\n"
             "2. Remove conversational filler words.\n"
             "3. english_query must contain dense English agricultural keywords.\n"
             "4. nepali_query must contain correct Devanagari Nepali agricultural terms.\n"
             "5. Convert Roman Nepali into proper Nepali script when needed.\n"
             "6. DO NOT use Hindi.\n"
             "7. NO sentences. Only keywords.\n\n"
            "EXAMPLE:\n"
             # 🚨 FIX: Doubled the curly braces in the example
             "Output: {{\"english_query\": \"tomato yellow leaves medicine fungicide\", \"nepali_query\": \"गोलभेडा पहेँलो पात औषधि ढुसीनाशक\"}}\n\n"
             "Return JSON exactly in this format:\n"
             # 🚨 FIX: Doubled the curly braces in the JSON format instruction
             '{{"english_query": "...", "nepali_query": "..."}}\n'
             "Do NOT wrap the output in markdown blocks like ```json."
             ),
            ("human", "{query}")
        ])
    @staticmethod
    def _is_bad_line(s: str) -> bool:
        if not s: return True
        if len(s) > 200: return True
        if HINDI_WORDS.search(s): return True
        return False
        
    def expand(self, query):
        '''
        Returns a dictionary with 'english_query' and 'nepali_query'.
        '''
        if not query or not query.strip():
             return {"english_query": "", "nepali_query": ""}

        out = None  # Prevent NameError if LLM invocation fails
        try:
            response = self.llm.invoke(
                self.prompt.format_messages(query=query)
            )
            out = (response.content or "").strip()
            #clean up markdown code blocks if the llm accidently  adds them
            out = out.replace("```json", "").replace("```", "").strip()
            
            if not out:
                 return {"english_query": query, "nepali_query": query}

            #Parse the json string int a python dict
            parsed_json = json.loads(out)
            #Extract the string(with safty fallback)
            eng = parsed_json.get('english_query', "").strip()
            nep = parsed_json.get("nepali_query","").strip()
            # BUG FIX 3: Safety fallback if the LLM returned empty strings inside the JSON
            if not eng: eng = query
            if not nep: nep = query

            return {"english_query": eng, "nepali_query":nep}
        except Exception as e :
            #If llm hallucinates and fails to return JSON, catch the error and 
            # safely return the original query for both
            print(f"Query Expansion ERROR: {e} | Raw Output: {out!r}")
            return {"english_query": query, "nepali_query": query}
        
            
        