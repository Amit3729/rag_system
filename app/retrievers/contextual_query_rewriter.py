from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

class ContextualQueryRewriter:
    def __init__(self, llm):
        self.llm = llm
        
        self.prompt = ChatPromptTemplate.from_messages([
           ("system",
     "Rewrite the latest user message into a concise, standalone **ENGLISH** search query for retrieval.\n"
     "Rules:\n"
     "• Output ONLY the rewritten query (no explanation, no quotes, no prefix)\n"
     "• One single line, max 20-25 words\n"
     "• **ALWAYS translate Roman Nepali or Devanagari inputs into clear, specific ENGLISH.**\n"  # <--- CRITICAL CHANGE
     "• Use conversation history to resolve pronouns (it/this/that/yo/tyo/tesko etc.)\n"
     "• **Example:** If input is 'dhan kheti kasari garne', output 'How to do Rice farming' or 'Rice cultivation methods'.\n"
     "• **Example:** If input is 'tyo rog ko dabai', output 'Medicine for    Rice Blast disease' (resolving 'that' from history).\n"
     "• Keep specific technical names (DAP, NPK, Urea, Carbendazim) unchanged, but use English context.\n"
     "• If the message is already clear English, refine it for better search.\n"
     "• DO NOT add new facts, locations, or dates that are not in the history.\n"),
    
    ("human",
     "Topic state (may help resolve follow-ups):\n{topic}\n\n"
     "Conversation history:\n{history}\n\n"
     "Latest user message: {query}\n\n"
     "Rewritten ENGLISH search query:"  # <--- Explicit instruction
    ),
        ])

        # Very helpful  
        self.chain = self.prompt | self.llm | StrOutputParser()

    def rewrite(self, query: str, history: str, topic:str) -> str:
        if not query:
            return ""
            
        if not history or history.strip().lower() in {"", "no previous messages", "no history", "no context", "redis not connected"}:
            return query.strip()

        try:
            rewritten = self.chain.invoke({"history": history.strip(), "query": query.strip(), "topic":(topic or "".strip())})
            cleaned = rewritten.strip()
            # Last line of defense
            if "\n" in cleaned:
                cleaned = cleaned.split("\n")[-1].strip()
            if len(cleaned.split()) > 35:  # still way too long
                return query.strip()
            return cleaned or query.strip()
        except Exception:
            return query.strip()