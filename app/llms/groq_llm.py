from langchain_groq import ChatGroq
from app.core.config import settings


def get_fast_llm():
    return ChatGroq(
        api_key = settings.GROQ_API_KEY,
        model= settings.GROQ_FAST_MODEL,
        temperature= 0.2,
        model_kwargs={
            "frequency_penalty" : 0.6, #penaltize repeating the same word
            "presence_penalty": 0.4 #Encourage talking about new topics
        }
    )
# #FOR RAGAS
# def get_fast_llm():
#     return ChatGroq(
#         api_key=settings.GROQ_API_KEY,
#         model=settings.GROQ_FAST_MODEL, # keeping your 70B versatile model
#         temperature=0.0,  # 0.0 means ZERO creativity, strictly follow instructions
#         max_tokens=8000,
#         model_kwargs={
#             "response_format": {"type": "json_object"} # Force Groq API to only return valid JSON
#         }
#     )

def get_reasoning_llm():
    return ChatGroq(
        api_key= settings.GROQ_API_KEY,
        model= settings.GROQ_REASONING_MODEL,   
        temperature= 0.1
    )