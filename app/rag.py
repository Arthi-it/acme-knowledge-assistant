from openai import OpenAI
import os
from .retriever import search
from dotenv import load_dotenv

load_dotenv()

# Use Groq via OpenAI-compatible client
client = OpenAI(
    api_key=os.environ.get("GROQ_API_KEY"),
    base_url="https://api.groq.com/openai/v1",
)

def answer(q, filters=None, mode="qa"):
    docs, count = search(q, filters)

    if not docs:
        return {
            "answer": "I don't know",
            "citations": [],
            "count": 0
        }

    context = "\n".join([d["chunk"] for d in docs])

    # 🔥 Prompt handling
    if mode == "summary":
        prompt = f"""You are summarizing documents about Acme Co.

Provide a concise summary of the following context in 2-3 sentences.

---
CONTEXT:
{context}

---
SUMMARY:"""

    elif mode == "compare":
        prompt = f"""You are analyzing trends in Acme Co. data.

Based ONLY on the provided context, compare trends or changes.
Highlight key differences or patterns if present.
If insufficient data for comparison, say so clearly.

---
CONTEXT:
{context}

---
QUESTION: {q}

ANALYSIS:"""

    else:
        prompt = f"""You are a helpful RAG assistant for Acme Co. 

Your task:
1. Answer the question using ONLY the provided context
2. Extract and summarize the relevant information available
3. Even if the context is incomplete, provide what information IS available
4. Only say "I don't know" if the context contains absolutely no relevant information

---
CONTEXT:
{context}

---
QUESTION: {q}

ANSWER:"""

    # 🔥 Groq LLM call
    res = client.chat.completions.create(
        model="llama-3.1-8b-instant",   # ✅ Groq model
        messages=[
            {"role": "system", "content": "You are a helpful RAG assistant. Extract and summarize information from the context provided. Be informative and use all available data."},
            {"role": "user", "content": prompt}
        ],
        temperature=0.7   # 🔥 More flexible: prioritizes helpful answers
    )

    return {
        "answer": res.choices[0].message.content,
        "citations": [d["id"] for d in docs],
        "retrieved_count": count
    }