from fastapi import FastAPI
from pydantic import BaseModel
from .rag import answer
from datetime import datetime

app = FastAPI()

class Query(BaseModel):
    question: str
    source: str | None = None
    sentiment: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    mode: str = "qa"


def safe_date(date_str):
    try:
        return datetime.fromisoformat(date_str)
    except:
        return None


@app.post("/ask")
def ask(q: Query):
    filters = {}

    if q.source:
        filters["source"] = q.source

    if q.sentiment:
        filters["sentiment"] = q.sentiment

    if q.start_date:
        dt = safe_date(q.start_date)
        if dt:
            filters["start_date"] = dt

    if q.end_date:
        dt = safe_date(q.end_date)
        if dt:
            filters["end_date"] = dt

    return answer(q.question, filters, q.mode)