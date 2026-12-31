from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.agent import run_agent
from app.config import DATA_DIR
from app.rag import RAGIndex

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["index"] = RAGIndex.build(DATA_DIR)   # built once at startup
    yield
    state.clear()


app = FastAPI(title="RAG Agent Assistant", lifespan=lifespan)


class QueryRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


class ToolCall(BaseModel):
    tool: str
    arguments: str
    result: str


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    tool_calls: list[ToolCall]


@app.post("/ask", response_model=QueryResponse)
def ask(request: QueryRequest):
    try:
        return run_agent(request.question.strip(), state["index"])
    except RuntimeError as e:           # e.g. missing API key
        raise HTTPException(status_code=503, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok", "chunks_indexed": len(state["index"]) if "index" in state else 0}
