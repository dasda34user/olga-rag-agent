"""OLGA — FastAPI 接口"""
import os, logging

logging.basicConfig(level=logging.WARNING)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from fastapi import FastAPI
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

from langgraph_router import run_graph
from routing_classifier import classify_mode_and_tool

app = FastAPI(title="OLGA — RAG Agent API", version="1.0")
graph = run_graph()


class Question(BaseModel):
    prompt: str = Field(description="用户问题")
    mode: str = Field(default="work", description="人格模式: work / play")


class Response(BaseModel):
    route: str = Field(description="路由决策: chat / rag / web")
    mode: str = Field(description="人格模式")
    answer: str = Field(description="Agent 回复")


@app.post("/ask", response_model=Response)
def ask_agent(q: Question):
    route_info = classify_mode_and_tool(q.prompt)
    state = {"prompt": q.prompt, "mode": q.mode}
    result = graph.invoke(state)
    answer = result.get("result", str(result))
    return Response(
        route=route_info.get("tool", "chat"),
        mode=route_info.get("mode", q.mode),
        answer=str(answer),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8002)
