# -*- coding: utf-8 -*-
"""AgentHub RAG 推理服务（本地模型 sidecar）

提供两个接口：
- POST /embed  {texts: [str]}            -> {vectors: [[float]], dim: int}
- POST /rerank {query: str, documents: [str]} -> {scores: [float]}
模型：Qwen3-Embedding-0.6B（embedding）、bge-reranker-base（rerank），CPU 推理。

启动：uvicorn main:app --host 127.0.0.1 --port 8009
"""
import os
from contextlib import asynccontextmanager

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.disable_progress_bar()
torch.set_num_threads(4)

EMB_PATH = os.environ.get("EMB_MODEL_PATH", r"E:\models\Qwen3-Embedding-0.6B")
RERANK_PATH = os.environ.get("RERANK_MODEL_PATH", r"E:\models\bge-reranker-base")

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["tok"] = AutoTokenizer.from_pretrained(EMB_PATH, trust_remote_code=True, padding_side="left")
    state["model"] = AutoModel.from_pretrained(EMB_PATH, trust_remote_code=True).eval()
    state["dim"] = state["model"].config.hidden_size
    state["rtok"] = AutoTokenizer.from_pretrained(RERANK_PATH, trust_remote_code=True)
    state["rmodel"] = AutoModelForSequenceClassification.from_pretrained(RERANK_PATH, trust_remote_code=True).eval()
    yield
    state.clear()


app = FastAPI(title="AgentHub RAG Service", lifespan=lifespan)


class EmbedRequest(BaseModel):
    texts: list[str]


class EmbedResponse(BaseModel):
    vectors: list[list[float]]
    dim: int


class RerankRequest(BaseModel):
    query: str
    documents: list[str]


class RerankResponse(BaseModel):
    scores: list[float]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "embedding": "Qwen3-Embedding-0.6B",
        "dim": state.get("dim"),
        "reranker": "bge-reranker-base",
    }


@app.post("/embed", response_model=EmbedResponse)
def embed(req: EmbedRequest):
    if not req.texts:
        return EmbedResponse(vectors=[], dim=state["dim"])
    with torch.no_grad():
        inputs = state["tok"](req.texts, padding=True, truncation=True, max_length=1024, return_tensors="pt")
        out = state["model"](**inputs)
        # Qwen3-Embedding 使用最后一个 token 的隐层（左 padding）
        vecs = torch.nn.functional.normalize(out.last_hidden_state[:, -1], p=2, dim=1)
    return EmbedResponse(vectors=vecs.tolist(), dim=state["dim"])


@app.post("/rerank", response_model=RerankResponse)
def rerank(req: RerankRequest):
    if not req.documents:
        return RerankResponse(scores=[])
    scores: list[float] = []
    with torch.no_grad():
        for i in range(0, len(req.documents), 8):
            batch = req.documents[i:i + 8]
            inputs = state["rtok"]([req.query] * len(batch), batch, padding=True,
                                   truncation=True, max_length=512, return_tensors="pt")
            logits = state["rmodel"](**inputs).logits.view(-1)
            scores.extend(torch.sigmoid(logits).tolist())
    return RerankResponse(scores=scores)
