#!/usr/bin/env python3
"""
SigLIP Embedding-Based Image Classifier — FastAPI Server

Precomputes text embeddings for all candidate labels at startup, then exposes
REST endpoints for single and batch image classification.

Endpoints:
    POST /classify          — Classify a single image (base64 JSON or multipart)
    POST /classify/batch    — Classify multiple images in one request
    GET  /health            — Health check
    GET  /labels            — List loaded candidate labels

Usage:
    python classifier_server.py [--labels LABELS_JSON] [--top-k 5] [--host 0.0.0.0] [--port 8000]
"""

import argparse
import base64
import json
import sys
import time
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path

import torch
import torch.nn.functional as F
import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from PIL import Image
from pydantic import BaseModel
from transformers import AutoModel, AutoProcessor

MODEL_ID = "google/siglip2-so400m-patch14-384"

# Global state populated at startup
_state: dict = {}


class ClassifyBase64Request(BaseModel):
    """Request body for base64-encoded image classification."""
    image: str  # base64-encoded image data
    top_k: int | None = None


class BatchBase64Request(BaseModel):
    """Request body for batch base64-encoded image classification."""
    images: list[str]  # list of base64-encoded image data
    top_k: int | None = None


class LabelScore(BaseModel):
    label: str
    score: float


class ClassifyResponse(BaseModel):
    labels: list[LabelScore]
    inference_time_ms: float


class BatchClassifyResponse(BaseModel):
    results: list[ClassifyResponse]
    total_inference_time_ms: float


def load_candidate_labels(labels_path: str) -> list[str]:
    """Load candidate labels from JSON file."""
    with open(labels_path, "r", encoding="utf-8") as f:
        labels = json.load(f)
    if not isinstance(labels, list):
        raise ValueError("candidate_labels.json must contain a JSON array of strings")
    return labels


def precompute_text_embeddings(
    model, processor, labels: list[str], batch_size: int, device: torch.device
) -> torch.Tensor:
    """Encode all candidate labels into normalized text embeddings."""
    all_embeddings = []
    total = len(labels)

    for i in range(0, total, batch_size):
        batch_labels = labels[i:i + batch_size]
        inputs = processor(text=batch_labels, padding="max_length", return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            text_outputs = model.get_text_features(**inputs)
            if not isinstance(text_outputs, torch.Tensor):
                text_outputs = text_outputs.pooler_output

        text_outputs = F.normalize(text_outputs, p=2, dim=-1)
        all_embeddings.append(text_outputs.cpu())
        print(f"\r  Encoding labels: {min(i + batch_size, total)}/{total}", end="", flush=True)

    print()
    return torch.cat(all_embeddings, dim=0)


def classify_image(image: Image.Image, top_k: int) -> ClassifyResponse:
    """Classify a single PIL image against precomputed text embeddings."""
    model = _state["model"]
    processor = _state["processor"]
    text_embeddings = _state["text_embeddings"]
    labels = _state["labels"]
    device = _state["device"]

    inputs = processor(images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    t0 = time.time()
    with torch.no_grad():
        image_embedding = model.get_image_features(**inputs)
        if not isinstance(image_embedding, torch.Tensor):
            image_embedding = image_embedding.pooler_output

    image_embedding = F.normalize(image_embedding, p=2, dim=-1)
    similarities = (image_embedding.cpu() @ text_embeddings.T).squeeze(0)

    top_values, top_indices = similarities.topk(min(top_k, len(labels)))
    dt = (time.time() - t0) * 1000

    result_labels = [
        LabelScore(label=labels[idx.item()], score=round(score.item(), 4))
        for idx, score in zip(top_indices, top_values)
    ]
    return ClassifyResponse(labels=result_labels, inference_time_ms=round(dt, 2))


def decode_base64_image(data: str) -> Image.Image:
    """Decode a base64 string to a PIL Image."""
    # Strip optional data URI prefix
    if "," in data and data.startswith("data:"):
        data = data.split(",", 1)[1]
    try:
        raw = base64.b64decode(data)
        return Image.open(BytesIO(raw)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image data: {e}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and precompute embeddings at startup."""
    args = _state.get("args")
    labels_path = args.labels if args else "candidate_labels.json"
    default_top_k = args.top_k if args else 5
    text_batch_size = args.text_batch_size if args else 128

    print(f"Loading candidate labels from {labels_path}...")
    labels = load_candidate_labels(labels_path)
    print(f"  Loaded {len(labels)} labels")

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")
    print(f"Loading model: {MODEL_ID}...")
    model = AutoModel.from_pretrained(MODEL_ID).to(device)
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model.eval()
    print("Model loaded.")

    print(f"Precomputing text embeddings for {len(labels)} labels...")
    t0 = time.time()
    text_embeddings = precompute_text_embeddings(model, processor, labels, text_batch_size, device)
    print(f"  Done in {time.time() - t0:.1f}s — shape: {text_embeddings.shape}")

    _state.update({
        "model": model,
        "processor": processor,
        "labels": labels,
        "text_embeddings": text_embeddings,
        "device": device,
        "default_top_k": default_top_k,
    })

    print(f"\nServer ready. Default top_k={default_top_k}")
    yield
    # Cleanup
    _state.clear()


app = FastAPI(
    title="SigLIP Image Classifier",
    description="Classify images using SigLIP2 embeddings with cosine similarity",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    """Health check endpoint."""
    ready = "model" in _state
    return {"status": "ready" if ready else "loading", "model": MODEL_ID}


@app.get("/labels")
async def get_labels():
    """Return the list of candidate labels."""
    return {"count": len(_state["labels"]), "labels": _state["labels"]}


@app.post("/classify", response_model=ClassifyResponse)
async def classify_single(
    # Multipart form data
    file: UploadFile | None = File(None),
    top_k: int | None = Form(None),
    # OR base64 JSON body — handled below
):
    """
    Classify a single image.

    Accepts either:
      - Multipart form data with field `file` (image file)
      - JSON body with `{"image": "<base64>", "top_k": 5}`
    """
    effective_top_k = top_k or _state["default_top_k"]

    if file is not None:
        # Multipart upload
        contents = await file.read()
        try:
            image = Image.open(BytesIO(contents)).convert("RGB")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Cannot read image file: {e}")
    else:
        raise HTTPException(
            status_code=400,
            detail="No image provided. Use multipart 'file' field or POST to /classify/base64 with JSON body."
        )

    return classify_image(image, effective_top_k)


@app.post("/classify/base64", response_model=ClassifyResponse)
async def classify_base64(request: ClassifyBase64Request):
    """Classify a single image provided as base64-encoded string in JSON body."""
    effective_top_k = request.top_k or _state["default_top_k"]
    image = decode_base64_image(request.image)
    return classify_image(image, effective_top_k)


@app.post("/classify/batch", response_model=BatchClassifyResponse)
async def classify_batch_multipart(
    files: list[UploadFile] = File(...),
    top_k: int | None = Form(None),
):
    """
    Classify multiple images in one request via multipart form data.
    Upload multiple files with field name `files`.
    """
    effective_top_k = top_k or _state["default_top_k"]
    results = []
    t0 = time.time()

    for f in files:
        contents = await f.read()
        try:
            image = Image.open(BytesIO(contents)).convert("RGB")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Cannot read image '{f.filename}': {e}")
        results.append(classify_image(image, effective_top_k))

    total_ms = (time.time() - t0) * 1000
    return BatchClassifyResponse(results=results, total_inference_time_ms=round(total_ms, 2))


@app.post("/classify/batch/base64", response_model=BatchClassifyResponse)
async def classify_batch_base64(request: BatchBase64Request):
    """
    Classify multiple images in one request via base64-encoded JSON array.
    """
    effective_top_k = request.top_k or _state["default_top_k"]
    results = []
    t0 = time.time()

    for img_data in request.images:
        image = decode_base64_image(img_data)
        results.append(classify_image(image, effective_top_k))

    total_ms = (time.time() - t0) * 1000
    return BatchClassifyResponse(results=results, total_inference_time_ms=round(total_ms, 2))


def main():
    parser = argparse.ArgumentParser(description="SigLIP Image Classifier Server")
    parser.add_argument("--labels", default="candidate_labels.json", help="Path to candidate labels JSON")
    parser.add_argument("--top-k", type=int, default=5, help="Default number of top labels (default: 5)")
    parser.add_argument("--text-batch-size", type=int, default=128, help="Batch size for text embedding")
    parser.add_argument("--host", default="0.0.0.0", help="Server host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Server port (default: 8000)")
    parser.add_argument("--workers", type=int, default=1, help="Number of workers (default: 1)")
    args = parser.parse_args()

    _state["args"] = args

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        workers=args.workers,
        log_level="info",
    )


if __name__ == "__main__":
    main()
