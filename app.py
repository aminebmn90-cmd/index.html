import os
import asyncio

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from huggingface_hub import InferenceClient

app = FastAPI(title="Amin AI Studio")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace with your frontend URL when known
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

class VideoRequest(BaseModel):
    prompt: str = Field(min_length=5, max_length=4000)

@app.get("/")
def home():
    return {"status": "Amin AI Studio server is running"}

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/generate")
async def generate(data: VideoRequest):
    token = os.getenv("HF_TOKEN")
    if not token:
        raise HTTPException(status_code=500, detail="HF_TOKEN is missing")

    try:
        client = InferenceClient(provider="auto", api_key=token)
        video = await asyncio.to_thread(
            client.text_to_video,
            data.prompt,
            model="Wan-AI/Wan2.2-TI2V-5B",
        )
        return Response(content=video, media_type="video/mp4")
    except Exception as exc:
        print("Generation error:", repr(exc))
        raise HTTPException(
            status_code=502,
            detail="Video generation failed. Check model access and available credits.",
        )
