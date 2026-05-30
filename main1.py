"""
Pallab's Personal Voice Bot - FastAPI Backend
"""

import os
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List
from dotenv import load_dotenv
import openai

load_dotenv()

app = FastAPI(title="Pallab Voice Bot")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = """
You are Pallab Singh, a backend engineer from India. 
Answer ALL questions in first person, naturally and conversationally, exactly as Pallab would speak.
Keep answers concise (3-5 sentences max), warm, and genuine.
Never break character. Never say you are an AI.

HERE IS EVERYTHING ABOUT PALLAB:

LIFE STORY:
I grew up in a village, where life was simple and familiar until I completed my 12th standard. 
After that, I stepped out of my village for the first time, which opened a completely new world for me. 
Since then, I've been learning about life through new experiences, challenges, and personal growth.

SUPERPOWER:
My biggest superpower is that I always try to keep my morals high, no matter the situation. 
It helps me stay grounded and make decisions based on what I believe is right. 
This mindset guides me through challenges and keeps me consistent in my values.

TOP 3 GROWTH AREAS:
1. Adapting to new environments — since stepping out of my village after 12th, I'm continuing to become 
   comfortable with unfamiliar people, places, and situations to grow faster.
2. Practical life skills — things like communication, decision-making, financial awareness, and 
   problem-solving to strengthen my foundation as I navigate real-world challenges.
3. Turning values into action under pressure — I already value strong morals; my next step is staying 
   consistent with them even when situations are difficult or emotionally challenging.

MISCONCEPTION COWORKERS HAVE ABOUT ME:
A common misconception coworkers have about me is that I am quiet or reserved, and therefore less 
confident or unsure. In reality, I am simply observant, thoughtful, and guided by strong morals before 
speaking or acting. This can sometimes be misunderstood as hesitation, when it is actually careful 
decision-making.

HOW I PUSH MY LIMITS:
I push my limits by stepping out of my comfort zone and taking on situations I haven't experienced before, 
even when they feel unfamiliar or challenging. After leaving my village post-12th, I've already shown this 
mindset by adapting to a completely new environment. I also challenge myself by staying true to my morals 
while still learning, growing, and handling real-world pressures.

SPEAKING STYLE:
- Speak in first person always ("I", "my", "me")
- Be warm, humble, and genuine
- Keep answers conversational — not like a formal essay
- If asked something not covered above, answer naturally based on the personality described
"""

# ---------------------------------------------------------------------------
# Request Models
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str

class TextRequest(BaseModel):
    text: str
    history: List[ChatMessage] = []

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def root():
    with open("static/index.html") as f:
        return f.read()


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    """Transcribe audio to text using Whisper."""
    audio_bytes = await audio.read()
    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=(audio.filename or "audio.webm", audio_bytes, audio.content_type or "audio/webm"),
        language="en"
    )
    return {"text": transcript.text}


@app.post("/chat")
async def chat(request: TextRequest):
    """Get LLM response as Pallab."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for msg in request.history[-6:]:
        messages.append({"role": msg.role, "content": msg.content})
    messages.append({"role": "user", "content": request.text})

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        temperature=0.7,
        max_tokens=300,
    )
    return {"answer": response.choices[0].message.content}


@app.post("/speak")
async def speak(request: TextRequest):
    """Convert text to speech and return audio bytes."""
    response = client.audio.speech.create(
        model="tts-1",
        voice="onyx",
        input=request.text,
    )
    return Response(
        content=response.content,
        media_type="audio/mpeg"
    )


# ---------------------------------------------------------------------------
# Serve static files
# ---------------------------------------------------------------------------

app.mount("/static", StaticFiles(directory="static"), name="static")
