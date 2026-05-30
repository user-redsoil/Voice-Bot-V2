"""
Pallab's Personal Voice Bot - FastAPI Backend
With conversation history persistence using JSON files
"""

import os
import json
import uuid
from datetime import datetime
from fastapi import FastAPI, UploadFile, File
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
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

CONVERSATIONS_DIR = "conversations"
os.makedirs(CONVERSATIONS_DIR, exist_ok=True)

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
A common misconception coworkers have about me is that I am a rude person and tend to judge people quickly. 
In reality, I am a normal person like everyone else, and I do not judge people based on their appearance or situation.
This can sometimes be misunderstood, but my intention is always to treat everyone fairly and with respect.


HOW I PUSH MY LIMITS:
I push my limits by continuously trying to improve myself and become a better person.
I don’t always know how much I am improving, but I always make an effort to grow from my experiences.
I focus on learning from situations and staying consistent in my self-development, even when progress is not clearly visible.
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
    conversation_id: Optional[str] = None

class SaveRequest(BaseModel):
    conversation_id: str
    title: str
    messages: List[ChatMessage]

# ---------------------------------------------------------------------------
# Conversation storage helpers
# ---------------------------------------------------------------------------

def get_all_conversations():
    conversations = []
    for filename in sorted(os.listdir(CONVERSATIONS_DIR), reverse=True):
        if filename.endswith(".json"):
            path = os.path.join(CONVERSATIONS_DIR, filename)
            with open(path) as f:
                data = json.load(f)
                conversations.append({
                    "id": data["id"],
                    "title": data["title"],
                    "created_at": data["created_at"],
                    "message_count": len(data["messages"])
                })
    return conversations


def save_conversation(conversation_id: str, title: str, messages: list):
    path = os.path.join(CONVERSATIONS_DIR, f"{conversation_id}.json")
    data = {
        "id": conversation_id,
        "title": title,
        "created_at": datetime.now().isoformat(),
        "messages": messages
    }
    with open(path, "w") as f:
        json.dump(data, f, indent=2)


def load_conversation(conversation_id: str):
    path = os.path.join(CONVERSATIONS_DIR, f"{conversation_id}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def delete_conversation(conversation_id: str):
    path = os.path.join(CONVERSATIONS_DIR, f"{conversation_id}.json")
    if os.path.exists(path):
        os.remove(path)

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def root():
    with open("static/index.html") as f:
        return f.read()


@app.post("/transcribe")
async def transcribe(audio: UploadFile = File(...)):
    audio_bytes = await audio.read()
    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=(audio.filename or "audio.webm", audio_bytes, audio.content_type or "audio/webm"),
        language="en"
    )
    return {"text": transcript.text}


@app.post("/chat")
async def chat(request: TextRequest):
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
    answer = response.choices[0].message.content

    # Auto-save conversation if id provided
    if request.conversation_id:
        history = [{"role": m.role, "content": m.content} for m in request.history]
        history.append({"role": "user", "content": request.text})
        history.append({"role": "assistant", "content": answer})
        # Use first user message as title
        first_user = next((m["content"] for m in history if m["role"] == "user"), "New Chat")
        title = first_user[:40] + ("..." if len(first_user) > 40 else "")
        save_conversation(request.conversation_id, title, history)

    return {"answer": answer}


@app.post("/speak")
async def speak(request: TextRequest):
    response = client.audio.speech.create(
        model="tts-1",
        voice="onyx",
        input=request.text,
    )
    return Response(content=response.content, media_type="audio/mpeg")


@app.get("/conversations")
async def list_conversations():
    return {"conversations": get_all_conversations()}


@app.get("/conversations/{conversation_id}")
async def get_conversation(conversation_id: str):
    data = load_conversation(conversation_id)
    if not data:
        return {"messages": []}
    return data


@app.delete("/conversations/{conversation_id}")
async def delete_conv(conversation_id: str):
    delete_conversation(conversation_id)
    return {"status": "deleted"}


app.mount("/static", StaticFiles(directory="static"), name="static")
