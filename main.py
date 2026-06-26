from fastapi import FastAPI, UploadFile, File, Form, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
import azure.cognitiveservices.speech as speechsdk
import subprocess
import os
import json
import time
import logging
import threading
import uuid
from dotenv import load_dotenv
from groq import Groq
from groq import AuthenticationError as GroqAuthenticationError
from pydantic import BaseModel
from typing import Optional

# ==============================
# CONFIGURATION
# ===============================
load_dotenv()

SPEECH_KEY = (os.getenv("SPEECH_KEY") or "").strip()
SPEECH_REGION = (os.getenv("SPEECH_REGION") or "").strip()
GROQ_API_KEY = (os.getenv("GROQ_API_KEY") or "").strip()
GROQ_MODEL = (os.getenv("GROQ_MODEL") or "llama-3.1-8b-instant").strip()

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

# API lesson videos (same folder the .NET API uses) — avoids re-uploading large MP4s
_DEFAULT_API_WWWROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "Elearning.API", "Elearning.API", "wwwroot")
)
API_WWWROOT = (os.getenv("API_WWWROOT") or _DEFAULT_API_WWWROOT).strip()

# Long-running video jobs (transcription can take 10+ minutes)
_video_jobs: dict = {}
_jobs_lock = threading.Lock()
JOBS_DIR = os.path.join(os.path.dirname(__file__), "video_jobs")
os.makedirs(JOBS_DIR, exist_ok=True)


def _job_file(job_id: str) -> str:
    return os.path.join(JOBS_DIR, f"{job_id}.json")


def _persist_job(job_id: str, data: dict) -> None:
    with _jobs_lock:
        _video_jobs[job_id] = data
    with open(_job_file(job_id), "w", encoding="utf-8") as f:
        json.dump(data, f)


def _load_job(job_id: str) -> dict | None:
    with _jobs_lock:
        if job_id in _video_jobs:
            return _video_jobs[job_id]
    path = _job_file(job_id)
    if not os.path.isfile(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        with _jobs_lock:
            _video_jobs[job_id] = data
        return data
    except Exception:
        return None


def _find_active_job_for_path(relative_path: str) -> str | None:
    rel = relative_path.replace("\\", "/").strip().lstrip("/")
    for name in os.listdir(JOBS_DIR):
        if not name.endswith(".json"):
            continue
        try:
            with open(os.path.join(JOBS_DIR, name), encoding="utf-8") as f:
                data = json.load(f)
            if data.get("relative_path") == rel and data.get("status") == "processing":
                return name[:-5]
        except Exception:
            continue
    return None

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:4200", 
        "http://127.0.0.1:4200", 
        "https://localhost:4200", 
        "https://127.0.0.1:4200", 
        "http://localhost:3000",
        "https://learnloopweb.runasp.net",
        "http://learnloopweb.runasp.net"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

groq_client: Groq | None = None
groq_status: str = "missing_key"


def _check_groq_api_key() -> str:
    """Verify Groq credentials at startup. Returns status: ok | missing_key | invalid_key | error."""
    if not GROQ_API_KEY or GROQ_API_KEY.startswith("your_"):
        return "missing_key"
    try:
        client = Groq(api_key=GROQ_API_KEY)
        client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[{"role": "user", "content": "ping"}],
            max_tokens=3,
        )
        return "ok"
    except GroqAuthenticationError:
        return "invalid_key"
    except Exception as e:
        logger.error(f"Groq startup check failed: {e}")
        return "error"


# Initialize Groq client
try:
    if GROQ_API_KEY:
        groq_client = Groq(api_key=GROQ_API_KEY)
        groq_status = _check_groq_api_key()
        if groq_status == "ok":
            logger.info("Groq API key verified successfully")
        elif groq_status == "invalid_key":
            logger.error(
                "Groq API key is INVALID (401). Create a new key at "
                "https://console.groq.com/keys and update GROQ_API_KEY in Elearning.AiModels/.env"
            )
        else:
            logger.warning("Groq client created but startup check returned: %s", groq_status)
    else:
        logger.error("GROQ_API_KEY is not set in .env")
except Exception as e:
    logger.error(f"Failed to initialize Groq client: {e}")
    groq_client = None
    groq_status = "error"

# ===============================
# HELPER FUNCTIONS
# ===============================
def detect_language(text):
    """Roughly detect dominant language based on character count."""
    arabic_count = sum(1 for char in text if '\u0600' <= char <= '\u06FF')
    total_count = len(text)
    return "ar" if arabic_count / total_count > 0.5 else "en"

def extract_audio(video_path, audio_path, sample_rate=16000):
    """Extract audio from video (WAV mono) using ffmpeg."""
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-acodec", "pcm_s16le",
        "-ar", str(sample_rate), "-ac", "1", audio_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    if result.returncode != 0:
        logger.error(f"ffmpeg audio extraction failed: {result.stderr.decode('utf-8', errors='replace')[:500]}")
    return result.returncode == 0


def transcribe_audio_groq_whisper(audio_path: str) -> str:
    """Transcribe audio using Groq Whisper (whisper-large-v3-turbo). Max ~25MB per request."""
    if not groq_client or groq_status != "ok":
        logger.warning("Groq client not available for Whisper transcription")
        return ""

    file_size = os.path.getsize(audio_path)
    logger.info(f"Groq Whisper: transcribing {audio_path} ({file_size / 1024 / 1024:.1f} MB)")

    # Groq Whisper accepts up to ~25MB per request
    MAX_SIZE = 24 * 1024 * 1024  # 24MB to be safe

    if file_size <= MAX_SIZE:
        # Single-shot transcription
        try:
            with open(audio_path, "rb") as f:
                transcription = groq_client.audio.transcriptions.create(
                    file=(os.path.basename(audio_path), f.read()),
                    model="whisper-large-v3-turbo",
                    response_format="text",
                )
            text = str(transcription).strip() if transcription else ""
            if text:
                logger.info(f"Groq Whisper transcription succeeded ({len(text)} chars)")
            return text
        except Exception as e:
            logger.error(f"Groq Whisper transcription failed: {e}")
            return ""
    else:
        # Split into chunks for large files
        logger.info(f"Audio file too large ({file_size / 1024 / 1024:.1f} MB), splitting into chunks...")
        return _transcribe_chunked_groq_whisper(audio_path, MAX_SIZE)


def _transcribe_chunked_groq_whisper(audio_path: str, max_chunk_bytes: int) -> str:
    """Split a large WAV file into chunks and transcribe each with Groq Whisper."""
    import wave
    chunks_text = []

    try:
        with wave.open(audio_path, 'rb') as wf:
            n_channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            frame_rate = wf.getframerate()
            total_frames = wf.getnframes()

            bytes_per_frame = n_channels * sample_width
            # WAV header is ~44 bytes; leave room for it
            data_bytes_per_chunk = max_chunk_bytes - 1024
            frames_per_chunk = data_bytes_per_chunk // bytes_per_frame

            chunk_idx = 0
            while wf.tell() < total_frames:
                frames = wf.readframes(frames_per_chunk)
                if not frames:
                    break

                chunk_path = audio_path + f".chunk{chunk_idx}.wav"
                with wave.open(chunk_path, 'wb') as cw:
                    cw.setnchannels(n_channels)
                    cw.setsampwidth(sample_width)
                    cw.setframerate(frame_rate)
                    cw.writeframes(frames)

                try:
                    with open(chunk_path, "rb") as f:
                        transcription = groq_client.audio.transcriptions.create(
                            file=(f"chunk{chunk_idx}.wav", f.read()),
                            model="whisper-large-v3-turbo",
                            response_format="text",
                        )
                    text = str(transcription).strip() if transcription else ""
                    if text:
                        chunks_text.append(text)
                        logger.info(f"Chunk {chunk_idx} transcribed ({len(text)} chars)")
                except Exception as e:
                    logger.error(f"Groq Whisper chunk {chunk_idx} failed: {e}")
                finally:
                    if os.path.exists(chunk_path):
                        os.remove(chunk_path)

                chunk_idx += 1

    except Exception as e:
        logger.error(f"Failed to split audio for chunked transcription: {e}")
        return ""

    return " ".join(chunks_text)


def transcribe_audio_azure(audio_path):
    """Transcribe audio using Azure Speech-to-Text with mixed language support."""
    if not SPEECH_KEY or not SPEECH_REGION:
        logger.warning("Azure Speech credentials not configured, skipping Azure transcription")
        return ""

    speech_config = speechsdk.SpeechConfig(subscription=SPEECH_KEY, region=SPEECH_REGION)
    languages = ["ar-EG", "en-US"]
    full_text = []
    cancel_reason = ""

    for lang in languages:
        speech_config.speech_recognition_language = lang
        audio_config = speechsdk.audio.AudioConfig(filename=audio_path)
        recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)

        logger.info(f"Azure Speech: transcribing with {lang}...")
        done = False

        def handle_result(evt):
            if evt.result.text:
                full_text.append(evt.result.text)

        def handle_canceled(evt):
            nonlocal done, cancel_reason
            if evt.result.reason == speechsdk.ResultReason.Canceled:
                cancellation = speechsdk.CancellationDetails(evt.result)
                cancel_reason = f"{cancellation.reason}: {cancellation.error_details}"
                logger.error(f"Azure Speech canceled ({lang}): {cancel_reason}")
            done = True

        def stop_cb(evt):
            nonlocal done
            done = True

        recognizer.recognized.connect(handle_result)
        recognizer.session_stopped.connect(stop_cb)
        recognizer.canceled.connect(handle_canceled)

        recognizer.start_continuous_recognition()
        while not done:
            time.sleep(1)
        recognizer.stop_continuous_recognition()

        if full_text:
            break

    result = " ".join(full_text)
    if not result and cancel_reason:
        logger.error(f"Azure Speech failed for all languages. Last error: {cancel_reason}")
    return result

# ===============================
# PROMPTS
# ===============================
PROMPTS = {
    "summarize": "Summarize the following text clearly and concisely (200-300 words). Use {lang} language based on input, preserving English terms as-is.\n\n{text}",
    "notes": "Extract key bullet-point notes from the following text to serve as a quick study guide or memory refresher. Use {lang} language based on input, preserving English terms as-is.\n\n{text}",
    "mcqs": "Generate exactly 10 MCQs from this text. Each: Question, 4 options (A-D), mark correct (e.g., **Correct: A**). Use English language regardless of input, preserving any English terms and translating Arabic concepts into English for universal topics.\n\nTEXT: {text}"
}

# ===============================
# PAGE MAP FOR NAVIGATION
# ===============================
ROUTE_ALIASES = {
    "courses": "/courses",
    "course": "/courses",
    "/course": "/courses",
    "home": "/home",
    "login": "/login",
    "signin": "/login",
    "register": "/register",
    "signup": "/register",
    "instructors": "/instructors",
    "about": "/about-us",
    "about-us": "/about-us",
    "contact": "/contact",
    "community": "/community",
    "wallet": "/wallet",
    "chat": "/chat",
}

PAGE_MAP = {
    "/home": "Home / Landing page — overview of the platform",
    "/courses": "Browse all available courses",
    "/about-us": "About us — information about the platform and team",
    "/contact": "Contact us — send a message or find support",
    "/community": "Community discussion groups (requires login)",
    "/login": "User login page — enter email and password to sign in",
    "/register": "User registration page — create a new account",
    "/auth/pre-register-role": "Choose your role (student or instructor) before registration",
    "/auth/forget-password": "Forgot password — request a password reset email",
    "/auth/reset-password": "Reset password — set a new password",
    "/instructors": "Browse all instructors and their profiles",
    "/chat": "Chat dashboard — messaging with instructors",
    "/zoom-meeting": "Join a Zoom meeting / live session (requires login)",
    "/public-books": "Public books library — free educational resources (requires login)",
    "/wallet": "User wallet — check balance and manage payments (requires login)",
}

# ===============================
# FASTAPI ENDPOINTS
# ===============================
@app.get("/")
def read_root():
    groq_hint = {
        "ok": "Groq AI is ready",
        "missing_key": "Set GROQ_API_KEY in Elearning.AiModels/.env (get one at https://console.groq.com/keys)",
        "invalid_key": "GROQ_API_KEY is rejected by Groq — create a new key at https://console.groq.com/keys",
        "error": "Groq check failed — see server logs",
    }.get(groq_status, "Unknown Groq status")
    return {
        "message": "LearnLoop AI API is running!",
        "status": "healthy" if groq_status == "ok" else "degraded",
        "groq": groq_status,
        "groq_model": GROQ_MODEL,
        "groq_hint": groq_hint,
        "azure_speech_configured": bool(SPEECH_KEY and SPEECH_REGION),
        "api_wwwroot": API_WWWROOT,
        "api_wwwroot_exists": os.path.isdir(API_WWWROOT),
    }

# ===============================
# CHATBOT HELPER & ENDPOINTS
# ===============================
WEBSITE_FEATURES = """
LearnLoop connects university students with professors and assistant professors for one-on-one sessions.
Key features:
- Hire professors by the hour for specific explanations (not full courses).
- Our payment method is only vodafone cash
- Sessions are video-based and saved in the student's profile.
- Post-session AI processing: transcription, summary, and 10 MCQs generated automatically.
- Chatbot for discussing features and querying past sessions.
- Targeted for university-level students and above.
"""

def _normalize_route(route: Optional[str]) -> Optional[str]:
    if route is None:
        return None
    r = str(route).strip().strip('"').strip("'")
    if not r or r.lower() in ("null", "none"):
        return None
    if not r.startswith("/"):
        r = "/" + r
    if r in ROUTE_ALIASES:
        r = ROUTE_ALIASES[r]
    else:
        r = ROUTE_ALIASES.get(r.lstrip("/"), r)
    if not r.startswith("/"):
        r = "/" + r
    return r if r in PAGE_MAP else None


def _detect_navigation_intent(user_message: str) -> Optional[str]:
    """Rule-based redirect when the model forgets to set action=redirect."""
    m = user_message.lower().strip()
    rules = [
        (("take me to courses", "go to courses", "show courses", "browse courses", "open courses", "courses page"), "/courses"),
        (("take me home", "go home", "home page"), "/home"),
        (("log in", "login", "sign in", "signin"), "/login"),
        (("register", "sign up", "signup", "create account"), "/register"),
        (("instructors", "find instructor", "show instructors"), "/instructors"),
        (("about us", "about page"), "/about-us"),
        (("contact", "contact us", "support page"), "/contact"),
        (("community", "forums"), "/community"),
        (("wallet", "my coins", "balance"), "/wallet"),
        (("forget password", "forgot password", "reset password"), "/auth/forget-password"),
    ]
    for phrases, path in rules:
        if any(p in m for p in phrases):
            return path
    return None


def _build_session_context(session_filename: Optional[str]) -> str:
    """Load transcript, summary, and MCQs for a given session file."""
    session_context = ""
    if session_filename and session_filename.strip():
        base_path = os.path.join(UPLOAD_DIR, os.path.splitext(session_filename)[0])
        for suffix, label in [("_script.txt", "Session Transcript"), ("_summary.txt", "Session Summary"), ("_mcqs.txt", "Session MCQs")]:
            path = base_path + suffix
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    session_context += f"{label}: {f.read()}\n\n"
    return session_context

def generate_chat_response(user_message: str, session_filename: Optional[str] = None) -> dict:
    """
    Core chatbot logic. Returns a dict with:
      - response: the text answer
      - action: "redirect" or "none"
      - route: the Angular route to navigate to, or null
    """
    if not groq_client or groq_status != "ok":
        if groq_status == "invalid_key":
            msg = (
                "The AI assistant cannot respond: the Groq API key in .env is invalid or expired. "
                "Create a new key at https://console.groq.com/keys, paste it as GROQ_API_KEY in "
                "Elearning.AiModels/.env, then restart uvicorn."
            )
        elif groq_status == "missing_key":
            msg = "GROQ_API_KEY is missing. Add it to Elearning.AiModels/.env (https://console.groq.com/keys)."
        else:
            msg = "AI service is currently unavailable. Please try again later."
        return {"response": msg, "action": "none", "route": None}

    session_context = _build_session_context(session_filename)
    page_map_str = json.dumps(PAGE_MAP, indent=2, ensure_ascii=False)

    system_prompt = f"""You are a friendly and helpful chatbot for LearnLoop.

Website Features:
{WEBSITE_FEATURES}

Session Context (if available):
{session_context}

Available Pages (route → description):
{page_map_str}

Instructions:
1. Answer the user's question clearly and helpfully.
2. If the user asks about website features, use the information above.
3. If the user asks about downloading materials, explain they can download transcripts, summaries, and MCQs.
4. If session context is available, use it to answer specific session questions.
5. Detect language: respond in Arabic if the question is in Arabic, otherwise use English.
6. NAVIGATION: If the user's intent clearly indicates they want to go to a specific page (e.g. "take me to courses", "I want to login", "show me instructors"), set action to "redirect" and route to the matching path from Available Pages. Also give them helpful guidance about that page in your response.
7. If the user is just asking a question and does NOT need to navigate anywhere, set action to "none" and route to null.

You MUST respond with valid JSON in this exact format:
{{
  "response": "your helpful answer here",
  "action": "none or redirect",
  "route": "the route path or null"
}}"""

    try:
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_message},
            ],
            max_tokens=500,
            temperature=0.3,
            response_format={"type": "json_object"}
        )
        raw = response.choices[0].message.content
        logger.info(f"Chatbot raw response: {raw[:200]}")

        try:
            result = json.loads(raw)
        except json.JSONDecodeError:
            result = {"response": raw, "action": "none", "route": None}

        result.setdefault("response", "")
        action = str(result.get("action", "none")).lower().strip()
        route = _normalize_route(result.get("route"))

        if action == "redirect" and route:
            return {"response": result["response"], "action": "redirect", "route": route}

        # Model said redirect but route invalid — try keyword fallback
        intent_route = _detect_navigation_intent(user_message)
        if intent_route:
            return {
                "response": result["response"] or f"Taking you to {intent_route}.",
                "action": "redirect",
                "route": intent_route,
            }

        return {"response": result["response"], "action": "none", "route": None}

    except GroqAuthenticationError:
        logger.error("Chatbot error: invalid Groq API key (401)")
        return {
            "response": (
                "Groq rejected the API key (invalid or expired). Update GROQ_API_KEY in "
                "Elearning.AiModels/.env from https://console.groq.com/keys and restart the AI server."
            ),
            "action": "none",
            "route": None,
        }
    except Exception as e:
        logger.error(f"Chatbot error: {str(e)}")
        return {"response": "I'm having trouble responding right now. Please try again later.", "action": "none", "route": None}


class ChatRequest(BaseModel):
    user_message: str
    session_filename: Optional[str] = None

@app.post("/chat/")
def chatbot(chat_request: ChatRequest):
    """Text chatbot endpoint — returns answer + optional navigation intent."""
    logger.info(f"Received chat request: {chat_request.user_message}, session: {chat_request.session_filename}")
    return generate_chat_response(chat_request.user_message, chat_request.session_filename)


@app.post("/chat/audio/")
async def chatbot_audio(
    file: UploadFile = File(...),
    session_filename: Optional[str] = Form(None)
):
    """
    Voice chatbot endpoint.
    Accepts an audio recording, transcribes it, then processes through the chatbot.
    Returns the same JSON structure as /chat/ plus the transcribed text.
    """
    allowed_extensions = ('.wav', '.webm', '.mp3', '.ogg', '.m4a')
    if not file.filename.lower().endswith(allowed_extensions):
        raise HTTPException(status_code=400, detail=f"Audio files must be one of: {', '.join(allowed_extensions)}")

    # Save uploaded audio
    audio_upload_path = os.path.join(UPLOAD_DIR, f"voice_{int(time.time())}_{file.filename}")
    with open(audio_upload_path, "wb") as f:
        f.write(await file.read())

    try:
        # Convert to 16kHz mono WAV for Azure
        wav_path = audio_upload_path + ".wav"
        cmd = [
            "ffmpeg", "-y", "-i", audio_upload_path,
            "-vn", "-acodec", "pcm_s16le",
            "-ar", "16000", "-ac", "1", wav_path
        ]
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)

        # Transcribe
        transcribed_text = transcribe_audio_azure(wav_path)
        logger.info(f"Voice transcribed: {transcribed_text[:100]}")

        if not transcribed_text or transcribed_text == "Transcription failed—check audio or language.":
            return {
                "response": "I couldn't understand the audio. Could you please try again or type your question?",
                "action": "none",
                "route": None,
                "transcribed_text": ""
            }

        # Process through chatbot
        result = generate_chat_response(transcribed_text, session_filename)
        result["transcribed_text"] = transcribed_text
        return result

    finally:
        # Cleanup temp files
        for path in [audio_upload_path, audio_upload_path + ".wav"]:
            if os.path.exists(path):
                os.remove(path)

# ===============================
# VIDEO PROCESSING ENDPOINTS
# ===============================
@app.post("/upload/")
async def upload_video(file: UploadFile = File(...), background_tasks: BackgroundTasks = None):
    """Upload a video and start transcription."""
    if not file.filename.lower().endswith(('.mp4', '.avi', '.mov')):
        raise HTTPException(status_code=400, detail="Only video files (mp4, avi, mov) are allowed.")
    
    video_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(video_path, "wb") as f:
        f.write(await file.read())

    background_tasks.add_task(process_video, video_path)
    return {"status": "processing", "file": file.filename, "message": "Transcription started!"}

@app.get("/transcript/{filename}")
def get_transcript(filename: str):
    """Retrieve a transcript file."""
    file_path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.exists(file_path):
        return {"status": "pending", "message": "Transcription still processing or not found."}
    with open(file_path, "r", encoding="utf-8") as f:
        return {"status": "done", "text": f.read()}

@app.post("/summarize/")
def summarize_text(text: str, base_path: str = None):
    """Summarize transcript using Groq (LLaMA)."""
    lang = detect_language(text)
    prompt = PROMPTS["summarize"].format(lang=lang, text=text)

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that summarizes text accurately, preserving English terms."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=min(700, len(text.split()) * 2),
        temperature=0.3
    )
    summary = response.choices[0].message.content

    summary_path = base_path + "_summary.txt" if base_path else os.path.join(UPLOAD_DIR, "summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(summary)

    return {"summary": summary, "saved_to": summary_path, "language": lang}

@app.post("/generate_mcqs/")
def generate_mcqs(text: str, base_path: str = None):
    """Generate 10 MCQs (with 4 options each) using Groq (LLaMA)."""
    prompt = PROMPTS["mcqs"].format(text=text)

    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": "You are a teacher generating clear, well-structured MCQs in English, translating Arabic concepts and preserving English terms."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=min(1500, len(text.split()) * 3),
        temperature=0.3
    )
    mcqs = response.choices[0].message.content

    mcq_path = base_path + "_mcqs.txt" if base_path else os.path.join(UPLOAD_DIR, "mcqs.txt")
    with open(mcq_path, "w", encoding="utf-8") as f:
        f.write(mcqs)

    return {"mcqs": mcqs, "saved_to": mcq_path, "language": "en"}

def _transcribe_video_file(video_path: str) -> str:
    """Extract audio from video and return transcript text.
    Tries Groq Whisper first (fast, free), falls back to Azure Speech."""
    start = time.time()
    audio_path = os.path.splitext(video_path)[0] + "_clean.wav"

    if not extract_audio(video_path, audio_path):
        raise HTTPException(
            status_code=500,
            detail="Failed to extract audio from video. Ensure ffmpeg is installed.",
        )

    if not os.path.exists(audio_path) or os.path.getsize(audio_path) < 1000:
        raise HTTPException(
            status_code=500,
            detail="Audio extraction produced an empty file. The video may have no audio track.",
        )

    text = ""

    # 1) Try Groq Whisper first (doesn't need Azure)
    try:
        logger.info("Attempting transcription with Groq Whisper...")
        text = transcribe_audio_groq_whisper(audio_path)
    except Exception as e:
        logger.warning(f"Groq Whisper failed: {e}")

    # 2) Fall back to Azure Speech if Groq Whisper returned nothing
    if not text:
        logger.info("Groq Whisper returned no result, trying Azure Speech...")
        try:
            text = transcribe_audio_azure(audio_path)
        except Exception as e:
            logger.warning(f"Azure Speech also failed: {e}")

    # Cleanup
    if os.path.exists(audio_path):
        os.remove(audio_path)

    if not text:
        raise HTTPException(
            status_code=500,
            detail=(
                "Transcription failed with both Groq Whisper and Azure Speech. "
                "Check GROQ_API_KEY and SPEECH_KEY/SPEECH_REGION in Elearning.AiModels/.env"
            ),
        )

    logger.info(f"Transcribed {video_path} in {time.time() - start:.2f}s ({len(text)} chars)")
    return text


def _summarize_transcript_text(transcript: str, base_path: Optional[str] = None) -> str:
    if not groq_client or groq_status != "ok":
        raise HTTPException(status_code=503, detail="Groq AI is not configured. Set GROQ_API_KEY in .env")
    lang = detect_language(transcript)
    prompt = PROMPTS["summarize"].format(lang=lang, text=transcript)
    response = groq_client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that summarizes text accurately."},
            {"role": "user", "content": prompt},
        ],
        max_tokens=min(700, len(transcript.split()) * 2),
        temperature=0.3,
    )
    summary = response.choices[0].message.content or ""
    if base_path:
        with open(base_path + "_summary.txt", "w", encoding="utf-8") as f:
            f.write(summary)
    return summary


def _generate_notes_text(transcript: str, base_path: Optional[str] = None) -> str:
    if not groq_client or groq_status != "ok":
        return ""
    lang = detect_language(transcript)
    prompt = PROMPTS["notes"].format(lang=lang, text=transcript)
    try:
        response = groq_client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that extracts key study notes from text."},
                {"role": "user", "content": prompt},
            ],
            max_tokens=min(1000, len(transcript.split()) * 2),
            temperature=0.3,
        )
        notes = response.choices[0].message.content or ""
        if base_path:
            with open(base_path + "_notes.txt", "w", encoding="utf-8") as f:
                f.write(notes)
        return notes
    except Exception as e:
        logger.error(f"Failed to generate notes: {e}")
        return ""


def run_lesson_video_pipeline(video_path: str, save_side_files: bool = False) -> dict:
    """Transcribe + summarize a video file on disk (used by upload and by-path endpoints)."""
    if not os.path.isfile(video_path):
        raise HTTPException(status_code=404, detail=f"Video file not found: {video_path}")

    ext = os.path.splitext(video_path)[1].lower()
    if ext not in (".mp4", ".avi", ".mov", ".webm", ".mkv"):
        raise HTTPException(status_code=400, detail=f"Unsupported video type: {ext}")

    base_path = os.path.splitext(video_path)[0] if save_side_files else None
    transcript = _transcribe_video_file(video_path)
    summary = _summarize_transcript_text(transcript, base_path=base_path)
    notes = _generate_notes_text(transcript, base_path=base_path)

    if save_side_files and base_path:
        script_path = base_path + "_script.txt"
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(transcript)

    return {
        "message": "Pipeline completed successfully",
        "transcript": transcript,
        "summary": summary,
        "notes": notes,
    }


class ProcessVideoPathRequest(BaseModel):
    relative_path: str


def _validate_lesson_relative_path(relative_path: str) -> str:
    rel = relative_path.replace("\\", "/").strip().lstrip("/")
    if ".." in rel or not rel.lower().startswith("lessons/"):
        raise HTTPException(status_code=400, detail="Invalid video path")
    video_path = os.path.join(API_WWWROOT, rel)
    if not os.path.isfile(video_path):
        raise HTTPException(
            status_code=404,
            detail=f"Video not found on API storage: {rel}. Expected under {API_WWWROOT}",
        )
    return rel


def _run_video_job(job_id: str, relative_path: str) -> None:
    try:
        video_path = os.path.join(API_WWWROOT, relative_path)
        logger.info(f"Job {job_id} started for {video_path}")
        result = run_lesson_video_pipeline(video_path, save_side_files=False)
        _persist_job(job_id, {
            "status": "completed",
            "transcript": result.get("transcript", ""),
            "summary": result.get("summary", ""),
            "notes": result.get("notes", ""),
            "error": None,
            "relative_path": relative_path,
        })
        logger.info(f"Job {job_id} completed")
    except Exception as e:
        logger.exception(f"Job {job_id} failed: {e}")
        _persist_job(job_id, {
            "status": "failed",
            "transcript": "",
            "summary": "",
            "notes": "",
            "error": str(e),
            "relative_path": relative_path,
        })


@app.post("/process_video_path/start")
def start_process_video_by_path(body: ProcessVideoPathRequest):
    """
    Start async processing for a lesson video on API wwwroot.
    Poll GET /process_video_path/status/{job_id} until completed or failed.
    """
    rel = _validate_lesson_relative_path(body.relative_path)
    existing = _find_active_job_for_path(rel)
    if existing:
        logger.info(f"Reusing in-flight video job {existing} for {rel}")
        return {"job_id": existing, "status": "processing"}

    job_id = str(uuid.uuid4())
    _persist_job(job_id, {
        "status": "processing",
        "transcript": "",
        "summary": "",
        "notes": "",
        "error": None,
        "relative_path": rel,
    })
    threading.Thread(target=_run_video_job, args=(job_id, rel), daemon=True).start()
    logger.info(f"Started video job {job_id} for {rel}")
    return {"job_id": job_id, "status": "processing"}


@app.get("/process_video_path/status/{job_id}")
def get_process_video_status(job_id: str):
    job = _load_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found or expired")
    return job


@app.post("/process_video_path/")
def process_video_by_path(body: ProcessVideoPathRequest):
    """
    Synchronous processing (legacy). Prefer /process_video_path/start + status polling.
    """
    rel = _validate_lesson_relative_path(body.relative_path)
    video_path = os.path.join(API_WWWROOT, rel)
    logger.info(f"process_video_path (sync): {video_path}")
    return run_lesson_video_pipeline(video_path, save_side_files=False)


@app.post("/process_video/")
async def process_video_full(file: UploadFile = File(...)):
    """
    Full pipeline: video upload → transcribe → summarize → generate MCQs
    """
    try:
        if not file.filename.lower().endswith(('.mp4', '.avi', '.mov')):
            raise HTTPException(status_code=400, detail="Only video files (mp4, avi, mov) are allowed.")

        video_path = os.path.join(UPLOAD_DIR, file.filename)
        with open(video_path, "wb") as f:
            f.write(await file.read())

        logger.info(f"Saved video: {video_path}")
        base_path = os.path.splitext(video_path)[0]
        result = run_lesson_video_pipeline(video_path, save_side_files=True)
        transcript = result["transcript"]

        mcq_response = generate_mcqs(transcript, base_path=base_path)
        mcqs = mcq_response.get("mcqs", "")
        mcq_path = base_path + "_mcqs.txt"
        with open(mcq_path, "w", encoding="utf-8") as f:
            f.write(mcqs)

        transcript_path = base_path + "_script.txt"
        summary_path = base_path + "_summary.txt"
        notes_path = base_path + "_notes.txt"
        return {
            "message": "Full pipeline completed successfully!",
            "transcript": transcript,
            "summary": result["summary"],
            "notes": result["notes"],
            "files_saved": [transcript_path, summary_path, notes_path, mcq_path],
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in process_video_full: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")

# ===============================
# DOWNLOAD ENDPOINTS - NEWLY ADDED
# ===============================

@app.get("/download_mcq/{video_filename}")
async def download_mcq(video_filename: str):
    """
    Download MCQ file for a processed video.
    """
    try:
        # Remove file extension if present
        base_filename = os.path.splitext(video_filename)[0]
        file_path = os.path.join(UPLOAD_DIR, f"{base_filename}_mcqs.txt")
        
        logger.info(f"Looking for MCQ file at: {file_path}")
        
        if os.path.exists(file_path):
            return FileResponse(
                path=file_path,
                filename=f"{base_filename}_mcq_quiz.txt",
                media_type='text/plain'
            )
        else:
            logger.error(f"MCQ file not found: {file_path}")
            raise HTTPException(
                status_code=404, 
                detail=f"MCQ file not found for {video_filename}. Please make sure the video was processed successfully."
            )
            
    except Exception as e:
        logger.error(f"Error downloading MCQ: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Download failed: {str(e)}")

@app.get("/download_summary/{video_filename}")
async def download_summary(video_filename: str):
    """
    Download summary file for a processed video.
    """
    try:
        # Remove file extension if present
        base_filename = os.path.splitext(video_filename)[0]
        file_path = os.path.join(UPLOAD_DIR, f"{base_filename}_summary.txt")
        
        logger.info(f"Looking for summary file at: {file_path}")
        
        if os.path.exists(file_path):
            return FileResponse(
                path=file_path,
                filename=f"{base_filename}_summary.txt",
                media_type='text/plain'
            )
        else:
            logger.error(f"Summary file not found: {file_path}")
            raise HTTPException(
                status_code=404, 
                detail=f"Summary file not found for {video_filename}. Please make sure the video was processed successfully."
            )
            
    except Exception as e:
        logger.error(f"Error downloading summary: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Download failed: {str(e)}")

@app.get("/download_notes/{video_filename}")
async def download_notes(video_filename: str):
    """
    Download notes file for a processed video.
    """
    try:
        base_filename = os.path.splitext(video_filename)[0]
        file_path = os.path.join(UPLOAD_DIR, f"{base_filename}_notes.txt")
        
        if os.path.exists(file_path):
            return FileResponse(
                path=file_path,
                filename=f"{base_filename}_notes.txt",
                media_type='text/plain'
            )
        else:
            raise HTTPException(status_code=404, detail="Notes file not found.")
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Download failed: {str(e)}")

# ===============================
# HELPER FUNCTION FOR BACKGROUND PROCESSING
# ===============================
def process_video(video_path: str):
    """
    Background task to process video (transcription only).
    Used by the /upload/ endpoint.
    """
    try:
        start = time.time()
        audio_path = os.path.splitext(video_path)[0] + "_clean.wav"
        extract_audio(video_path, audio_path)
        text = transcribe_audio_azure(audio_path)
        output_path = os.path.splitext(video_path)[0] + "_script.txt"
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)
        logger.info(f"Background processing done: {output_path} ({time.time()-start:.2f}s)")
        
        # Cleanup audio file
        if os.path.exists(audio_path):
            os.remove(audio_path)
            
    except Exception as e:
        logger.error(f"Background video processing failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
