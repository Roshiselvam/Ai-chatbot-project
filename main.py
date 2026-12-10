"""Aaro chatbot – Flask backend (Gemini + math engine + news/images/videos/code tools)."""

import logging
import os
import re
import secrets
import time
import uuid
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from functools import wraps
from pathlib import Path
from threading import Lock
from typing import List, Optional, Tuple
from urllib.parse import quote, urljoin, urlparse

import feedparser
import requests
import sympy as sp
from dotenv import load_dotenv
from flask import (Flask, flash, jsonify, redirect, render_template, request, url_for)
from flask_login import current_user, login_required, login_user, logout_user
from sqlalchemy import inspect, text
from werkzeug.security import check_password_hash, generate_password_hash

# --------------------------------------------------------------------------
# Environment.  override=True is IMPORTANT: without it, an old GEMINI_API_KEY
# that is already set in your Windows/Linux environment silently beats the key
# in .env, which looks exactly like "my API key doesn't work".
# --------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)

from extensions import db, login_manager, migrate          # noqa: E402
from math_engine import MathInputError, parse_plot_request, solve_math_message  # noqa: E402
from models import ChatHistory, ChatSession, User, utcnow   # noqa: E402
from smart_topic_cleaner import preprocess_for_wikipedia    # noqa: E402

try:
    from google import genai
    from google.genai import types
except ImportError:                                         # pragma: no cover
    genai = types = None

try:
    from googleapiclient.discovery import build as yt_build
    from googleapiclient.errors import HttpError
except ImportError:                                         # pragma: no cover
    yt_build = HttpError = None

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("aaro")

BOT_NAME = "Aaro"
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip().strip("'\"")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
GEMINI_FALLBACK_MODELS = [m.strip() for m in os.getenv(
    "GEMINI_FALLBACK_MODELS", "gemini-3.7-flash,gemini-3.5-flash-lite,gemini-2.5-flash").split(",") if m.strip()]
GEMINI_MODELS = list(dict.fromkeys([GEMINI_MODEL] + GEMINI_FALLBACK_MODELS))   # main model first
GEMINI_MAX_TOKENS = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "2048"))
GEMINI_TIMEOUT_MS = int(os.getenv("GEMINI_TIMEOUT_MS", "30000"))
GEMINI_RETRIES = int(os.getenv("GEMINI_RETRIES", "2"))
GEMINI_GROUNDING = os.getenv("GEMINI_GROUNDING", "1") == "1"
GEMINI_THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "").strip()
SHOW_ERROR_DETAILS = os.getenv("SHOW_ERROR_DETAILS", "0") == "1"
HISTORY_TURNS = 12
MAX_MESSAGE_CHARS = 4000

YOUTUBE_API_KEY = os.getenv("YOUTUBE_API_KEY", "").strip()
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN", "").strip()
GOOGLE_SEARCH_API_KEY = os.getenv("GOOGLE_SEARCH_API_KEY", "").strip()
GOOGLE_CX = os.getenv("GOOGLE_CX", "").strip()
HTTP_HEADERS = {"User-Agent": f"{BOT_NAME}-chatbot/2.0 (educational project)"}

app = Flask(__name__)
_secret = os.getenv("SECRET_KEY", "").strip()
if not _secret:
    _secret = secrets.token_hex(32)
    log.warning("SECRET_KEY not set – using a random one (everyone is logged out on restart). "
                "Add SECRET_KEY to .env.")
app.config.update(
    SECRET_KEY=_secret,
    SQLALCHEMY_DATABASE_URI=os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'users.db'}"),
    SQLALCHEMY_TRACK_MODIFICATIONS=False,
    MAX_CONTENT_LENGTH=1 * 1024 * 1024,
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.getenv("SESSION_COOKIE_SECURE", "0") == "1",
    PERMANENT_SESSION_LIFETIME=14 * 24 * 3600,
)
PLOT_DIR = BASE_DIR / "static" / "plots"
PLOT_DIR.mkdir(parents=True, exist_ok=True)

db.init_app(app)
migrate.init_app(app, db)
login_manager.init_app(app)
login_manager.login_view = "login"


def ensure_schema():
    """Create tables and add columns/indexes that older users.db files are missing."""
    db.create_all()
    insp = inspect(db.engine)
    with db.engine.begin() as conn:
        cols = {c["name"] for c in insp.get_columns("chat_session")}
        if "updated_at" not in cols:
            conn.execute(text("ALTER TABLE chat_session ADD COLUMN updated_at DATETIME"))
            conn.execute(text("UPDATE chat_session SET updated_at = created_at"))
        for name, table, col in (("ix_chat_history_session_id", "chat_history", "session_id"),
                                 ("ix_chat_history_user_id", "chat_history", "user_id"),
                                 ("ix_chat_session_user_id", "chat_session", "user_id")):
            conn.execute(text(f"CREATE INDEX IF NOT EXISTS {name} ON {table} ({col})"))


with app.app_context():
    ensure_schema()


# --------------------------------------------------------------------------
# Gemini
# --------------------------------------------------------------------------
def _key_warnings(key: str) -> List[str]:
    out = []
    if not key:
        out.append("GEMINI_API_KEY is empty.")
    elif re.search(r"your[_-]?api|paste|changeme|^x+$", key, re.I):
        out.append("GEMINI_API_KEY still looks like a placeholder.")
    elif not key.startswith("AIza"):
        out.append("GEMINI_API_KEY does not start with 'AIza' – Google AI Studio keys normally do.")
    return out


gemini_client = None
if genai is None:
    log.error("google-genai is not installed. Run: pip install -r requirements.txt")
else:
    for warning in _key_warnings(GEMINI_API_KEY):
        log.warning(warning)
    if GEMINI_API_KEY:
        gemini_client = genai.Client(api_key=GEMINI_API_KEY,
                                     http_options=types.HttpOptions(timeout=GEMINI_TIMEOUT_MS))
        log.info("Gemini client ready (model=%s, key=…%s)", GEMINI_MODEL, GEMINI_API_KEY[-4:])


@dataclass
class ErrorInfo:
    kind: str
    message: str
    retryable: bool = False


class GeminiError(RuntimeError):
    def __init__(self, info: ErrorInfo, detail: str = ""):
        super().__init__(info.message)
        self.info, self.detail = info, detail


def classify_gemini_error(exc: Exception) -> ErrorInfo:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    low = f"{type(exc).__name__} {exc}".lower()
    if "leaked" in low:
        return ErrorInfo("leaked_key", "Google disabled this API key because it was exposed publicly. "
                                       "Create a new key in Google AI Studio.")
    if "api key not valid" in low or "api_key_invalid" in low or "api key expired" in low:
        return ErrorInfo("invalid_key", "Google rejected the API key (invalid or expired). "
                                        "Create a new key in Google AI Studio and update .env.")
    if code == 429 or "resource_exhausted" in low or "quota" in low:
        return ErrorInfo("quota", "Gemini quota / rate limit reached. Wait a minute, or check your "
                                  "plan and limits in Google AI Studio.")
    if code in (401, 403) or "permission_denied" in low:
        return ErrorInfo("permission", "The key is not allowed to use this model (key restrictions, "
                                       "API not enabled, billing, or unsupported region).")
    if code == 404 or "not_found" in low or "is not found" in low:
        return ErrorInfo("model", f"Model '{GEMINI_MODEL}' was not found for this key. "
                                  "Run check_gemini.py to list models your key can use.")
    if "location is not supported" in low:
        return ErrorInfo("region", "Gemini is not available from this location with this key.")
    if "timeout" in low or "timed out" in low:
        return ErrorInfo("timeout", "Gemini took too long to answer.", retryable=True)
    if isinstance(code, int) and code >= 500:
        return ErrorInfo("server", "Gemini is overloaded right now.", retryable=True)
    if any(w in low for w in ("connect", "dns", "network", "ssl", "name resolution")):
        return ErrorInfo("network", "Could not reach Google. Check your internet connection / proxy.",
                         retryable=True)
    if code == 400:
        return ErrorInfo("bad_request", "Gemini rejected the request (400).")
    return ErrorInfo("unknown", "Unexpected Gemini error.")


# --- language / emotion ---
TANGLISH_MARKERS = {
    "naa", "nan", "nee", "unga", "ungal", "enaku", "enakku", "unaku", "epdi", "eppadi", "iruka",
    "irukku", "venum", "pannu", "pannunga", "pannalam", "sollu", "sollunga", "theriyala", "puriyala",
    "seri", "aama", "illa", "romba", "konjam", "ippo", "innaiku", "naalaiku", "saptiya", "iruken",
    "irukken", "kudunga", "paaru", "parunga", "eppo", "enga", "inga", "anga", "mathiri", "maari",
    "mudiyuma", "mudiyathu", "adhuku", "athuku", "panra", "panren", "venam", "aachu", "pesu",
}


def detect_reply_style(message: str) -> str:
    msg = (message or "").strip()
    if re.search(r"[\u0B80-\u0BFF]", msg):
        return "tamil"
    words = set(re.findall(r"[a-zA-Z']+", msg.lower()))
    if words & TANGLISH_MARKERS:
        return "tanglish"
    return "english"


EMOTION_WORDS = {
    "sad": ["sad", "depressed", "unhappy", "heartbroken", "down"],
    "angry": ["angry", "furious", "irritated", "annoyed"],
    "anxious": ["anxious", "nervous", "worried", "panic", "scared", "afraid"],
    "stressed": ["stressed", "overwhelmed", "burned out", "too much work"],
    "lonely": ["lonely", "alone", "left out"],
    "tired": ["tired", "exhausted", "drained"],
    "happy": ["happy", "excited", "proud", "glad"],
}


def detect_emotion(msg: str) -> Optional[str]:
    low = msg.lower()
    for emotion, words in EMOTION_WORDS.items():
        if any(re.search(rf"\b{re.escape(w)}\b", low) for w in words):
            return emotion
    return None


def build_system_instructions(language_style: str, emotion: Optional[str]) -> str:
    language_rules = {
        "tanglish": "Reply in natural Tanglish (Tamil mixed with English, Roman letters). "
                    "Example: 'Seri, step by step paakalam.' Use Tamil script only if asked.",
        "tamil": "Reply in clear, natural Tamil using Tamil script. Keep technical terms in English when useful.",
        "english": "Reply in natural, friendly, simple English.",
    }
    parts = [
        f"You are {BOT_NAME}, a friendly, accurate multilingual AI assistant.",
        f"Today's date is {datetime.now().strftime('%A, %d %B %Y')}.",
        "Use the conversation context. Keep casual replies short; explain academic topics step by step.",
        "Never invent facts or claim to have done things you did not do. If unsure, say so.",
        "Ask at most one clarifying question, only when essential.",
        language_rules.get(language_style, language_rules["english"]),
    ]
    if emotion in {"sad", "angry", "anxious", "stressed", "lonely", "tired"}:
        parts.append(f"The user may be feeling {emotion}: respond with warmth first, then help.")
    parts.append("If the user mentions self-harm or being in danger, respond with care and encourage "
                 "contacting local emergency services or a trusted person immediately.")
    return " ".join(parts)


LIVE_INFO_RE = re.compile(
    r"\b(latest|current(?:ly)?|today|tonight|yesterday|this (?:week|month|year)|right now|recent|"
    r"news|score|weather|price|rate|stock|election|who is the (?:current )?(?:pm|cm|president|"
    r"prime minister|ceo)|release date|202[5-9])\b", re.I)


def needs_live_info(msg: str) -> bool:
    return bool(LIVE_INFO_RE.search(msg))


def _thinking_config():
    if GEMINI_THINKING_LEVEL and types is not None:
        try:
            return types.ThinkingConfig(thinking_level=GEMINI_THINKING_LEVEL)
        except Exception:                                    # older SDK: ignore silently
            log.warning("This google-genai version has no thinking_level; ignoring it.")
    return None


def _extract_text(response) -> str:
    try:
        answer = (response.text or "").strip()
    except Exception:
        answer = ""
    if answer:
        return answer
    cand = (getattr(response, "candidates", None) or [None])[0]
    finish = str(getattr(cand, "finish_reason", "") or "")
    blocked = getattr(getattr(response, "prompt_feedback", None), "block_reason", None)
    if blocked:
        raise GeminiError(ErrorInfo("blocked", "That request was blocked by Gemini's safety filters."))
    if "MAX_TOKENS" in finish:
        raise GeminiError(ErrorInfo(
            "max_tokens", "The model used its whole token budget thinking and produced no answer. "
                          "Increase GEMINI_MAX_OUTPUT_TOKENS (or set GEMINI_THINKING_LEVEL=low)."))
    raise GeminiError(ErrorInfo("empty", "Gemini returned an empty answer."), detail=finish)


def _extract_sources(response, limit: int = 4) -> List[Tuple[str, str]]:
    seen, out = set(), []
    try:
        for chunk in response.candidates[0].grounding_metadata.grounding_chunks or []:
            web = getattr(chunk, "web", None)
            if web and web.uri and web.uri not in seen:
                seen.add(web.uri)
                out.append((web.title or web.uri, web.uri))
    except Exception:
        pass
    return out[:limit]


def call_gemini(history: List[dict], user_message: str, language_style: str,
                emotion: Optional[str] = None) -> str:
    if gemini_client is None:
        raise GeminiError(ErrorInfo("config", "GEMINI_API_KEY is missing. Add it to your .env file."))

    contents = []
    for item in history[-HISTORY_TURNS:]:
        content = str(item.get("content", "")).strip()
        if content:
            role = "model" if item.get("role") in ("bot", "assistant") else "user"
            contents.append(types.Content(role=role, parts=[types.Part.from_text(text=content[:3000])]))
    contents.append(types.Content(role="user", parts=[types.Part.from_text(text=user_message)]))

    system = build_system_instructions(language_style, emotion)
    tools = [types.Tool(google_search=types.GoogleSearch())] if (
        GEMINI_GROUNDING and needs_live_info(user_message)) else None
    thinking = _thinking_config()

    switchable = {"server", "timeout", "quota", "model"}   # errors where another model may still work
    response, last_error = None, None
    for model in GEMINI_MODELS:
        model_tools = tools
        for attempt in range(1 + GEMINI_RETRIES):
            try:
                started = time.time()
                response = gemini_client.models.generate_content(
                    model=model, contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=system, temperature=0.5,
                        max_output_tokens=GEMINI_MAX_TOKENS, tools=model_tools, thinking_config=thinking))
                log.info("Gemini ok: model=%s %.2fs grounded=%s", model, time.time() - started, bool(model_tools))
                break
            except Exception as exc:                          # noqa: BLE001
                info = classify_gemini_error(exc)
                last_error = GeminiError(info, detail=str(exc)[:300])
                log.warning("Gemini %s attempt %d failed [%s]: %s", model, attempt + 1, info.kind, exc)
                if model_tools and info.kind in {"bad_request", "permission", "model", "unknown"}:
                    model_tools = None                        # grounding unsupported -> plain answer
                    continue
                if info.retryable and attempt < GEMINI_RETRIES:
                    time.sleep(2 * (attempt + 1))
                    continue
                break
        if response is not None:
            break
        if last_error.info.kind not in switchable:            # bad key, blocked, etc.: other models won't help
            raise last_error
        log.warning("Switching away from %s after '%s'", model, last_error.info.kind)
    if response is None:
        raise last_error

    answer = _extract_text(response)
    sources = _extract_sources(response)
    if sources:
        answer += "\n\nSources:\n" + "\n".join(f"- {title}: {uri}" for title, uri in sources)
    return answer


# --------------------------------------------------------------------------
# Tools: news, images, videos, code, wikipedia, plots
# --------------------------------------------------------------------------
NEWS_RE = re.compile(r"\b(?:news|headlines?|seithi|seithigal|vartaigal)\b|செய்தி", re.I)
IMAGE_RE = re.compile(r"\b(show|find|search|get)\b.{0,40}\b(images?|pictures?|photos?)\b|"
                      r"\b(images?|pictures?|photos?)\s+of\b", re.I)
VIDEO_RE = re.compile(r"\byoutube\b|\b(?:find|show|search|suggest|give|play)\b.{0,25}\bvideos?\b|"
                      r"\bvideos?\s+(?:of|on|about|for)\b", re.I)
WIKI_RE = re.compile(r"^\s*(?:who|what|when|where|tell me about|explain|define)\b", re.I)


def get_news_search(query: Optional[str] = None, max_results: int = 5, lang: str = "en-IN") -> str:
    try:
        cleaned = re.sub(r"\b(?:latest|today'?s?|show|me|give|tell|about|news|headlines?|please)\b|செய்தி",
                         " ", query or "", flags=re.I)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        base = "https://news.google.com/rss"
        ceid = f"hl={lang}&gl=IN&ceid=IN:{lang.split('-')[0]}"
        url = f"{base}/search?q={quote(cleaned)}&{ceid}" if cleaned else f"{base}?{ceid}"
        resp = requests.get(url, headers=HTTP_HEADERS, timeout=10)
        resp.raise_for_status()
        entries = feedparser.parse(resp.content).entries[:max_results]
        if not entries:
            return "No news found for that topic."
        return "\n\n".join(f"📰 {e.title}\n👉 {e.link}" for e in entries)
    except Exception as exc:                                  # noqa: BLE001
        log.warning("news failed: %s", exc)
        return "Couldn't fetch the news right now. Please try again in a moment."


def wikipedia_summary(query: str, lang: str = "en") -> Optional[Tuple[str, str]]:
    """Thread-safe Wikipedia lookup via the REST API (no global state)."""
    try:
        title = preprocess_for_wikipedia(query)
        api = f"https://{lang}.wikipedia.org/w/api.php"
        found = requests.get(api, params={"action": "query", "list": "search", "srsearch": title,
                                          "srlimit": 1, "format": "json"},
                             headers=HTTP_HEADERS, timeout=10).json()
        hits = found.get("query", {}).get("search", [])
        if not hits:
            return None
        page_title = hits[0]["title"]
        summ = requests.get(f"https://{lang}.wikipedia.org/api/rest_v1/page/summary/"
                            f"{quote(page_title.replace(' ', '_'))}",
                            headers=HTTP_HEADERS, timeout=10).json()
        extract = (summ.get("extract") or "").strip()
        if not extract or summ.get("type") == "disambiguation":
            return None
        page_url = summ.get("content_urls", {}).get("desktop", {}).get("page", "")
        return extract, page_url
    except Exception as exc:                                  # noqa: BLE001
        log.warning("wikipedia failed: %s", exc)
        return None


def image_search(query: str) -> Optional[str]:
    """Google Custom Search if you still have it (shuts down 2027-01-01), else Wikipedia's page image."""
    if GOOGLE_SEARCH_API_KEY and GOOGLE_CX:
        try:
            r = requests.get("https://www.googleapis.com/customsearch/v1", timeout=10, params={
                "key": GOOGLE_SEARCH_API_KEY, "cx": GOOGLE_CX, "q": query,
                "searchType": "image", "num": 1})
            if r.ok and r.json().get("items"):
                return r.json()["items"][0]["link"]
        except Exception as exc:                              # noqa: BLE001
            log.warning("custom search image failed: %s", exc)
    subject = re.sub(r"\b(show|find|search|get|me|images?|pictures?|photos?|of|a|an|the)\b", " ",
                     query, flags=re.I).strip()
    try:
        data = requests.get("https://en.wikipedia.org/w/api.php", headers=HTTP_HEADERS, timeout=10, params={
            "action": "query", "generator": "search", "gsrsearch": preprocess_for_wikipedia(subject),
            "gsrlimit": 1, "prop": "pageimages", "piprop": "thumbnail", "pithumbsize": 700,
            "format": "json"}).json()
        for page in data.get("query", {}).get("pages", {}).values():
            if page.get("thumbnail", {}).get("source"):
                return page["thumbnail"]["source"]
    except Exception as exc:                                  # noqa: BLE001
        log.warning("wikipedia image failed: %s", exc)
    return None


def search_youtube(query: str, max_results: int = 3) -> Tuple[List[str], Optional[str]]:
    if not YOUTUBE_API_KEY or yt_build is None:
        return [], "YouTube search is not configured (add YOUTUBE_API_KEY to .env)."
    try:
        yt = yt_build("youtube", "v3", developerKey=YOUTUBE_API_KEY, cache_discovery=False)
        items = yt.search().list(q=query, part="id", type="video", maxResults=max_results).execute()
        urls = [f"https://www.youtube.com/watch?v={i['id']['videoId']}" for i in items.get("items", [])]
        return urls, (None if urls else "No videos found.")
    except HttpError as exc:
        status = getattr(exc.resp, "status", None)
        return [], ("YouTube quota exceeded, try again tomorrow." if status == 403
                    else f"YouTube API error ({status}).")
    except Exception as exc:                                  # noqa: BLE001
        log.warning("youtube failed: %s", exc)
        return [], "YouTube search failed."


def fetch_code_from_github(query: str, language: str = "python") -> str:
    headers = dict(HTTP_HEADERS, Accept="application/vnd.github+json")
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    else:
        return "GitHub code search needs GITHUB_TOKEN in .env."
    try:
        r = requests.get("https://api.github.com/search/code", headers=headers, timeout=10,
                         params={"q": f"{query} language:{language}", "per_page": 1})
        if r.status_code in (401, 403):
            return "GitHub rejected the token (401/403). Check GITHUB_TOKEN."
        if r.status_code != 200:
            return f"GitHub API error: {r.status_code}"
        items = r.json().get("items", [])
        if not items:
            return "No code found for your query."
        return f"Code found here: {items[0].get('html_url', '')}"
    except requests.RequestException as exc:
        return f"GitHub request failed: {exc}"


def _prune_plots(max_age: int = 3600):
    now = time.time()
    for f in PLOT_DIR.glob("plot_*.png"):
        try:
            if now - f.stat().st_mtime > max_age:
                f.unlink()
        except OSError:
            pass


def render_plot(curves) -> str:
    import numpy as np
    from matplotlib.figure import Figure          # no pyplot -> thread-safe, no GUI backend problems

    x = sp.Symbol("x")
    xs = np.linspace(-10, 10, 800)
    fig = Figure(figsize=(7, 4.5), dpi=110)
    ax = fig.subplots()
    big = False
    for label, expr in curves:
        fn = sp.lambdify(x, expr, "numpy")
        with np.errstate(all="ignore"):
            raw = np.asarray(fn(xs))
            if np.iscomplexobj(raw):                       # keep only the real part where it is real
                raw = np.where(np.abs(raw.imag) < 1e-9, raw.real, np.nan)
            ys = np.broadcast_to(raw.astype(float), xs.shape).copy()
            ys[~np.isfinite(ys)] = np.nan
            if np.isfinite(ys).any() and np.nanmax(np.abs(ys)) > 1e3:
                big = True
        ax.plot(xs, ys, label=label)
    if big:
        ax.set_ylim(-10, 10)
    ax.axhline(0, color="gray", lw=0.6)
    ax.axvline(0, color="gray", lw=0.6)
    ax.grid(True, alpha=0.3)
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    if len(curves) > 1:
        ax.legend()
    _prune_plots()
    name = f"plot_{uuid.uuid4().hex}.png"
    fig.savefig(PLOT_DIR / name, bbox_inches="tight")
    return url_for("static", filename=f"plots/{name}")


# --------------------------------------------------------------------------
# Rate limiting (in-memory, per user or IP)
# --------------------------------------------------------------------------
_hits = defaultdict(deque)
_hits_lock = Lock()


def rate_limited(limit: int, window: int, scope: str, html: bool = False):
    def decorator(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            who = current_user.get_id() if current_user.is_authenticated else request.remote_addr
            key, now = f"{scope}:{who}", time.monotonic()
            with _hits_lock:
                q = _hits[key]
                while q and now - q[0] > window:
                    q.popleft()
                blocked = len(q) >= limit
                retry = int(window - (now - q[0])) + 1 if blocked else 0
                if not blocked:
                    q.append(now)
                if len(_hits) > 5000:                          # tidy stale keys
                    for k in [k for k, v in _hits.items() if not v or now - v[-1] > window]:
                        _hits.pop(k, None)
            if blocked:
                msg = f"Too many requests. Try again in {retry}s."
                if html:
                    flash(msg, "error")
                    return render_template("login.html"), 429
                resp = jsonify({"response": msg, "source": "rate_limit"})
                resp.status_code, resp.headers["Retry-After"] = 429, str(retry)
                return resp
            return fn(*args, **kwargs)
        return wrapper
    return decorator


@app.after_request
def security_headers(resp):
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("X-Frame-Options", "SAMEORIGIN")
    resp.headers.setdefault("Referrer-Policy", "same-origin")
    return resp


def wants_json() -> bool:
    return request.path.startswith(("/api/", "/chat", "/history", "/sessions", "/news", "/code"))


@app.errorhandler(404)
def not_found(_):
    return (jsonify({"error": "not found"}), 404) if wants_json() else ("Page not found", 404)


@app.errorhandler(413)
def too_large(_):
    return jsonify({"error": "request too large"}), 413


@app.errorhandler(500)
def server_error(exc):
    db.session.rollback()
    log.exception("Unhandled error: %s", exc)
    return (jsonify({"error": "internal server error"}), 500) if wants_json() else ("Server error", 500)


# --------------------------------------------------------------------------
# Auth
# --------------------------------------------------------------------------
@login_manager.user_loader
def load_user(user_id):
    try:
        return db.session.get(User, int(user_id))
    except (TypeError, ValueError):
        return None


@login_manager.unauthorized_handler
def unauthorized():
    if wants_json():
        return jsonify({"error": "login required"}), 401
    return redirect(url_for("login", next=request.path))


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _safe_next(target: Optional[str]) -> str:
    if target:
        ref, test = urlparse(request.host_url), urlparse(urljoin(request.host_url, target))
        if test.scheme in ("http", "https") and ref.netloc == test.netloc:
            return target
    return url_for("index")


@app.route("/register", methods=["GET", "POST"])
@rate_limited(10, 600, "register", html=True)
def register():
    if request.method == "POST":
        username = (request.form.get("username") or "").strip()
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        error = None
        if not (2 <= len(username) <= 40):
            error = "Username must be 2–40 characters."
        elif not EMAIL_RE.match(email) or len(email) > 120:
            error = "Please enter a valid email address."
        elif len(password) < 8:
            error = "Password must be at least 8 characters."
        elif User.query.filter_by(email=email).first():
            error = "Email already exists!"
        if error:
            flash(error, "error")
            return render_template("register.html", error=error), 400
        db.session.add(User(username=username, email=email,
                            password=generate_password_hash(password, method="pbkdf2:sha256")))
        db.session.commit()
        return redirect(url_for("login"))
    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
@rate_limited(10, 300, "login", html=True)
def login():
    if request.method == "POST":
        email = (request.form.get("email") or "").strip().lower()
        password = request.form.get("password") or ""
        if not email or not password:
            flash("Please enter both email and password!", "error")
            return render_template("login.html")
        user = User.query.filter_by(email=email).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(_safe_next(request.args.get("next")))
        flash("Invalid email or password!", "error")
        return render_template("login.html")
    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("login"))


# --------------------------------------------------------------------------
# Pages & health
# --------------------------------------------------------------------------
@app.route("/")
@login_required
def index():
    return render_template("index.html")


@app.route("/healthz")
def healthz():
    return jsonify({"ok": True, "gemini_configured": gemini_client is not None, "model": GEMINI_MODEL})


# --------------------------------------------------------------------------
# Chat
# --------------------------------------------------------------------------
def owned_session(sid) -> Optional[ChatSession]:
    try:
        return ChatSession.query.filter_by(id=int(sid), user_id=current_user.id).first()
    except (TypeError, ValueError):
        return None


def _gemini_failure_reply(exc: GeminiError, user_message: str) -> Tuple[str, str]:
    kind = exc.info.kind
    log.error("Gemini failed [%s]: %s %s", kind, exc.info.message, exc.detail)
    if WIKI_RE.match(user_message):                 # graceful fallback so the bot is still useful
        wiki = wikipedia_summary(user_message)
        if wiki:
            extract, page = wiki
            return f"{extract}\n\n🔗 {page}".strip(), "wikipedia_fallback"
    reply = f"Sorry, I can't reach Gemini right now. {exc.info.message}"
    if SHOW_ERROR_DETAILS and exc.detail:
        reply += f"\n[{kind}] {exc.detail}"
    return reply, "configuration_required" if kind in ("config", "invalid_key", "leaked_key") else "gemini_error"


@app.route("/chat", methods=["POST"])
@login_required
@rate_limited(30, 60, "chat")
def chat():
    data = request.get_json(silent=True) or {}
    user_message = (data.get("message") or request.form.get("message") or "").strip()
    if not user_message:
        return jsonify({"response": "Please type a message first.", "source": "system"}), 400
    if len(user_message) > MAX_MESSAGE_CHARS:
        return jsonify({"response": f"Message too long (max {MAX_MESSAGE_CHARS} characters).",
                        "source": "system"}), 400

    requested = data.get("session_id") or request.form.get("session_id")
    db_session = owned_session(requested) if requested else None
    if db_session is None:
        db_session = ChatSession(user_id=current_user.id, title="New Chat")
        db.session.add(db_session)
        db.session.commit()
    sid = db_session.id

    rows = (ChatHistory.query.filter_by(session_id=sid, user_id=current_user.id)
            .order_by(ChatHistory.timestamp.desc(), ChatHistory.id.desc()).limit(HISTORY_TURNS * 2).all())
    history = [{"role": "assistant" if r.role in ("bot", "assistant") else "user", "content": r.content}
               for r in reversed(rows)]

    language_style = detect_reply_style(user_message)
    reply, source, extra = None, "gemini", {}

    # 1) deterministic math (safe parser, no eval)
    try:
        plot = parse_plot_request(user_message)
        if plot:
            reply, source = "Here is the plot of " + ", ".join(lbl for lbl, _ in plot), "plot"
            extra["image_url"] = render_plot(plot)
        else:
            math_result = solve_math_message(user_message)
            if math_result is not None:
                reply, source = "🧮 " + math_result["response"], "math_engine"
                extra.update(math_type=math_result.get("math_type"), result=math_result.get("result"))
    except MathInputError as exc:
        reply, source = f"🧮 Could not plot: {exc}", "math_engine"
    except Exception:                                         # noqa: BLE001
        log.exception("math/plot failed")

    # 2) tools
    words = len(user_message.split())
    if reply is None and NEWS_RE.search(user_message) and words <= 10:
        reply, source = get_news_search(user_message), "news"
    if reply is None and IMAGE_RE.search(user_message):
        link = image_search(user_message)
        reply = "I found an image for you." if link else "I couldn't find an image for that."
        source = "image_search"
        if link:
            extra["image_url"] = link
    if reply is None and VIDEO_RE.search(user_message):
        subject = re.sub(r"\b(find|show|search|suggest|give|play|me|videos?|youtube|on|about|of|for)\b", " ",
                         user_message, flags=re.I).strip()
        urls, err = search_youtube(subject or user_message)
        reply = ("🎬 Here are some videos:\n" + "\n".join(urls)) if urls else f"🎬 {err}"
        source = "youtube"
        if urls:
            extra["videos"] = urls
    if reply is None and re.search(r"\bgithub\b", user_message, re.I):
        lang = next((l for l, pat in (("java", r"\bjava\b"), ("cpp", r"c\+\+|\bcpp\b"),
                                      ("javascript", r"\bjavascript\b|\bjs\b"), ("c", r"\bc\b")) if
                     re.search(pat, user_message, re.I)), "python")
        reply, source = fetch_code_from_github(re.sub(r"(?i)\b(github|send me|program|code|from)\b", " ",
                                                      user_message).strip(), lang), "github"

    # 3) Gemini
    if reply is None:
        try:
            reply = call_gemini(history, user_message, language_style, detect_emotion(user_message))
        except GeminiError as exc:
            reply, source = _gemini_failure_reply(exc, user_message)
        except Exception:                                     # noqa: BLE001
            log.exception("Unexpected chat failure")
            reply, source = "Something went wrong on my side. Please try again.", "error"

    # 4) persist exactly once
    try:
        db.session.add_all([
            ChatHistory(user_id=current_user.id, session_id=sid, role="user", content=user_message),
            ChatHistory(user_id=current_user.id, session_id=sid, role="bot", content=reply),
        ])
        if db_session.title == "New Chat":
            db_session.title = re.sub(r"\s+", " ", user_message)[:50] or "New Chat"
        db_session.updated_at = utcnow()
        db.session.commit()
    except Exception:                                         # noqa: BLE001
        db.session.rollback()
        log.exception("Failed to save conversation turn")

    return jsonify({"response": reply, "source": source, "session_id": sid,
                    "title": db_session.title, **extra})


@app.route("/news", methods=["POST"])
@login_required
def news_route():
    data = request.get_json(silent=True) or {}
    msg = (data.get("message") or "").strip()
    if not msg:
        return jsonify({"response": "Empty message received.", "source": "system"}), 400
    return jsonify({"response": get_news_search(msg), "source": "news"})


# --------------------------------------------------------------------------
# Sessions & history (all scoped to the logged-in user)
# --------------------------------------------------------------------------
@app.route("/api/new_session", methods=["POST"])
@app.route("/new_chat", methods=["POST"])
@login_required
def new_session():
    sess = ChatSession(user_id=current_user.id, title="New Chat")
    db.session.add(sess)
    db.session.commit()
    return jsonify({"session_id": sess.id, "status": "new chat started"})


@app.route("/sessions")
@app.route("/api/sessions")
@login_required
def list_sessions():
    chats = (ChatSession.query.filter_by(user_id=current_user.id)
             .order_by(ChatSession.updated_at.desc(), ChatSession.id.desc()).all())
    return jsonify([{"id": c.id, "title": c.title,
                     "updated": c.updated_at.isoformat() if c.updated_at else None} for c in chats])


@app.route("/api/save", methods=["POST"])
@login_required
def save_message():
    """Kept for old front-ends. /chat already stores both turns – don't call both."""
    data = request.get_json(silent=True) or {}
    role = "user" if data.get("role") == "user" else "bot"
    content = (data.get("content") or "").strip()
    if not content or len(content) > 20000:
        return jsonify({"status": "error", "error": "invalid content"}), 400
    sess = owned_session(data.get("session_id")) if data.get("session_id") else None
    if sess is None:
        sess = ChatSession(user_id=current_user.id, title="New Chat")
        db.session.add(sess)
        db.session.flush()
    db.session.add(ChatHistory(user_id=current_user.id, session_id=sess.id, role=role, content=content))
    if role == "user" and sess.title == "New Chat":
        sess.title = content[:50]
    sess.updated_at = utcnow()
    db.session.commit()
    return jsonify({"status": "ok", "session_id": sess.id})


@app.route("/history", defaults={"sid": None})
@app.route("/history/<int:sid>")
@login_required
def get_history(sid):
    if sid is not None:
        if owned_session(sid) is None:
            return jsonify({"error": "session not found"}), 404
        chats = (ChatHistory.query.filter_by(session_id=sid, user_id=current_user.id)
                 .order_by(ChatHistory.timestamp, ChatHistory.id).all())
        return jsonify([{"role": c.role, "content": c.content, "time": c.timestamp.isoformat()}
                        for c in chats])
    sessions = (ChatSession.query.filter_by(user_id=current_user.id)
                .order_by(ChatSession.created_at.desc()).all())
    grouped = defaultdict(list)                               # one query instead of one per session
    for m in (ChatHistory.query.filter_by(user_id=current_user.id)
              .order_by(ChatHistory.timestamp, ChatHistory.id).all()):
        grouped[m.session_id].append(m)
    out = []
    for s in sessions:
        msgs = grouped.get(s.id, [])
        preview = msgs[0].content if msgs else ""
        out.append({"id": s.id, "title": s.title,
                    "preview": preview[:50] + ("..." if len(preview) > 50 else ""),
                    "messages": [{"role": m.role, "content": m.content} for m in msgs]})
    return jsonify({"user": {"name": current_user.username}, "sessions": out})


@app.route("/api/history")
@login_required
def history_summary():
    sessions = (ChatSession.query.filter_by(user_id=current_user.id)
                .order_by(ChatSession.created_at.desc()).all())
    last = {}
    for m in (ChatHistory.query.filter_by(user_id=current_user.id, role="user")
              .order_by(ChatHistory.timestamp, ChatHistory.id).all()):
        last[m.session_id] = m.content
    return jsonify({"sessions": [
        {"id": s.id, "title": s.title,
         "last_message": f"You asked: {last[s.id]}" if s.id in last else ""} for s in sessions]})


@app.route("/api/messages/<int:session_id>", endpoint="get_session_messages_api")
@login_required
def get_session_messages_api(session_id):
    if owned_session(session_id) is None:                     # fixes: anyone could read any chat
        return jsonify({"error": "session not found"}), 404
    msgs = (ChatHistory.query.filter_by(session_id=session_id, user_id=current_user.id)
            .order_by(ChatHistory.timestamp, ChatHistory.id).all())
    return jsonify({"messages": [{"content": m.content, "role": m.role} for m in msgs]})


@app.route("/api/session/<int:sid>", methods=["DELETE", "PATCH"])
@login_required
def modify_session(sid):
    sess = owned_session(sid)
    if sess is None:
        return jsonify({"error": "Session not found"}), 404
    if request.method == "PATCH":
        title = ((request.get_json(silent=True) or {}).get("title") or "").strip()[:200]
        if not title:
            return jsonify({"error": "title required"}), 400
        sess.title = title
        db.session.commit()
        return jsonify({"status": "ok", "title": title})
    db.session.delete(sess)                                   # messages removed by cascade
    db.session.commit()
    return jsonify({"status": "ok"})


@app.route("/api/history/delete_all", methods=["DELETE"])
@login_required
def delete_all_history():
    try:
        ChatHistory.query.filter_by(user_id=current_user.id).delete()
        ChatSession.query.filter_by(user_id=current_user.id).delete()
        db.session.commit()
        return jsonify({"status": "ok"})
    except Exception as exc:                                  # noqa: BLE001
        db.session.rollback()
        log.exception("delete_all failed")
        return jsonify({"status": "error", "error": "could not delete history"}), 500


if __name__ == "__main__":
    app.run(debug=os.getenv("FLASK_DEBUG", "0") == "1",
            host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "5000")))