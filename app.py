"""
My Notebook — a NotebookLM-inspired study studio built with Streamlit.

Ingest pasted notes and YouTube transcripts, then generate a briefing,
flashcards and quizzes, or chat with your sources (grounded answers only).
Works with any OpenAI-compatible provider (Groq, OpenAI, OpenRouter, ...).
"""

import html
import json
import random
import re
import urllib.parse
import urllib.request

import openai
import streamlit as st
from openai import OpenAI
from youtube_transcript_api import NoTranscriptFound, YouTubeTranscriptApi

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="My Notebook — Study Studio",
    page_icon="📓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────────
CUSTOM = "Custom (OpenAI-compatible)"
PROVIDERS = {
    "Groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
    },
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
    },
    CUSTOM: {"base_url": "", "model": ""},
}
TRANSCRIPT_LANGS = ["en", "en-US", "en-GB", "ur", "hi", "de", "ps"]

# ──────────────────────────────────────────────────────────────────────────────
# Styling
# ──────────────────────────────────────────────────────────────────────────────
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Playfair+Display:wght@400;500;600&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

:root {
  --bg: #FAF9F6; --card: #FFFFFF; --border: #E8E5DF;
  --text: #1F1E1C; --muted: #6E6A63;
  --accent: #A67B5B; --ink: #2C2C2C;
  --good: #1E5A3B; --good-bg: #EAF5EE; --good-line: #A8D5BA;
  --bad: #8E3F38; --bad-bg: #F9EDEB; --bad-line: #E3B8B3;
  --serif: 'Instrument Serif', 'Playfair Display', Georgia, serif;
  --sans: 'Plus Jakarta Sans', 'Inter', system-ui, sans-serif;
}

.stApp { background: var(--bg); color: var(--text); font-family: var(--sans); }
.stApp p, .stApp label, .stApp li, .stApp input, .stApp textarea,
.stApp button, .stApp .stMarkdown { font-family: var(--sans); }
.block-container { padding-top: 2.2rem; max-width: 1080px; }

#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }

h1, h2, h3, h4 {
  font-family: var(--serif) !important; font-weight: 400 !important;
  letter-spacing: -0.01em; color: var(--text);
}

/* Sidebar */
[data-testid="stSidebar"] { background: #FFFFFF; border-right: 1px solid var(--border); }
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarContent"] { padding-top: 1.4rem; }
.brand { font-family: var(--serif); font-size: 1.9rem; line-height: 1; color: var(--text); }
.brand-sub { font-size: .72rem; letter-spacing: .16em; text-transform: uppercase;
  color: var(--accent); font-weight: 700; margin: .35rem 0 1rem; }
.section-label { font-size: .72rem; letter-spacing: .14em; text-transform: uppercase;
  color: var(--accent); font-weight: 700; margin: 1rem 0 .5rem; }

/* Hero */
.hero { margin-bottom: 1.2rem; }
.eyebrow { font-size: .74rem; letter-spacing: .2em; text-transform: uppercase;
  color: var(--accent); font-weight: 700; }
.hero-title { font-family: var(--serif); font-size: 3.4rem; line-height: 1.05; margin: .2rem 0 .3rem; color: var(--text); }
.hero-sub { color: var(--muted); font-size: 1.02rem; max-width: 560px; }

/* Buttons */
.stButton > button, .stDownloadButton > button,
[data-testid="stFormSubmitButton"] > button {
  background: var(--ink); color: #FAF9F6; border: 1px solid var(--ink);
  border-radius: 10px; padding: .5rem 1.1rem; font-weight: 600;
  transition: all .2s ease;
}
.stButton > button p, .stDownloadButton > button p,
[data-testid="stFormSubmitButton"] > button p { color: inherit; }
.stButton > button:hover, .stDownloadButton > button:hover,
[data-testid="stFormSubmitButton"] > button:hover {
  background: var(--accent); border-color: var(--accent); color: #fff;
  transform: translateY(-1px); box-shadow: 0 6px 16px rgba(166,123,91,.25);
}
[data-testid="stSidebar"] .stButton > button,
[data-testid="stSidebar"] [data-testid="stFormSubmitButton"] > button { width: 100%; }

/* Ghost buttons: remove-source and follow-up chips (via st-key-* classes) */
[class*="st-key-rm_"] button {
  background: transparent; color: var(--muted); border: 1px solid var(--border);
  padding: .25rem .5rem; min-height: 0;
}
[class*="st-key-rm_"] button:hover { background: var(--bad-bg); border-color: var(--bad-line); color: var(--bad); box-shadow: none; transform: none; }
[class*="st-key-fu_"] button {
  background: #fff; color: var(--text); border: 1px solid var(--border);
  text-align: left; justify-content: flex-start; font-weight: 500; width: 100%;
}
[class*="st-key-fu_"] button:hover { background: #F6F1EB; color: var(--text); border-color: var(--accent); box-shadow: none; transform: none; }
.st-key-clear_ws button { background: transparent; color: var(--muted); border: 1px solid var(--border); }
.st-key-clear_ws button:hover { background: var(--bad-bg); color: var(--bad); border-color: var(--bad-line); box-shadow: none; transform: none; }

/* Inputs */
div[data-baseweb="input"], div[data-baseweb="textarea"], div[data-baseweb="select"] > div {
  background: #fff !important; border: 1px solid var(--border) !important; border-radius: 10px !important;
}
div[data-baseweb="input"] input, div[data-baseweb="textarea"] textarea { background: transparent !important; color: var(--text) !important; }
div[data-baseweb="input"]:focus-within, div[data-baseweb="textarea"]:focus-within { border-color: var(--accent) !important; }
[data-testid="stExpander"] { border: 1px solid var(--border); border-radius: 12px; background: #fff; }
[data-testid="stForm"] { border: 1px solid var(--border); border-radius: 14px; background: #fff; padding: 1rem; }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: .3rem; border-bottom: 1px solid var(--border); }
.stTabs [data-baseweb="tab"] { height: auto; padding: .7rem 1.1rem; background: transparent; }
.stTabs [data-baseweb="tab"] p { color: var(--muted); font-weight: 600; font-size: .95rem; }
.stTabs [aria-selected="true"] p { color: var(--text); }
.stTabs [data-baseweb="tab-highlight"] { background: var(--accent); height: 2px; }

/* Cards & badges */
.card { background: var(--card); border: 1px solid var(--border); border-radius: 16px;
  padding: 1.3rem 1.6rem; box-shadow: 0 4px 20px rgba(0,0,0,.03); margin-bottom: 1rem; }
.card .section-label { margin-top: 0; }
.lede { font-family: var(--serif); font-size: 1.35rem; line-height: 1.5; margin: 0; }
.takeaways { margin: 0; padding-left: 1.1rem; }
.takeaways li { margin-bottom: .7rem; line-height: 1.6; color: var(--text); }
.takeaways li::marker { color: var(--accent); }
.glossary { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: .8rem 1.6rem; }
.gl-item { border-top: 1px solid var(--border); padding-top: .6rem; line-height: 1.55; }
.gl-term { font-weight: 700; display: block; }
.gl-def { color: var(--muted); font-size: .94rem; }
.badge { display: inline-flex; align-items: center; gap: .4rem; padding: .28rem .75rem;
  border-radius: 999px; background: #F3EEE8; border: 1px solid var(--border);
  font-size: .78rem; color: var(--muted); font-weight: 500; margin: 0 .4rem .4rem 0; }
.badge.ok { background: var(--good-bg); border-color: var(--good-line); color: var(--good); }
.src { background: #FAF9F6; border: 1px solid var(--border); border-radius: 12px; padding: .55rem .8rem; }
.src-title { font-weight: 600; font-size: .9rem; line-height: 1.3; word-break: break-word; }
.src-meta { color: var(--muted); font-size: .76rem; margin-top: .15rem; }
.empty { text-align: center; padding: 2.6rem 1.5rem; }
.empty .lede { color: var(--muted); }
.tab-intro { color: var(--muted); margin: .3rem 0 1rem; }

/* Flashcards */
@keyframes rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
.flash { min-height: 300px; display: flex; flex-direction: column; align-items: center;
  justify-content: center; text-align: center; border-radius: 22px; padding: 2.6rem 2.2rem;
  box-shadow: 0 10px 40px rgba(0,0,0,.06); animation: rise .35s ease; margin: .6rem 0 1.2rem; }
.flash-front { background: #fff; border: 1px solid var(--border); }
.flash-back { background: var(--ink); border: 1px solid var(--ink); color: #FAF9F6; }
.flash-tag { font-size: .7rem; letter-spacing: .2em; text-transform: uppercase; font-weight: 700;
  color: var(--accent); margin-bottom: 1.1rem; }
.flash-text { font-family: var(--serif); font-size: 2rem; line-height: 1.3; }
.flash-back .flash-text { font-family: var(--sans); font-size: 1.12rem; line-height: 1.75; }
.progress-row { display: flex; justify-content: space-between; color: var(--muted); font-size: .85rem; font-weight: 600; }
.bar { height: 3px; background: var(--border); border-radius: 3px; margin: .4rem 0; overflow: hidden; }
.bar > div { height: 100%; background: var(--accent); }

/* Quiz */
.q-num { font-size: .72rem; letter-spacing: .14em; text-transform: uppercase; color: var(--accent); font-weight: 700; margin: 1rem 0 .2rem; }
.score { background: var(--ink); color: #FAF9F6; border-radius: 18px; padding: 1.8rem 2rem;
  text-align: center; margin: .5rem 0 1.2rem; box-shadow: 0 10px 40px rgba(0,0,0,.08); }
.score-num { font-family: var(--serif); font-size: 3rem; line-height: 1.1; }
.score-msg { color: #D9D2C7; margin-top: .3rem; }
.qcard { background: #fff; border: 1px solid var(--border); border-left: 4px solid var(--border);
  border-radius: 14px; padding: 1.1rem 1.3rem; margin-bottom: 1rem; }
.qcard.right { border-left-color: #4C9A71; }
.qcard.miss { border-left-color: #C9736A; }
.qtext { font-weight: 600; margin-bottom: .6rem; line-height: 1.5; }
.opt { padding: .5rem .85rem; border: 1px solid var(--border); border-radius: 10px; margin: .3rem 0; font-size: .94rem; background: #fff; }
.opt.correct { background: var(--good-bg); border-color: var(--good-line); color: var(--good); }
.opt.wrong { background: var(--bad-bg); border-color: var(--bad-line); color: var(--bad); }
.opt small { float: right; font-weight: 700; letter-spacing: .06em; text-transform: uppercase; font-size: .68rem; }
.explain { margin-top: .7rem; padding-top: .7rem; border-top: 1px dashed var(--border); color: var(--muted); font-size: .93rem; line-height: 1.6; }

/* Chat */
[data-testid="stChatMessage"] { background: #fff; border: 1px solid var(--border); border-radius: 14px; padding: 1rem 1.2rem; margin-bottom: .6rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────────────
# Small helpers
# ──────────────────────────────────────────────────────────────────────────────
def esc(text) -> str:
    """HTML-escape text and keep line breaks."""
    return html.escape(str(text)).replace("\n", "<br>")


def secret(name: str, default: str = "") -> str:
    """Read a Streamlit secret without crashing when no secrets file exists."""
    try:
        return str(st.secrets.get(name, default))
    except Exception:
        return default


def word_count(text: str) -> int:
    return len(text.split())


# ──────────────────────────────────────────────────────────────────────────────
# Session state (initialised once, never wiped by tab switches)
# ──────────────────────────────────────────────────────────────────────────────
def init_state() -> None:
    provider = secret("PROVIDER")
    if provider not in PROVIDERS:
        provider = CUSTOM if secret("BASE_URL") else "Groq"
    defaults = {
        # Sources
        "sources": [],
        "source_text": "",
        "src_counter": 0,
        # Model settings
        "provider": provider,
        "api_key_input": "",
        "model_name": secret("MODEL") or PROVIDERS[provider]["model"],
        "custom_base_url": secret("BASE_URL"),
        "max_chars": 24000,
        # Briefing
        "briefing": None,
        # Flashcards
        "cards": [],
        "card_idx": 0,
        "card_flipped": False,
        # Quiz
        "quiz": [],
        "quiz_id": 0,
        "quiz_submitted": False,
        "quiz_answers": {},
        # Chat
        "messages": [],
        "pending_question": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


# ──────────────────────────────────────────────────────────────────────────────
# Source management
# ──────────────────────────────────────────────────────────────────────────────
def rebuild_source_text() -> None:
    """Combine every source into one unified context string."""
    parts = []
    for i, s in enumerate(st.session_state.sources, start=1):
        parts.append(f"=== SOURCE {i}: {s['title']} ({s['kind']}) ===\n{s['text']}")
    st.session_state["source_text"] = "\n\n".join(parts)


def add_source(kind: str, title: str, text: str, video_id: str = "", meta: str = "") -> None:
    st.session_state.src_counter += 1
    st.session_state.sources.append(
        {
            "id": st.session_state.src_counter,
            "kind": kind,
            "title": title,
            "text": text,
            "words": word_count(text),
            "chars": len(text),
            "video_id": video_id,
            "meta": meta,
        }
    )
    rebuild_source_text()


def remove_source(source_id: int) -> None:
    st.session_state.sources = [s for s in st.session_state.sources if s["id"] != source_id]
    rebuild_source_text()


def clear_workspace() -> None:
    """Reset sources and everything generated from them (API settings are kept)."""
    st.session_state.sources = []
    st.session_state.source_text = ""
    st.session_state.briefing = None
    st.session_state.cards = []
    st.session_state.card_idx = 0
    st.session_state.card_flipped = False
    st.session_state.quiz = []
    st.session_state.quiz_id += 1  # orphans old quiz widget keys
    st.session_state.quiz_submitted = False
    st.session_state.quiz_answers = {}
    st.session_state.messages = []
    st.session_state.pending_question = None


def build_context() -> tuple[str, bool]:
    """Source text for the model, trimmed proportionally to the character limit."""
    sources = st.session_state.sources
    limit = int(st.session_state.max_chars)
    total = sum(len(s["text"]) for s in sources)
    if total <= limit:
        return st.session_state.source_text, False
    ratio = limit / total
    parts = []
    for i, s in enumerate(sources, start=1):
        clipped = s["text"][: max(500, int(len(s["text"]) * ratio))]
        parts.append(f"=== SOURCE {i}: {s['title']} ({s['kind']}) ===\n{clipped}")
    return "\n\n".join(parts), True


# ──────────────────────────────────────────────────────────────────────────────
# YouTube ingestion
# ──────────────────────────────────────────────────────────────────────────────
def extract_video_id(url: str) -> str | None:
    """Support watch?v=, youtu.be/, shorts/, embed/, live/ links and bare IDs."""
    url = url.strip()
    if re.fullmatch(r"[\w-]{11}", url):
        return url
    if not re.match(r"^https?://", url):
        url = "https://" + url
    parsed = urllib.parse.urlparse(url)
    host = (parsed.netloc or "").lower().removeprefix("www.").removeprefix("m.")
    if host == "youtu.be":
        candidate = parsed.path.strip("/").split("/")[0]
    elif host.endswith("youtube.com") or host.endswith("youtube-nocookie.com"):
        if parsed.path == "/watch":
            candidate = urllib.parse.parse_qs(parsed.query).get("v", [""])[0]
        else:
            m = re.match(r"^/(?:shorts|embed|live|v)/([\w-]{11})", parsed.path)
            candidate = m.group(1) if m else ""
    else:
        return None
    return candidate if re.fullmatch(r"[\w-]{11}", candidate or "") else None


def fetch_video_meta(video_id: str) -> tuple[str, str]:
    """Best-effort title/channel via YouTube's public oEmbed endpoint."""
    try:
        query = urllib.parse.urlencode(
            {"url": f"https://www.youtube.com/watch?v={video_id}", "format": "json"}
        )
        with urllib.request.urlopen(f"https://www.youtube.com/oembed?{query}", timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return data.get("title") or "", data.get("author_name") or ""
    except Exception:
        return "", ""


def fetch_transcript(video_id: str) -> str:
    api = YouTubeTranscriptApi()
    try:
        fetched = api.fetch(video_id, languages=TRANSCRIPT_LANGS)
    except NoTranscriptFound:
        # Fall back to whatever language is available.
        first = next(iter(api.list(video_id)))
        fetched = first.fetch()
    text = " ".join(snippet.text for snippet in fetched)
    text = re.sub(r"[(?:music|applause|laughter)]", " ", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def friendly_transcript_error(exc: Exception) -> str:
    name = type(exc).__name__
    if name == "TranscriptsDisabled":
        return "Captions are disabled for this video, so no transcript could be fetched."
    if name in ("NoTranscriptFound", "StopIteration"):
        return "No transcript was found for this video."
    if name in ("VideoUnavailable", "VideoUnplayable"):
        return "This video is unavailable (private, removed, or region-locked)."
    if name == "AgeRestricted":
        return "This video is age-restricted and its transcript can't be fetched."
    if name in ("RequestBlocked", "IpBlocked"):
        return (
            "YouTube is blocking transcript requests from this server (common on shared cloud hosting). "
            "Open the transcript on YouTube, copy it, and paste it under 'Paste notes' instead."
        )
    return f"Couldn't fetch the transcript ({name}). Try another video, or paste the transcript as notes."


# ──────────────────────────────────────────────────────────────────────────────
# LLM layer (any OpenAI-compatible provider)
# ──────────────────────────────────────────────────────────────────────────────
class LLMError(Exception):
    """A user-presentable error from the model layer."""


def get_api_key() -> str:
    return st.session_state.get("api_key_input", "").strip() or secret("API_KEY").strip()


def get_base_url() -> str:
    provider = st.session_state.provider
    if provider == CUSTOM:
        return st.session_state.custom_base_url.strip() or secret("BASE_URL").strip()
    return PROVIDERS[provider]["base_url"]


def chat_completion(messages: list[dict], temperature: float = 0.3, max_tokens: int = 2000) -> str:
    key, base_url = get_api_key(), get_base_url()
    model = st.session_state.model_name.strip()
    if not key:
        raise LLMError("Add your API key in the sidebar first.")
    if not base_url:
        raise LLMError("Add a base URL for your custom provider in the sidebar.")
    if not model:
        raise LLMError("Enter a model name in the sidebar.")

    client = OpenAI(api_key=key, base_url=base_url, timeout=90.0)
    try:
        resp = client.chat.completions.create(
            model=model, messages=messages, temperature=temperature, max_tokens=max_tokens
        )
    except openai.AuthenticationError:
        raise LLMError("The API key was rejected. Check that it is correct and matches the selected provider.")
    except openai.RateLimitError:
        raise LLMError(
            "Rate limit or quota reached. Wait a minute and try again, or lower "
            "'Max source characters' in the sidebar."
        )
    except openai.NotFoundError:
        raise LLMError(f"The model '{model}' wasn't found for this provider. Check the model name.")
    except openai.BadRequestError as exc:
        raise LLMError(
            "The provider rejected the request — the sources may be too long for this model. "
            f"Try lowering 'Max source characters'. ({getattr(exc, 'message', exc)})"
        )
    except openai.APITimeoutError:
        raise LLMError("The request timed out. Please try again.")
    except openai.APIConnectionError:
        raise LLMError("Couldn't reach the provider. Check your internet connection and base URL.")
    except openai.APIStatusError as exc:
        if exc.status_code == 413:
            raise LLMError("The request was too large. Lower 'Max source characters' in the sidebar.")
        raise LLMError(f"The provider returned an error ({exc.status_code}). Please try again.")
    except Exception as exc:  # noqa: BLE001
        raise LLMError(f"Unexpected error: {exc}")

    content = (resp.choices[0].message.content or "").strip() if resp.choices else ""
    if not content:
        raise LLMError("The model returned an empty response. Please try again.")
    return content


def parse_json(text: str, expect: str = "array"):
    """json.loads with a regex fallback that strips code fences and chatter."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I).strip()
    try:
        return json.loads(cleaned, strict=False)
    except json.JSONDecodeError:
        pass
    patterns = (r"\[.*\]", r"\{.*\}") if expect == "array" else (r"\{.*\}", r"\[.*\]")
    for pattern in patterns:
        match = re.search(pattern, cleaned, flags=re.S)
        if match:
            try:
                return json.loads(match.group(0), strict=False)
            except json.JSONDecodeError:
                continue
    raise ValueError("No valid JSON found")


def json_completion(prompt: str, expect: str, max_tokens: int):
    """Ask for JSON; retry once at temperature 0 if parsing fails."""
    system = (
        "You are a precise study-material generator. Use ONLY the provided sources. "
        "Respond with valid JSON only — no markdown, no code fences, no commentary."
    )
    for attempt, temp in enumerate((0.3, 0.0)):
        raw = chat_completion(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            temperature=temp,
            max_tokens=max_tokens,
        )
        try:
            return parse_json(raw, expect)
        except ValueError:
            if attempt == 1:
                raise LLMError("The model didn't return valid JSON. Please try again.")
    raise LLMError("The model didn't return valid JSON. Please try again.")


def first_list(data):
    """Accept a bare list or a dict wrapping one."""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for value in data.values():
            if isinstance(value, list):
                return value
    return []


# ──────────────────────────────────────────────────────────────────────────────
# Generators
# ──────────────────────────────────────────────────────────────────────────────
def generate_briefing() -> dict:
    context, _ = build_context()
    prompt = f"""<sources>
{context}
</sources>

Create an executive study briefing grounded strictly in the sources above.
Return ONLY a JSON object with exactly these keys:
{{
  "summary": "3-4 concise sentences",
  "takeaways": [{{"lead": "short bold lead-in (2-5 words)", "detail": "one or two sentences"}}],
  "glossary": [{{"term": "...", "definition": "one sentence"}}],
  "followups": ["a thoughtful question the sources can answer"]
}}
Provide 6-8 takeaways, 6-10 glossary terms and 4-5 follow-up questions.
Use plain text only inside the strings (no markdown symbols)."""
    data = json_completion(prompt, "object", max_tokens=2500)
    if not isinstance(data, dict):
        raise LLMError("The briefing came back in an unexpected format. Please try again.")

    takeaways = []
    for t in data.get("takeaways") or []:
        if isinstance(t, dict):
            lead = str(t.get("lead") or t.get("title") or "").strip()
            detail = str(t.get("detail") or t.get("description") or "").strip()
        else:
            lead, detail = "", str(t).strip()
        if lead or detail:
            takeaways.append({"lead": lead, "detail": detail})

    glossary = []
    raw_gl = data.get("glossary") or []
    if isinstance(raw_gl, dict):
        raw_gl = [{"term": k, "definition": v} for k, v in raw_gl.items()]
    for g in raw_gl:
        if isinstance(g, dict):
            term = str(g.get("term") or "").strip()
            definition = str(g.get("definition") or "").strip()
            if term and definition:
                glossary.append({"term": term, "definition": definition})

    followups = [str(q).strip() for q in (data.get("followups") or []) if str(q).strip()]
    summary = str(data.get("summary") or "").strip()
    if not (summary or takeaways):
        raise LLMError("The briefing came back empty. Please try again.")
    return {"summary": summary, "takeaways": takeaways, "glossary": glossary, "followups": followups[:5]}


def generate_flashcards(count: int) -> list[dict]:
    context, _ = build_context()
    prompt = f"""<sources>
{context}
</sources>

Create exactly {count} flashcards that cover the breadth of the sources above.
Return ONLY a JSON array in this shape:
[{{"front": "a term, concept or question", "back": "a clear answer in 1-3 sentences"}}]
Base every card strictly on the sources. Plain text only."""
    data = json_completion(prompt, "array", max_tokens=2500)
    cards = []
    for item in first_list(data):
        if isinstance(item, dict):
            front = str(item.get("front") or "").strip()
            back = str(item.get("back") or "").strip()
            if front and back:
                cards.append({"front": front, "back": back})
    if not cards:
        raise LLMError("No valid flashcards were returned. Please try again.")
    return cards


LETTER_PREFIX = re.compile(r"^\(?[A-Da-d][\)\.\:]\s+")


def resolve_correct(correct: str, options: list[str]) -> int | None:
    """Map the model's correct_answer (letter or text) to an option index."""
    c = correct.strip()
    if re.fullmatch(r"\(?[A-Da-d]\)?\.?", c):
        idx = "abcd".index(c.strip("().").lower())
        return idx if idx < len(options) else None
    c_clean = LETTER_PREFIX.sub("", c).strip().lower()
    lowered = [o.lower() for o in options]
    if c_clean in lowered:
        return lowered.index(c_clean)
    for i, o in enumerate(lowered):
        if c_clean and (c_clean in o or o in c_clean):
            return i
    return None


def generate_quiz(count: int, difficulty: str) -> list[dict]:
    context, _ = build_context()
    guide = {
        "Foundational": "Test recall and basic understanding of key facts and definitions.",
        "Intermediate": "Test understanding and application; distractors should be plausible.",
        "Exam-Level": "Test analysis, comparison and multi-step reasoning; use subtle, tempting distractors.",
    }[difficulty]
    prompt = f"""<sources>
{context}
</sources>

Write exactly {count} multiple-choice questions at the "{difficulty}" level. {guide}
Return ONLY a JSON array in this shape:
[{{"question": "...", "options": ["...", "...", "...", "..."], "correct_answer": "must be identical to one of the options", "explanation": "1-3 sentences explaining why it is correct, referring to the source"}}]
Each question has exactly 4 options (no A/B/C/D prefixes). Base everything strictly on the sources. Plain text only."""
    data = json_completion(prompt, "array", max_tokens=3500)
    quiz = []
    for item in first_list(data):
        if not isinstance(item, dict):
            continue
        question = str(item.get("question") or "").strip()
        opts = item.get("options")
        if isinstance(opts, dict):
            opts = list(opts.values())
        if not question or not isinstance(opts, list) or len(opts) < 2:
            continue
        opts = [LETTER_PREFIX.sub("", str(o)).strip() for o in opts][:4]
        idx = resolve_correct(str(item.get("correct_answer") or ""), opts)
        if idx is None:
            continue
        answer = opts[idx]
        random.shuffle(opts)  # avoid positional patterns in the answer key
        quiz.append(
            {
                "question": question,
                "options": opts,
                "answer": answer,
                "explanation": str(item.get("explanation") or "").strip() or "No explanation provided.",
            }
        )
    if not quiz:
        raise LLMError("No valid quiz questions were returned. Please try again.")
    return quiz


def answer_question(question: str) -> str:
    context, _ = build_context()
    system = f"""You are My Notebook, a careful study companion. Answer using ONLY the source material between the <sources> tags.

Rules:
1. Ground every claim in the sources. Support key points with a short verbatim quote in "quotation marks" followed by its source label, e.g. (Source 1: Title).
2. If the sources do not contain the answer, say clearly: "I couldn't find that in your sources." Do not guess and do not use outside knowledge. You may suggest what kind of source would help.
3. Be concise and well organised: short paragraphs or bullet points.

<sources>
{context}
</sources>"""
    history = st.session_state.messages[-8:]
    messages = [{"role": "system", "content": system}] + history + [{"role": "user", "content": question}]
    return chat_completion(messages, temperature=0.2, max_tokens=1200)


def ready() -> bool:
    """Check that sources and credentials exist; show refined warnings otherwise."""
    if not st.session_state.sources:
        st.warning("Add at least one source in the sidebar first.")
        return False
    if not get_api_key():
        st.warning("Add your API key in the sidebar (Model & API key) to continue.")
        return False
    if not get_base_url():
        st.warning("Add a base URL for your custom provider in the sidebar.")
        return False
    return True


# ──────────────────────────────────────────────────────────────────────────────
# Callbacks
# ──────────────────────────────────────────────────────────────────────────────
def on_provider_change() -> None:
    st.session_state.model_name = PROVIDERS[st.session_state.provider]["model"]


def ask_followup(question: str) -> None:
    st.session_state.pending_question = question


def card_next() -> None:
    n = len(st.session_state.cards)
    if n:
        st.session_state.card_idx = (st.session_state.card_idx + 1) % n
        st.session_state.card_flipped = False


def card_prev() -> None:
    n = len(st.session_state.cards)
    if n:
        st.session_state.card_idx = (st.session_state.card_idx - 1) % n
        st.session_state.card_flipped = False


def card_flip() -> None:
    st.session_state.card_flipped = not st.session_state.card_flipped


def card_shuffle() -> None:
    random.shuffle(st.session_state.cards)
    st.session_state.card_idx = 0
    st.session_state.card_flipped = False


def submit_quiz() -> None:
    qid = st.session_state.quiz_id
    st.session_state.quiz_answers = {
        i: st.session_state.get(f"quiz_{qid}_q_{i}") for i in range(len(st.session_state.quiz))
    }
    st.session_state.quiz_submitted = True


def retake_quiz() -> None:
    for q in st.session_state.quiz:
        random.shuffle(q["options"])
    st.session_state.quiz_id += 1
    st.session_state.quiz_submitted = False
    st.session_state.quiz_answers = {}


def new_quiz() -> None:
    st.session_state.quiz = []
    st.session_state.quiz_id += 1
    st.session_state.quiz_submitted = False
    st.session_state.quiz_answers = {}


def clear_chat() -> None:
    st.session_state.messages = []


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar — sources
# ──────────────────────────────────────────────────────────────────────────────
def render_sidebar() -> None:
    with st.sidebar:
        st.markdown(
            '<div class="brand">My Notebook</div><div class="brand-sub">Sources</div>',
            unsafe_allow_html=True,
        )

        with st.expander("Model & API key", expanded=not get_api_key()):
            st.selectbox("Provider", list(PROVIDERS), key="provider", on_change=on_provider_change)
            st.text_input(
                "API key",
                type="password",
                key="api_key_input",
                placeholder="Paste your key (kept in this session only)",
            )
            if not st.session_state.api_key_input and secret("API_KEY"):
                st.caption("Using the key stored in app secrets.")
            st.text_input("Model", key="model_name")
            if st.session_state.provider == CUSTOM:
                st.text_input("Base URL", key="custom_base_url", placeholder="https://your-provider.com/v1")
            st.number_input(
                "Max source characters sent to the model",
                min_value=4000,
                max_value=300000,
                step=2000,
                key="max_chars",
                help="Free tiers have small per-minute token limits. Lower this if you hit rate-limit errors.",
            )

        st.markdown('<div class="section-label">Add a source</div>', unsafe_allow_html=True)
        mode = st.radio(
            "Source type",
            ["Paste notes", "YouTube link"],
            horizontal=True,
            label_visibility="collapsed",
            key="add_mode",
        )

        if mode == "Paste notes":
            with st.form("notes_form", clear_on_submit=True):
                title = st.text_input(
                    "Title",
                    placeholder="e.g. Lecture 4 — Network Security",
                )
                body = st.text_area(
                    "Notes",
                    height=180,
                    placeholder="Paste lecture notes, an article, or study material here…",
                )
                submitted = st.form_submit_button("Add notes")
            if submitted:
                cleaned_body = body.strip()
                if not cleaned_body:
                    st.warning("No text detected in Notes — paste or type your material, then click Add notes.")
                elif word_count(cleaned_body) < 5:
                    st.warning("Please enter at least 5 words so there is enough context to study.")
                else:
                    clean_title = title.strip() or f"Notes {st.session_state.src_counter + 1}"
                    add_source("Notes", clean_title, cleaned_body)
                    st.success(f'Added "{clean_title}" ({word_count(cleaned_body):,} words).')
        else:
            with st.form("yt_form", clear_on_submit=True):
                url = st.text_input("YouTube URL", placeholder="https://www.youtube.com/watch?v=…")
                submitted = st.form_submit_button("Fetch transcript")
            if submitted:
                handle_youtube(url)

        render_source_list()


def handle_youtube(url: str) -> None:
    if not url.strip():
        st.warning("Paste a YouTube link first.")
        return
    video_id = extract_video_id(url)
    if not video_id:
        st.error("That doesn't look like a valid YouTube link (watch, youtu.be or shorts).")
        return
    if any(s["video_id"] == video_id for s in st.session_state.sources):
        st.warning("That video is already in your workspace.")
        return
    with st.spinner("Fetching transcript…"):
        try:
            text = fetch_transcript(video_id)
        except Exception as exc:  # noqa: BLE001
            st.error(friendly_transcript_error(exc))
            return
        title, channel = fetch_video_meta(video_id)
    if word_count(text) < 20:
        st.warning("The transcript was empty or too short to use.")
        return
    title = title or f"YouTube video {video_id}"
    add_source("YouTube", title, text, video_id=video_id, meta=channel)
    st.markdown(
        f'<span class="badge ok">✓ Transcript ready · {word_count(text):,} words</span>',
        unsafe_allow_html=True,
    )


def render_source_list() -> None:
    sources = st.session_state.sources
    st.markdown('<div class="section-label">Active sources</div>', unsafe_allow_html=True)
    if not sources:
        st.caption("Nothing here yet — add notes or a YouTube link above.")
        return
    for s in sources:
        col_a, col_b = st.columns([5, 1])
        with col_a:
            icon = "▶" if s["kind"] == "YouTube" else "✎"
            extra = f" · {esc(s['meta'])}" if s["meta"] else ""
            st.markdown(
                f'<div class="src"><div class="src-title">{icon} {esc(s["title"])}</div>'
                f'<div class="src-meta">{s["kind"]} · {s["words"]:,} words · {s["chars"]:,} chars{extra}</div></div>',
                unsafe_allow_html=True,
            )
        with col_b:
            st.button("✕", key=f"rm_{s['id']}", on_click=remove_source, args=(s["id"],), help="Remove this source")

    total_words = sum(s["words"] for s in sources)
    total_chars = sum(s["chars"] for s in sources)
    st.caption(f"{len(sources)} source{'s' if len(sources) != 1 else ''} · {total_words:,} words")
    if total_chars > int(st.session_state.max_chars):
        st.caption("Sources exceed the character limit, so text is trimmed proportionally when sent to the model.")
    st.button("Clear Workspace", key="clear_ws", on_click=clear_workspace)


# ──────────────────────────────────────────────────────────────────────────────
# Tab 1 — Overview & Briefing
# ──────────────────────────────────────────────────────────────────────────────
def briefing_markdown(b: dict) -> str:
    lines = ["# Study Briefing", "", "## Executive Summary", b["summary"], "", "## Key Takeaways & Core Concepts"]
    lines += [f"- **{t['lead']}** {t['detail']}".replace("**** ", "") for t in b["takeaways"]]
    lines += ["", "## Glossary"] + [f"- **{g['term']}**: {g['definition']}" for g in b["glossary"]]
    lines += ["", "## Suggested Follow-Up Questions"] + [f"- {q}" for q in b["followups"]]
    return "\n".join(lines)


def tab_briefing() -> None:
    st.markdown(
        '<div class="tab-intro">A grounded study guide built only from your sources.</div>',
        unsafe_allow_html=True,
    )
    label = "Regenerate Briefing" if st.session_state.briefing else "Generate Briefing"
    if st.button(label, key="gen_brief"):
        if ready():
            with st.spinner("Reading your sources..."):
              try:
                    st.session_state.briefing = generate_briefing()
                except LLMError as exc:
                    st.error(str(exc))

    b = st.session_state.briefing
    if not b:
        return

    if b["summary"]:
        st.markdown(
            f'<div class="card"><div class="section-label">Executive Summary</div>'
            f'<p class="lede">{esc(b["summary"])}</p></div>',
            unsafe_allow_html=True,
        )
    if b["takeaways"]:
        items = "".join(
            f"<li>{('<strong>' + esc(t['lead']) + '</strong> ') if t['lead'] else ''}{esc(t['detail'])}</li>"
            for t in b["takeaways"]
        )
        st.markdown(
            f'<div class="card"><div class="section-label">Key Takeaways &amp; Core Concepts</div>'
            f'<ul class="takeaways">{items}</ul></div>',
            unsafe_allow_html=True,
        )
    if b["glossary"]:
        items = "".join(
            f'<div class="gl-item"><span class="gl-term">{esc(g["term"])}</span>'
            f'<span class="gl-def">{esc(g["definition"])}</span></div>'
            for g in b["glossary"]
        )
        st.markdown(
            f'<div class="card"><div class="section-label">Glossary of Important Terms</div>'
            f'<div class="glossary">{items}</div></div>',
            unsafe_allow_html=True,
        )
    if b["followups"]:
        st.markdown('<div class="section-label">Suggested Follow-Up Questions</div>', unsafe_allow_html=True)
        st.caption("Click a question — the answer lands in the Source Chat tab.")
        for i, q in enumerate(b["followups"]):
            st.button(q, key=f"fu_{i}", on_click=ask_followup, args=(q,))
    st.download_button(
        "Download briefing (.md)",
        data=briefing_markdown(b),
        file_name="study-briefing.md",
        mime="text/markdown",
        key="dl_brief",
    )


# ──────────────────────────────────────────────────────────────────────────────
# Tab 2 — Flashcards
# ──────────────────────────────────────────────────────────────────────────────
def tab_flashcards() -> None:
    st.markdown(
        '<div class="tab-intro">Flip through cards drawn from your sources.</div>',
        unsafe_allow_html=True,
    )
    count = st.select_slider("Number of cards", options=[5, 10, 15], value=10, key="card_count")
    label = "Regenerate Flashcards" if st.session_state.cards else "Generate Flashcards"
    if st.button(label, key="gen_cards"):
        if ready():
            with st.spinner("Writing your flashcards…"):
                try:
                    st.session_state.cards = generate_flashcards(count)
                    st.session_state.card_idx = 0
                    st.session_state.card_flipped = False
                except LLMError as exc:
                    st.error(str(exc))

    cards = st.session_state.cards
    if not cards:
        return
    n = len(cards)
    idx = min(st.session_state.card_idx, n - 1)
    flipped = st.session_state.card_flipped
    card = cards[idx]

    st.markdown(
        f'<div class="progress-row"><span>Card {idx + 1} of {n}</span>'
        f'<span>{"Answer" if flipped else "Question"}</span></div>'
        f'<div class="bar"><div style="width:{(idx + 1) / n * 100:.0f}%"></div></div>',
        unsafe_allow_html=True,
    )
    side = "back" if flipped else "front"
    tag = "Answer" if flipped else "Term / Question"
    text = card["back"] if flipped else card["front"]
    st.markdown(
        f'<div class="flash flash-{side}"><div class="flash-tag">{tag}</div>'
        f'<div class="flash-text">{esc(text)}</div></div>',
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.button("← Previous", key="card_prev", on_click=card_prev)
    c2.button("Flip Card", key="card_flip", on_click=card_flip)
    c3.button("Next →", key="card_next", on_click=card_next)
    c4.button("Shuffle Deck", key="card_shuffle", on_click=card_shuffle)


# ──────────────────────────────────────────────────────────────────────────────
# Tab 3 — Practice Quiz
# ──────────────────────────────────────────────────────────────────────────────
def render_quiz_form() -> None:
    quiz, qid = st.session_state.quiz, st.session_state.quiz_id
    with st.form(f"quiz_form_{qid}"):
        for i, q in enumerate(quiz):
            st.markdown(f'<div class="q-num">Question {i + 1} of {len(quiz)}</div>', unsafe_allow_html=True)
            st.radio(q["question"], q["options"], index=None, key=f"quiz_{qid}_q_{i}")
        st.form_submit_button("Submit Quiz", on_click=submit_quiz)


def render_quiz_results() -> None:
    quiz, answers = st.session_state.quiz, st.session_state.quiz_answers
    score = sum(1 for i, q in enumerate(quiz) if answers.get(i) == q["answer"])
    pct = round(100 * score / len(quiz))
    if pct >= 90:
        msg = "Outstanding command of the material."
    elif pct >= 70:
        msg = "Strong work — a little polish and you're there."
    elif pct >= 50:
        msg = "A solid foundation — review the explanations below."
    else:
        msg = "Worth another pass — the explanations below will help."
    st.markdown(
        f'<div class="score"><div class="score-num">{score} / {len(quiz)} — {pct}%</div>'
        f'<div class="score-msg">{msg}</div></div>',
        unsafe_allow_html=True,
    )

    for i, q in enumerate(quiz):
        chosen = answers.get(i)
        right = chosen == q["answer"]
        opts_html = ""
        for opt in q["options"]:
            cls, tag = "", ""
            if opt == q["answer"]:
                cls, tag = "correct", "<small>✓ Correct</small>"
            elif opt == chosen:
                cls, tag = "wrong", "<small>Your answer</small>"
            opts_html += f'<div class="opt {cls}">{tag}{esc(opt)}</div>'
        if chosen is None:
            opts_html += '<div class="src-meta">You skipped this question.</div>'
        st.markdown(
            f'<div class="qcard {"right" if right else "miss"}">'
            f'<div class="q-num" style="margin-top:0">Question {i + 1}</div>'
            f'<div class="qtext">{esc(q["question"])}</div>{opts_html}'
            f'<div class="explain"><strong>Why:</strong> {esc(q["explanation"])}</div></div>',
            unsafe_allow_html=True,
        )

    c1, c2, _ = st.columns([1, 1, 2])
    c1.button("Retake This Quiz", key="quiz_retake", on_click=retake_quiz)
    c2.button("Generate New Quiz", key="quiz_new", on_click=new_quiz)


def tab_quiz() -> None:
    st.markdown(
        '<div class="tab-intro">Test yourself, then review every explanation.</div>',
        unsafe_allow_html=True,
    )
    if not st.session_state.quiz:
        c1, c2 = st.columns(2)
        difficulty = c1.selectbox("Difficulty", ["Foundational", "Intermediate", "Exam-Level"], index=1, key="quiz_diff")
        count = c2.radio("Questions", [5, 10], horizontal=True, key="quiz_count")
        if st.button("Generate Quiz", key="gen_quiz"):
            if ready():
                with st.spinner("Drafting your questions…"):
                    try:
                        st.session_state.quiz = generate_quiz(count, difficulty)
                        st.session_state.quiz_id += 1
                        st.session_state.quiz_submitted = False
                        st.session_state.quiz_answers = {}
                        st.rerun()
                    except LLMError as exc:
                        st.error(str(exc))
        return

    if st.session_state.quiz_submitted:
        render_quiz_results()
    else:
        render_quiz_form()


# ──────────────────────────────────────────────────────────────────────────────
# Tab 4 — Source Chat
# ──────────────────────────────────────────────────────────────────────────────
def process_pending_question() -> None:
    """Answer a follow-up clicked in the briefing, regardless of the active tab."""
    question = st.session_state.pending_question
    if not question:
        return
    st.session_state.pending_question = None
    if not ready():
        return
    with st.spinner("Searching your sources…"):
        try:
            answer = answer_question(question)
        except LLMError as exc:
            st.error(str(exc))
            return
    st.session_state.messages += [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
    st.toast("Answer added to the Source Chat tab.")


def tab_chat() -> None:
    st.markdown(
        '<div class="tab-intro">Answers come only from your sources, with quotes where possible.</div>',
        unsafe_allow_html=True,
    )
    if not st.session_state.sources:
        st.info("Add a source in the sidebar to start chatting.")

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])

    prompt = st.chat_input("Ask anything about your sources…", key="chat_box")
    if prompt:
        if not ready():
            return
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                try:
                    answer = answer_question(prompt)
                except LLMError as exc:
                    st.error(str(exc))
                    return
            st.markdown(answer)
        st.session_state.messages += [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ]

    if st.session_state.messages:
        st.button("Clear chat", key="clear_chat_btn", on_click=clear_chat)


# ──────────────────────────────────────────────────────────────────────────────
# Main layout
# ──────────────────────────────────────────────────────────────────────────────
render_sidebar()

st.markdown(
    '<div class="hero"><div class="eyebrow">Study Studio</div>'
    '<div class="hero-title">My Notebook</div>'
    '<div class="hero-sub">Turn notes and lectures into briefings, flashcards and quizzes — '
    "then ask your sources anything.</div></div>",
    unsafe_allow_html=True,
)

_sources = st.session_state.sources
if _sources:
    badges = "".join(
        f'<span class="badge">{"▶" if s["kind"] == "YouTube" else "✎"} {esc(s["title"][:40])}</span>'
        for s in _sources
    )
    st.markdown(badges, unsafe_allow_html=True)
else:
    st.markdown(
        '<div class="card empty"><div class="section-label">Getting started</div>'
        '<p class="lede">Paste notes or a YouTube link in the sidebar to begin.</p></div>',
        unsafe_allow_html=True,
    )

process_pending_question()

tab1, tab2, tab3, tab4 = st.tabs(
    ["Overview & Briefing", "Interactive Flashcards", "Practice Quiz", "Source Chat (Q&A)"]
)
with tab1:
    tab_briefing()
with tab2:
    tab_flashcards()
with tab3:
    tab_quiz()
with tab4:
    tab_chat()
