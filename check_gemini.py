"""Run:  python check_gemini.py      -> tells you exactly why your Gemini key/model fails."""
import os
import sys
from pathlib import Path

from dotenv import dotenv_values, load_dotenv

ENV_PATH = Path(__file__).resolve().parent / ".env"


def mask(key):
    return "(not set)" if not key else (key[:4] + "…" + key[-4:] if len(key) > 8 else "***")


print(f"Python {sys.version.split()[0]}")
try:
    from google import genai
    from google.genai import types
    import importlib.metadata as md
    print("google-genai", md.version("google-genai"))
except ImportError:
    sys.exit("✗ google-genai is not installed.  Run: pip install -U google-genai")

os_key = os.environ.get("GEMINI_API_KEY")
file_key = (dotenv_values(ENV_PATH).get("GEMINI_API_KEY") or "").strip() if ENV_PATH.exists() else None
print(f"\n.env file       : {'found' if ENV_PATH.exists() else '✗ NOT FOUND at ' + str(ENV_PATH)}")
print(f"key in .env     : {mask(file_key)}")
print(f"key in OS env   : {mask(os_key)}")
if os_key and file_key and os_key.strip() != file_key:
    print("⚠ Your OS environment has a DIFFERENT GEMINI_API_KEY than .env. Old code ignored .env in this case "
          "(load_dotenv without override=True). New main.py uses .env – but delete the stale OS variable too.")
for var in ("GOOGLE_API_KEY",):
    if os.environ.get(var):
        print(f"⚠ {var} is also set; the SDK may prefer it if you ever create Client() without api_key.")

load_dotenv(ENV_PATH, override=True)
key = os.getenv("GEMINI_API_KEY", "").strip().strip("'\"")
model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip()
if not key:
    sys.exit("✗ GEMINI_API_KEY is empty. Get one at https://aistudio.google.com/apikey and put it in .env")
if not key.startswith("AIza"):
    print("⚠ Key does not start with 'AIza' – make sure you copied a Gemini key, not another service's.")

client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=30000))

print("\n1) Listing models your key can use …")
try:
    names = [m.name.replace("models/", "") for m in client.models.list()
             if "generateContent" in (getattr(m, "supported_actions", None) or ["generateContent"])]
    print(f"   ✓ key accepted, {len(names)} models. Examples: {', '.join(sorted(names)[:8])}")
    if model not in names:
        print(f"   ✗ GEMINI_MODEL='{model}' is NOT in your list → set GEMINI_MODEL to one of the names above.")
    else:
        print(f"   ✓ model '{model}' is available")
except Exception as exc:
    print(f"   ✗ {type(exc).__name__}: {exc}")
    low = str(exc).lower()
    if "api key not valid" in low or "api_key_invalid" in low:
        print("   → Key is wrong/expired/deleted. Create a new one in AI Studio.")
    elif "leaked" in low:
        print("   → Google disabled the key because it was published (GitHub?). Create a new one.")
    elif "permission" in low or "403" in low:
        print("   → Key restrictions, API not enabled, or unsupported region.")
    elif "connect" in low or "name resolution" in low:
        print("   → No internet / proxy / firewall problem.")
    sys.exit(1)

print("\n2) Test generation …")
try:
    r = client.models.generate_content(
        model=model, contents="Reply with exactly: OK",
        config=types.GenerateContentConfig(max_output_tokens=256, temperature=0))
    cand = (r.candidates or [None])[0]
    print(f"   text           : {r.text!r}")
    print(f"   finish_reason  : {getattr(cand, 'finish_reason', None)}")
    um = getattr(r, "usage_metadata", None)
    if um:
        print(f"   tokens         : prompt={um.prompt_token_count} output={um.candidates_token_count} "
              f"thinking={getattr(um, 'thoughts_token_count', None)}")
    if not r.text:
        print("   ✗ Empty text. With small max_output_tokens, 'thinking' can eat the whole budget "
              "(the old code used 500). Raise GEMINI_MAX_OUTPUT_TOKENS or set GEMINI_THINKING_LEVEL=low.")
    else:
        print("\n✓ Everything works. If the app still fails, restart it and check the terminal log.")
except Exception as exc:
    print(f"   ✗ {type(exc).__name__}: {exc}")
    sys.exit(1)
