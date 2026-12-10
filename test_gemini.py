import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    print("API KEY NOT FOUND!")
    exit()

print("Connecting to Gemini...")

client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(
        timeout=15000
    )
)

try:
    start = time.time()

    print("Sending request...")

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents="Say Hello in one sentence."
    )

    print("\nSUCCESS!")
    print(response.text)
    print(f"\nTime taken: {time.time() - start:.2f} seconds")

except Exception as e:
    print("\nGEMINI ERROR:")
    print(str(e))