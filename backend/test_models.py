import google.generativeai as genai

import os

# DO NOT COMMIT YOUR ACTUAL API KEY
API_KEY = os.getenv("gemini_api_key", "YOUR_API_KEY_HERE")

genai.configure(api_key=API_KEY)

print("Fetching available models...")
try:
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(f"- {m.name}")
except Exception as e:
    print(f"Error: {e}")