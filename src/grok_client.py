"""
Simple Grok API client (xAI).
Set XAI_API_KEY in your environment or .env file.
"""

import os
import httpx
from typing import List, Dict, Optional
from dotenv import load_dotenv

load_dotenv()


class GrokClient:
    def __init__(self, api_key: Optional[str] = None, model: str = "grok-4"):
        self.api_key = api_key or os.getenv("XAI_API_KEY")
        self.model = model
        self.base_url = "https://api.x.ai/v1"

        if not self.api_key:
            print("⚠️  XAI_API_KEY not found. Grok calls will fail until you set it.")

    def chat(self, messages: List[Dict], temperature: float = 0.3) -> str:
        if not self.api_key:
            return "Error: XAI_API_KEY is missing. Please set it in .env"

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature
        }

        try:
            with httpx.Client(timeout=60.0) as client:
                resp = client.post(f"{self.base_url}/chat/completions", json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                return data["choices"][0]["message"]["content"]
        except Exception as e:
            return f"Grok API Error: {str(e)}"
