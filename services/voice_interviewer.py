import io
import os
from dotenv import load_dotenv
from gtts import gTTS
from google import genai
from google.genai import types
from pydantic import BaseModel

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

VOICE_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]

class VoiceAnswerEvaluation(BaseModel):
    score: int
    strengths: str
    improvements: str
    next_question: str


def text_to_speech_mp3(text: str, lang: str = "en") -> bytes:
    buf = io.BytesIO()
    tts = gTTS(text=text, lang=lang)
    tts.write_to_fp(buf)
    buf.seek(0)
    return buf.read()


def evaluate_voice_answer(
    job_title: str,
    question: str,
    audio_bytes: bytes,
    mime_type: str = "audio/wav",
) -> VoiceAnswerEvaluation:
    prompt = f"""
You are a technical interviewer for the role: {job_title}.
Question asked to the candidate: "{question}"

Listen to the candidate's audio answer and evaluate it clearly and fairly.
Return JSON matching the schema:
- score: integer from 0 to 100
- strengths: concise summary of what the candidate answered well
- improvements: concise areas to improve or clarify
- next_question: one relevant follow-up or next interview question
"""

    last_error = None
    for model_name in VOICE_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                    prompt,
                ],
                config={
                    "response_mime_type": "application/json",
                    "response_schema": VoiceAnswerEvaluation,
                },
            )
            if response.parsed is not None:
                return response.parsed
            return VoiceAnswerEvaluation.model_validate_json(response.text)
        except Exception as exc:
            last_error = exc
            continue

    raise RuntimeError(f"Voice answer evaluation failed: {last_error}")