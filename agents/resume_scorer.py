import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ServerError
from pydantic import BaseModel

# Project root ko path mein add karein taake services import ho sake
sys.path.append(str(Path(__file__).resolve().parent.parent))
from services.file_parser import extract_resume_text

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

FALLBACK_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-2.5-pro",
]


class CandidateScore(BaseModel):
    candidate_name: str
    score_out_of_100: int
    matched_skills: list[str]
    missing_skills: list[str]
    red_flags: list[str]
    summary: str


def score_resume(job_description: str, resume_text: str) -> CandidateScore:
    prompt = f"""
    You are an expert technical and HR recruiter.
    Evaluate the candidate's resume against the given Job Description (JD).
    Be fair, objective, and strict.
- Give a score from 0 to 100 based on skill match, experience, and project relevance.
- List matched skills and missing skills clearly.
- Note any red flags (e.g., missing core requirements, unexplained gaps, unclear experience).
- Write a concise 2-line summary.

    JOB DESCRIPTION:
    {job_description}

    RESUME:
    {resume_text}
    """

    last_error = None
    for model_name in FALLBACK_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": CandidateScore,
                },
            )
            return CandidateScore.model_validate_json(response.text)
        except ServerError as e:
            last_error = e
            time.sleep(1)

    raise RuntimeError(f"All fallback models are temporarily busy: {last_error}")


def score_resume_file(job_description: str, file_path: str) -> CandidateScore:
    resume_text = extract_resume_text(file_path)
    return score_resume(job_description, resume_text)


if __name__ == "__main__":
    sample_jd = """
    Hiring: Junior Python Backend Developer
    Requirements: Python, FastAPI or Flask, REST APIs, SQL, Git.
    Bonus: Docker, AWS or cloud knowledge.
    """

    result = score_resume_file(sample_jd, "sample_data/test_cv.txt")
    print(result.model_dump_json(indent=2))