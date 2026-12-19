import os
import sys
import time
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ClientError, ServerError
from pydantic import BaseModel

sys.path.append(str(Path(__file__).resolve().parent.parent))
from services.file_parser import extract_resume_text

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

FALLBACK_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-2.5-pro",
]


class InterviewPlan(BaseModel):
    candidate_name: str
    technical_questions: list[str]
    project_deep_dive_questions: list[str]
    behavioral_questions: list[str]
    focus_areas_to_verify: list[str]


def generate_interview_questions(job_description: str, resume_text: str) -> InterviewPlan:
    prompt = f"""
    You are a senior hiring manager and technical interviewer.
    Create targeted interview questions based on the Job Description and candidate's Resume.
- Provide 3-4 practical technical questions aligned with required and listed skills.
- Provide 2-3 questions probing real experience or projects mentioned in the resume.
- Provide 2 behavioral/ownership questions.
- Highlight key areas or gaps to verify during the interview.

    JOB DESCRIPTION:
    {job_description}

    RESUME:
    {resume_text}
    """

    last_error = None
    for model_name in FALLBACK_MODELS:
        try:
            print(f"Trying model: {model_name}...")
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": InterviewPlan,
                },
            )
            return InterviewPlan.model_validate_json(response.text)
        except (ClientError, ServerError) as e:
            print(f"{model_name} failed ({type(e).__name__}), switching to next model...")
            last_error = e
            time.sleep(1)

    raise RuntimeError(f"Quota or availability issue across models: {last_error}")


def generate_questions_from_file(job_description: str, file_path: str) -> InterviewPlan:
    resume_text = extract_resume_text(file_path)
    return generate_interview_questions(job_description, resume_text)


if __name__ == "__main__":
    sample_jd = """
    Hiring: Junior Python Backend Developer
    Requirements: Python, FastAPI or Flask, REST APIs, SQL, Git.
    Bonus: Docker, AWS or cloud knowledge.
    """

    plan = generate_questions_from_file(sample_jd, "sample_data/test_cv.txt")
    print(plan.model_dump_json(indent=2))