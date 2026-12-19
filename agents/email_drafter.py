import os
import time
from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError, ClientError, ServerError
from pydantic import BaseModel

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

FALLBACK_MODELS = [
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-2.5-pro",
]


class EmailDraft(BaseModel):
    decision: str
    subject_line: str
    email_body: str


def _is_retryable_quota_or_server_error(exc: Exception) -> bool:
    if isinstance(exc, ServerError):
        return True
    if isinstance(exc, (ClientError, APIError)):
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if code in (429, 503):
            return True
    msg = str(exc)
    return any(
        token in msg
        for token in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE")
    )


def draft_candidate_email(
    candidate_name: str,
    job_title: str,
    score: int,
    summary: str,
    missing_skills: list[str],
    passing_score: int = 70,
) -> EmailDraft:
    status = "SHORTLISTED_FOR_INTERVIEW" if score >= passing_score else "REJECTED"

    prompt = f"""
    You are an empathetic, professional HR Recruiter.
    Write an email to the candidate based on their evaluation status.

- Candidate Name: {candidate_name}
- Job Title: {job_title}
- Status: {status} (Score: {score}/100)
- Evaluation Summary: {summary}
- Missing Skills: {", ".join(missing_skills) if missing_skills else "None"}

    Rules:
- If SHORTLISTED_FOR_INTERVIEW: Congratulate them warmly, mention one strength from the summary, and ask for their availability for a 30-minute technical interview.
- If REJECTED: Thank them sincerely for applying, keep the tone respectful and encouraging without sounding harsh, and wish them success.
- Keep the email concise, clear, and ready to send.
    """

    last_error = None
    for model_name in FALLBACK_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": EmailDraft,
                },
            )
            if response.parsed is not None:
                return response.parsed
            return EmailDraft.model_validate_json(response.text)
        except Exception as e:
            if _is_retryable_quota_or_server_error(e):
                last_error = e
                time.sleep(1)
                continue
            raise

    raise RuntimeError(f"All fallback models failed for email drafting: {last_error}")


if __name__ == "__main__":
    draft = draft_candidate_email(
        candidate_name="Sara Ahmed",
        job_title="Junior Python Backend Developer",
        score=95,
        summary="Strong match with 2 years of FastAPI, PostgreSQL, Docker, and AWS experience.",
        missing_skills=[],
    )
    print(draft.model_dump_json(indent=2))