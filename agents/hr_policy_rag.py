import math
import os
import re
import time
from dotenv import load_dotenv
from google import genai
from google.genai.errors import ClientError, ServerError
from pydantic import BaseModel

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

EMBEDDING_MODEL = "gemini-embedding-001"
FALLBACK_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-2.5-pro",
]


class PolicyAnswer(BaseModel):
    answer: str
    referenced_excerpts: list[str]
    policy_gap_note: str | None = None


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    cleaned = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(cleaned):
        end = min(len(cleaned), start + chunk_size)
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(cleaned):
            break
        start += step
    return chunks


def _cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def _keyword_score(query: str, chunk: str) -> float:
    q_tokens = set(re.findall(r"\w+", query.lower()))
    c_tokens = set(re.findall(r"\w+", chunk.lower()))
    if not q_tokens or not c_tokens:
        return 0.0
    return len(q_tokens & c_tokens) / len(q_tokens)


def embed_texts(texts: list[str]) -> list[list[float]] | None:
    if not texts:
        return []
    try:
        res = client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=texts,
        )
        return [emb.values for emb in res.embeddings]
    except (ClientError, ServerError):
        return None


def retrieve_top_chunks(
    question: str,
    chunks: list[str],
    chunk_embeddings: list[list[float]] | None,
    top_k: int = 4,
) -> list[tuple[int, str]]:
    if not chunks:
        return []

    scored: list[tuple[float, int, str]] = []
    q_emb_list = embed_texts([question]) if chunk_embeddings else None
    q_vec = q_emb_list[0] if q_emb_list else None

    for idx, chunk in enumerate(chunks):
        if q_vec and chunk_embeddings and idx < len(chunk_embeddings):
            score = _cosine_similarity(q_vec, chunk_embeddings[idx])
        else:
            score = _keyword_score(question, chunk)
        scored.append((score, idx, chunk))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [(idx, chunk) for _, idx, chunk in scored[:top_k]]


def ask_hr_policy(
    question: str,
    chunks: list[str],
    chunk_embeddings: list[list[float]] | None,
    top_k: int = 4,
) -> PolicyAnswer:
    top_chunks = retrieve_top_chunks(question, chunks, chunk_embeddings, top_k=top_k)
    context_block = "\n\n---\n\n".join(
        [f"[Chunk {idx + 1}]\n{text}" for idx, text in top_chunks]
    )

    prompt = f"""
    You are an accurate HR Policy Assistant.
    Answer the user's question strictly using the provided HR policy excerpts.
    - If the policy clearly covers the answer, state it clearly and concisely.
    - Include exact short quotes or key policy lines in `referenced_excerpts`.
    - If the provided policy excerpts do not contain enough detail to answer fully, set `policy_gap_note` explaining what is missing instead of guessing.

    HR POLICY EXCERPTS:
    {context_block}

    QUESTION:
    {question}
    """

    last_error = None
    for model_name in FALLBACK_MODELS:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={
                    "response_mime_type": "application/json",
                    "response_schema": PolicyAnswer,
                },
            )
            return PolicyAnswer.model_validate_json(response.text)
        except (ClientError, ServerError) as e:
            last_error = e
            time.sleep(1)

    raise RuntimeError(f"Quota or availability issue across models: {last_error}")