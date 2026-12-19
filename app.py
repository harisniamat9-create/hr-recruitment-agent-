import io
import os
import sys
import tempfile
from pathlib import Path
import pandas as pd
import streamlit as st

sys.path.append(str(Path(__file__).resolve().parent))
from services.file_parser import extract_resume_text
from agents.resume_scorer import score_resume
from agents.interview_question_generator import generate_interview_questions
from agents.email_drafter import draft_candidate_email
from agents.hr_policy_rag import ask_hr_policy, chunk_text, embed_texts
from services.voice_interviewer import evaluate_voice_answer, text_to_speech_mp3

st.set_page_config(
    page_title="HR Agent Workspace",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stHeader"],
        .main {
            background-color: #F8FAFC !important;
            color: #0F172A !important;
        }
        [data-testid="stSidebar"] {
            background-color: #FFFFFF !important;
            border-right: 1px solid #E2E8F0 !important;
        }
        [data-testid="stSidebar"] * {
            color: #0F172A !important;
        }
        [data-testid="stSidebar"] .stButton > button {
            width: 100%;
            justify-content: flex-start;
            background: transparent !important;
            color: #334155 !important;
            border: none !important;
            border-radius: 999px;
            padding: 0.55rem 0.9rem;
            font-weight: 500;
            text-align: left;
        }
        [data-testid="stSidebar"] .stButton > button:hover {
            background-color: #EFF6FF !important;
            color: #1D4ED8 !important;
        }
        .block-container {
            max-width: 860px;
            padding-top: 2rem;
            padding-bottom: 4rem;
        }
        .gemini-title {
            font-size: 1.7rem;
            font-weight: 700;
            color: #0F172A !important;
            letter-spacing: -0.02em;
            margin-bottom: 0.25rem;
        }
        .gemini-sub {
            color: #475569 !important;
            font-size: 0.92rem;
            margin-bottom: 1.2rem;
        }
        label, p, span, .stMarkdown, [data-testid="stWidgetLabel"] p {
            color: #0F172A !important;
        }
        div[data-testid="stTextInput"] input,
        div[data-testid="stTextArea"] textarea,
        div[data-testid="stSelectbox"] > div > div {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 14px !important;
            color: #0F172A !important;
        }
        div[data-testid="stTextInput"] input:focus,
        div[data-testid="stTextArea"] textarea:focus {
            border-color: #1D4ED8 !important;
            box-shadow: 0 0 0 2px rgba(29, 78, 216, 0.14) !important;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: #FFFFFF !important;
            border: 1.5px dashed #93C5FD !important;
            border-radius: 14px !important;
            color: #0F172A !important;
        }
        [data-testid="stFileUploaderDropzone"] button {
            background-color: #EFF6FF !important;
            color: #1D4ED8 !important;
            border: 1px solid #BFDBFE !important;
            border-radius: 999px !important;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 6px;
            border-bottom: 1px solid #E2E8F0 !important;
        }
        .stTabs [data-baseweb="tab"] {
            background: transparent !important;
            color: #475569 !important;
            border-radius: 999px;
            padding: 0.45rem 0.95rem;
            font-weight: 500;
        }
        .stTabs [aria-selected="true"] {
            background-color: #DBEAFE !important;
            color: #1D4ED8 !important;
        }
        .stButton > button[kind="primary"] {
            background-color: #1D4ED8 !important;
            color: #FFFFFF !important;
            border: 1px solid #1D4ED8 !important;
            border-radius: 999px !important;
            font-weight: 600;
        }
        .stButton > button[kind="primary"]:hover {
            background-color: #1E40AF !important;
            border-color: #1E40AF !important;
        }
        [data-testid="stSlider"] [role="slider"] {
            background-color: #1D4ED8 !important;
        }
        [data-testid="stSlider"] [data-testid="stTickBarMin"],
        [data-testid="stSlider"] [data-testid="stTickBarMax"] {
            color: #475569 !important;
        }
        #MainMenu, footer, header {visibility: hidden;}
    </style>
    """,
    unsafe_allow_html=True,
)


def apply_language_instruction(prompt: str, language: str | None = None) -> str:
    """Prepend a clear language instruction for Gemini agent calls."""
    lang = (language or st.session_state.get("global_language") or "English").strip()
    if lang == "Urdu":
        instruction = "Respond clearly in natural Urdu script."
    elif lang == "Roman Urdu":
        instruction = "Respond clearly in natural Roman Urdu."
    else:
        instruction = "Respond clearly in English."
    return f"{instruction}\n\n{prompt}"


def _read_uploaded_file_text(uploaded_file) -> str:
    suffix = Path(uploaded_file.name).suffix.lower() or ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    try:
        return extract_resume_text(tmp_path)
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


if "active_nav" not in st.session_state:
    st.session_state.active_nav = "New chat"
if "screening_results" not in st.session_state:
    st.session_state.screening_results = []
if "policy_chunks" not in st.session_state:
    st.session_state.policy_chunks = []
if "policy_embeddings" not in st.session_state:
    st.session_state.policy_embeddings = []

with st.sidebar:
    st.markdown("### ✦ HR Studio")
    nav_items = [
        ("New chat", "New screening"),
        ("Library", "Candidate library"),
        ("Images", "Scorecards"),
        ("Scheduled", "Scheduled runs"),
        ("Customize", "Brand & rules"),
        ("More", "More tools"),
        ("New notebook", "Policy notebook"),
    ]
    for key, label in nav_items:
        if st.button(label, key=f"nav_{key}"):
            st.session_state.active_nav = key

    st.divider()
    ui_language = st.selectbox(
        "Language",
        ["English", "Urdu", "Roman Urdu"],
        key="global_language",
    )

st.markdown('<div class="gemini-title">Autonomous HR Workspace</div>', unsafe_allow_html=True)
st.markdown(
    f'<div class="gemini-sub">Mode: {st.session_state.active_nav} · Enterprise client demo</div>',
    unsafe_allow_html=True,
)

if st.session_state.active_nav == "Library":
    st.subheader("Candidate Library")
    if st.session_state.screening_results:
        st.dataframe(pd.DataFrame(st.session_state.screening_results), use_container_width=True)
    else:
        st.info("Screening run karne ke baad candidates yahan save honge.")
elif st.session_state.active_nav == "Images":
    st.subheader("Scorecards")
    st.caption("Latest shortlisted candidates and interview summaries.")
    if st.session_state.screening_results:
        for row in st.session_state.screening_results:
            st.write(f"**{row.get('Candidate', 'Candidate')}** — Score: {row.get('Score', 'N/A')}")
    else:
        st.info("Abhi koi scorecard available nahi hai.")
elif st.session_state.active_nav in {"Scheduled", "Customize", "More", "New notebook"}:
    st.subheader(st.session_state.active_nav)
    st.caption("Demo workspace panel — ready for client customization.")

tab1, tab2, tab3 = st.tabs([
    "Candidate Screening",
    "HR Policy Q&A",
    "Voice Interview",
])

with tab1:
    col1, col2 = st.columns([1.2, 1])
    with col1:
        job_title = st.text_input(
            "Job Title",
            value="Junior Python Backend Developer",
            key="screening_job_title",
        )
        passing_score = st.slider(
            "Shortlist Passing Score", 0, 100, 70, key="screening_passing_score"
        )
    with col2:
        uploaded_resumes = st.file_uploader(
            "Upload Resumes",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            key="screening_resumes",
        )
    job_desc = st.text_area(
        "Job Description",
        value="Requirements: Python, FastAPI or Flask, REST APIs, SQL, Git.",
        height=110,
        key="screening_job_desc",
    )
    run_screen = st.button("Run Screening", type="primary", key="btn_run_screening")
    if run_screen:
        if not uploaded_resumes:
            st.warning("Kam az kam aik resume upload karein.")
        else:
            results = []
            for file in uploaded_resumes:
                resume_text = _read_uploaded_file_text(file)
                prompt_jd = apply_language_instruction(
                    f"Job Title: {job_title}\nJob Description:\n{job_desc}",
                    ui_language,
                )
                scoring = score_resume(resume_text=resume_text, job_description=prompt_jd)
                score_val = getattr(scoring, "score", 0) if not isinstance(scoring, dict) else scoring.get("score", 0)
                summary_val = getattr(scoring, "summary", "") if not isinstance(scoring, dict) else scoring.get("summary", "")
                status = "Shortlisted" if score_val >= passing_score else "Review"

                questions = generate_interview_questions(
                    resume_text=resume_text,
                    job_description=apply_language_instruction(job_desc, ui_language),
                )
                email_draft = draft_candidate_email(
                    candidate_name=file.name,
                    job_title=job_title,
                    status=status,
                    language=ui_language,
                )
                results.append({
                    "Candidate": file.name,
                    "Score": score_val,
                    "Status": status,
                    "Summary": summary_val,
                    "Questions": questions,
                    "Email": email_draft,
                })

            st.session_state.screening_results = results
            df_view = pd.DataFrame([
                {k: v for k, v in r.items() if k not in {"Questions", "Email"}}
                for r in results
            ])
            st.dataframe(df_view, use_container_width=True)

            for r in results:
                with st.expander(f"{r['Candidate']} — {r['Score']}/100 ({r['Status']})"):
                    st.write(r["Summary"])
                    st.markdown("**Interview Questions**")
                    st.write(r["Questions"])
                    st.markdown("**Drafted Email**")
                    st.code(str(r["Email"]))

with tab2:
    policy_file = st.file_uploader("Upload HR Policy", type=["pdf", "docx", "txt"], key="policy_up")
    if policy_file is not None and st.button("Index Policy Document"):
        policy_text = _read_uploaded_file_text(policy_file)
        chunks = chunk_text(policy_text)
        embeddings = embed_texts(chunks)
        st.session_state.policy_chunks = chunks
        st.session_state.policy_embeddings = embeddings
        st.success(f"Indexed {len(chunks)} policy chunks.")

    policy_q = st.text_input("Ask a policy question")
    if st.button("Ask Policy Agent") and policy_q.strip():
        query_with_lang = apply_language_instruction(policy_q, ui_language)
        answer = ask_hr_policy(
            question=query_with_lang,
            chunks=st.session_state.policy_chunks,
            embeddings=st.session_state.policy_embeddings,
        )
        st.markdown(answer)

with tab3:
    cand_name = st.text_input("Candidate Name", placeholder="e.g. Ali Raza")
    interview_q = st.text_area(
        "Interview Question",
        value="Explain how you design a REST API in FastAPI with database transactions.",
    )
    if st.button("Generate Voice Question (MP3)"):
        spoken_q = apply_language_instruction(interview_q, ui_language)
        mp3_bytes = text_to_speech_mp3(spoken_q)
        if isinstance(mp3_bytes, (bytes, bytearray)):
            st.audio(io.BytesIO(mp3_bytes), format="audio/mp3")
        else:
            st.audio(mp3_bytes, format="audio/mp3")

    cand_answer = st.text_area("Candidate Answer Transcript")
    if st.button("Evaluate Answer") and cand_answer.strip():
        eval_prompt = apply_language_instruction(cand_answer, ui_language)
        evaluation = evaluate_voice_answer(
            question=interview_q,
            answer=eval_prompt,
            candidate_name=cand_name or "Candidate",
        )
        st.write(evaluation)
        
with tab1:
    col1, col2 = st.columns([1.2, 1])
    with col1:
        job_title = st.text_input(
    "Job Title",
    value="Junior Python Backend Developer",
    key="screening_job_title",
)
    with col2:
        uploaded_resumes = st.file_uploader(
            "Upload Resumes",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )
    job_desc = st.text_area(
        "Job Description",
        value="Requirements: Python, FastAPI or Flask, REST APIs, SQL, Git.",
        height=110,
    )
    run_screen = st.button("Run Screening", type="primary")

    if run_screen:
        if not uploaded_resumes:
            st.warning("Kam az kam aik resume upload karein.")
        else:
            results = []
            for file in uploaded_resumes:
                resume_text = _read_uploaded_file_text(file)
                prompt_jd = apply_language_instruction(
                    f"Job Title: {job_title}\nJob Description:\n{job_desc}",
                    ui_language,
                )
                scoring = score_resume(resume_text=resume_text, job_description=prompt_jd)
                score_val = getattr(scoring, "score", 0) if not isinstance(scoring, dict) else scoring.get("score", 0)
                summary_val = getattr(scoring, "summary", "") if not isinstance(scoring, dict) else scoring.get("summary", "")
                status = "Shortlisted" if score_val >= passing_score else "Review"

                questions = generate_interview_questions(
                    resume_text=resume_text,
                    job_description=apply_language_instruction(job_desc, ui_language),
                )
                email_draft = draft_candidate_email(
                    candidate_name=file.name,
                    job_title=job_title,
                    status=status,
                    language=ui_language,
                )
                results.append({
                    "Candidate": file.name,
                    "Score": score_val,
                    "Status": status,
                    "Summary": summary_val,
                    "Questions": questions,
                    "Email": email_draft,
                })

            st.session_state.screening_results = results
            df_view = pd.DataFrame([
                {k: v for k, v in r.items() if k not in {"Questions", "Email"}}
                for r in results
            ])
            st.dataframe(df_view, use_container_width=True)

            for r in results:
                with st.expander(f"{r['Candidate']} — {r['Score']}/100 ({r['Status']})"):
                    st.write(r["Summary"])
                    st.markdown("**Interview Questions**")
                    st.write(r["Questions"])
                    st.markdown("**Drafted Email**")
                    st.code(str(r["Email"]))

with tab2:
    policy_file = st.file_uploader("Upload HR Policy", type=["pdf", "docx", "txt"], key="policy_up")
    if policy_file is not None and st.button("Index Policy Document"):
        policy_text = _read_uploaded_file_text(policy_file)
        chunks = chunk_text(policy_text)
        embeddings = embed_texts(chunks)
        st.session_state.policy_chunks = chunks
        st.session_state.policy_embeddings = embeddings
        st.success(f"Indexed {len(chunks)} policy chunks.")

    policy_q = st.text_input("Ask a policy question")
    if st.button("Ask Policy Agent") and policy_q.strip():
        query_with_lang = apply_language_instruction(policy_q, ui_language)
        answer = ask_hr_policy(
            question=query_with_lang,
            chunks=st.session_state.policy_chunks,
            embeddings=st.session_state.policy_embeddings,
        )
        st.markdown(answer)

with tab3:
    cand_name = st.text_input("Candidate Name", placeholder="e.g. Ali Raza")
    interview_q = st.text_area(
        "Interview Question",
        value="Explain how you design a REST API in FastAPI with database transactions.",
    )
    if st.button("Generate Voice Question (MP3)"):
        spoken_q = apply_language_instruction(interview_q, ui_language)
        mp3_bytes = text_to_speech_mp3(spoken_q)
        if isinstance(mp3_bytes, (bytes, bytearray)):
            st.audio(io.BytesIO(mp3_bytes), format="audio/mp3")
        else:
            st.audio(mp3_bytes, format="audio/mp3")

    cand_answer = st.text_area("Candidate Answer Transcript")
    if st.button("Evaluate Answer") and cand_answer.strip():
        eval_prompt = apply_language_instruction(cand_answer, ui_language)
        evaluation = evaluate_voice_answer(
            question=interview_q,
            answer=eval_prompt,
            candidate_name=cand_name or "Candidate",
        )
        st.write(evaluation)

with tab1:
    st.markdown('<div class="gemini-card">', unsafe_allow_html=True)
    col1, col2 = st.columns([1.2, 1])
    with col1:
        job_title = st.text_input("Job Title", value="Junior Python Backend Developer")
        passing_score = st.slider("Shortlist Passing Score", 0, 100, 70)
    with col2:
        uploaded_resumes = st.file_uploader(
            "Upload Resumes",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )
    job_desc = st.text_area(
        "Job Description",
        value="Requirements: Python, FastAPI or Flask, REST APIs, SQL, Git.",
        height=110,
    )
    run_screen = st.button("Run Screening", type="primary")
    st.markdown("</div>", unsafe_allow_html=True)

    if run_screen:
        if not uploaded_resumes:
            st.warning("Kam az kam aik resume upload karein.")
        else:
            results = []
            for file in uploaded_resumes:
                resume_text = _read_uploaded_file_text(file)
                prompt_jd = apply_language_instruction(
                    f"Job Title: {job_title}\nJob Description:\n{job_desc}",
                    ui_language,
                )
                scoring = score_resume(resume_text=resume_text, job_description=prompt_jd)
                score_val = getattr(scoring, "score", 0) if not isinstance(scoring, dict) else scoring.get("score", 0)
                summary_val = getattr(scoring, "summary", "") if not isinstance(scoring, dict) else scoring.get("summary", "")
                status = "Shortlisted" if score_val >= passing_score else "Review"

                questions = generate_interview_questions(
                    resume_text=resume_text,
                    job_description=apply_language_instruction(job_desc, ui_language),
                )
                email_draft = draft_candidate_email(
                    candidate_name=file.name,
                    job_title=job_title,
                    status=status,
                    language=ui_language,
                )
                results.append({
                    "Candidate": file.name,
                    "Score": score_val,
                    "Status": status,
                    "Summary": summary_val,
                    "Questions": questions,
                    "Email": email_draft,
                })

            st.session_state.screening_results = results
            df_view = pd.DataFrame([
                {k: v for k, v in r.items() if k not in {"Questions", "Email"}}
                for r in results
            ])
            st.dataframe(df_view, use_container_width=True)

            for r in results:
                with st.expander(f"{r['Candidate']} — {r['Score']}/100 ({r['Status']})"):
                    st.write(r["Summary"])
                    st.markdown("**Interview Questions**")
                    st.write(r["Questions"])
                    st.markdown("**Drafted Email**")
                    st.code(str(r["Email"]))

with tab2:
    st.markdown('<div class="gemini-card">', unsafe_allow_html=True)
    policy_file = st.file_uploader("Upload HR Policy", type=["pdf", "docx", "txt"], key="policy_up")
    if policy_file is not None and st.button("Index Policy Document"):
        policy_text = _read_uploaded_file_text(policy_file)
        chunks = chunk_text(policy_text)
        embeddings = embed_texts(chunks)
        st.session_state.policy_chunks = chunks
        st.session_state.policy_embeddings = embeddings
        st.success(f"Indexed {len(chunks)} policy chunks.")

    policy_q = st.text_input("Ask a policy question")
    if st.button("Ask Policy Agent") and policy_q.strip():
        query_with_lang = apply_language_instruction(policy_q, ui_language)
        answer = ask_hr_policy(
            question=query_with_lang,
            chunks=st.session_state.policy_chunks,
            embeddings=st.session_state.policy_embeddings,
        )
        st.markdown(answer)
    st.markdown("</div>", unsafe_allow_html=True)

with tab3:
    st.markdown('<div class="gemini-card">', unsafe_allow_html=True)
    cand_name = st.text_input("Candidate Name", placeholder="e.g. Ali Raza")
    interview_q = st.text_area(
        "Interview Question",
        value="Explain how you design a REST API in FastAPI with database transactions.",
    )
    if st.button("Generate Voice Question (MP3)"):
        spoken_q = apply_language_instruction(interview_q, ui_language)
        mp3_bytes = text_to_speech_mp3(spoken_q)
        if isinstance(mp3_bytes, (bytes, bytearray)):
            st.audio(io.BytesIO(mp3_bytes), format="audio/mp3")
        else:
            st.audio(mp3_bytes, format="audio/mp3")

    cand_answer = st.text_area("Candidate Answer Transcript")
    if st.button("Evaluate Answer") and cand_answer.strip():
        eval_prompt = apply_language_instruction(cand_answer, ui_language)
        evaluation = evaluate_voice_answer(
            question=interview_q,
            answer=eval_prompt,
            candidate_name=cand_name or "Candidate",
        )
        st.write(evaluation)
    st.markdown("</div>", unsafe_allow_html=True)

with tab1:
    st.markdown('<div class="gemini-card">', unsafe_allow_html=True)
    col1, col2 = st.columns([1.2, 1])
    with col1:
        job_title = st.text_input("Job Title", value="Junior Python Backend Developer")
        passing_score = st.slider("Shortlist Passing Score", 0, 100, 70)
    with col2:
        uploaded_resumes = st.file_uploader(
            "Upload Resumes",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )
    job_desc = st.text_area(
        "Job Description",
        value="Requirements: Python, FastAPI or Flask, REST APIs, SQL, Git.",
        height=110,
    )
    run_screen = st.button("Run Screening", type="primary")
    st.markdown("</div>", unsafe_allow_html=True)

with tab2:
    st.markdown('<div class="gemini-card">', unsafe_allow_html=True)
    policy_file = st.file_uploader("Upload HR Policy", type=["pdf", "docx", "txt"], key="policy_up")
    policy_q = st.text_input("Ask a policy question")
    st.markdown("</div>", unsafe_allow_html=True)

with tab3:
    st.markdown('<div class="gemini-card">', unsafe_allow_html=True)
    cand_name = st.text_input("Candidate Name", placeholder="e.g. Ali Raza")
    st.caption("Voice interview & evaluation controls appear here.")
    st.markdown("</div>", unsafe_allow_html=True)
    

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        job_title = st.text_input("Job Title", value="Junior Python Backend Developer")
        passing_score = st.slider("Shortlist Passing Score", min_value=0, max_value=100, value=70)
        job_description = st.text_area(
            "Job Description",
            height=180,
            value="Requirements: Python, FastAPI or Flask, REST APIs, SQL, Git.\nBonus: Docker, AWS or cloud knowledge.",
        )
    with col2:
        uploaded_files = st.file_uploader(
            "Upload Candidate Resumes (Single or Multiple PDF, DOCX, TXT)",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
        )

    if st.button("Evaluate Candidates", type="primary"):
        if not uploaded_files:
            st.warning("Pehle kam az kam ek resume file upload karein.")
        elif not job_description.strip():
            st.warning("Job Description khali nahi honi chahiye.")
        else:
            results = []
            progress_bar = st.progress(0)

            for idx, uploaded_file in enumerate(uploaded_files):
                suffix = Path(uploaded_file.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name

                try:
                    with st.spinner(f"Evaluating {uploaded_file.name}..."):
                        resume_text = extract_resume_text(tmp_path)
                        if not resume_text.strip():
                            st.error(f"{uploaded_file.name}: File khali hai ya text extract nahi ho saka.")
                            continue

                        score_result = score_resume(job_description, resume_text)
                        questions_result = generate_interview_questions(job_description, resume_text)
                        email_result = draft_candidate_email(
                            candidate_name=score_result.candidate_name,
                            job_title=job_title,
                            score=score_result.score_out_of_100,
                            summary=score_result.summary,
                            missing_skills=score_result.missing_skills,
                            passing_score=passing_score,
                        )

                        results.append({
                            "file_name": uploaded_file.name,
                            "score_result": score_result,
                            "questions_result": questions_result,
                            "email_result": email_result,
                        })
                finally:
                    if os.path.exists(tmp_path):
                        os.remove(tmp_path)

                progress_bar.progress((idx + 1) / len(uploaded_files))

            if results:
                results.sort(key=lambda x: x["score_result"].score_out_of_100, reverse=True)
                st.session_state["evaluated_results"] = results

    if "evaluated_results" in st.session_state and st.session_state["evaluated_results"]:
        results = st.session_state["evaluated_results"]

        st.subheader("Candidate Ranking Leaderboard")
        leaderboard_rows = []
        for rank, item in enumerate(results, start=1):
            sr = item["score_result"]
            er = item["email_result"]
            leaderboard_rows.append({
                "Rank": rank,
                "Candidate Name": sr.candidate_name,
                "File": item["file_name"],
                "Score": sr.score_out_of_100,
                "Status": er.decision,
                "Matched Skills": ", ".join(sr.matched_skills),
                "Missing Skills": ", ".join(sr.missing_skills),
                "Summary": sr.summary,
            })

        df = pd.DataFrame(leaderboard_rows)
        st.dataframe(df, width="stretch", hide_index=True)
        st.table(df)

        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="Download Ranking Report (CSV)",
            data=csv_buffer.getvalue(),
            file_name="candidate_ranking_report.csv",
            mime="text/csv",
        )

        st.divider()
        st.subheader("Detailed Candidate Breakdown")

        for rank, item in enumerate(results, start=1):
            sr = item["score_result"]
            qr = item["questions_result"]
            er = item["email_result"]
            cand_key = f"{rank}_{item['file_name']}"

            with st.expander(f"#{rank} — {sr.candidate_name} ({sr.score_out_of_100}/100) | {er.decision}", expanded=(rank == 1)):
                st.write(sr.summary)

                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("**Matched Skills:**")
                    st.write(", ".join(sr.matched_skills) or "None")
                with c2:
                    st.markdown("**Missing Skills:**")
                    st.write(", ".join(sr.missing_skills) or "None")

                if sr.red_flags:
                    st.warning("Red Flags: " + ", ".join(sr.red_flags))

                st.markdown("**Technical Questions:**")
                for q in qr.technical_questions:
                    st.write(f"- {q}")

                st.markdown("**Project Deep-Dive Questions:**")
                for q in qr.project_deep_dive_questions:
                    st.write(f"- {q}")

                st.markdown("**Behavioral Questions:**")
                for q in qr.behavioral_questions:
                    st.write(f"- {q}")

                all_questions = (
                    list(qr.technical_questions)
                    + list(qr.project_deep_dive_questions)
                    + list(qr.behavioral_questions)
                )

                if all_questions:
                    st.markdown("### Voice Interview")
                    selected_question = st.selectbox(
                        "Interview sawal chunein",
                        options=all_questions,
                        key=f"voice_q_{cand_key}",
                    )
                    if selected_question:
                        question_audio = text_to_speech_mp3(selected_question)
                        st.audio(question_audio, format="audio/mp3")

                        voice_answer = st.audio_input(
                            "Apna jawab record karein",
                            key=f"voice_rec_{cand_key}",
                        )
                        if voice_answer is not None and st.button(
                            "Evaluate Voice Answer",
                            key=f"voice_eval_btn_{cand_key}",
                        ):
                            with st.spinner("Evaluating voice answer..."):
                                result = evaluate_voice_answer(
                                    job_title=job_title,
                                    question=selected_question,
                                    audio_bytes=voice_answer.getvalue(),
                                    mime_type=voice_answer.type or "audio/wav",
                                )
                            st.metric("Voice Answer Score", f"{result.score}/100")
                            st.write("**Strengths:**", result.strengths)
                            st.write("**Improvements:**", result.improvements)
                            st.write("**Next Question:**", result.next_question)

                st.markdown("**Drafted Email:**")
                st.write(f"**Subject:** {er.subject_line}")
                st.text_area(
                    "Email Body",
                    value=er.email_body,
                    height=180,
                    key=f"email_{cand_key}",
                )
                st.code(er.email_body, language=None)

with tab2:
    st.subheader("HR Policy Assistant")
    policy_file = st.file_uploader(
        "Upload HR Policy Document (PDF, DOCX, TXT)",
        type=["pdf", "docx", "txt"],
        key="hr_policy_uploader",
    )

    if policy_file is not None:
        file_sig = f"{policy_file.name}_{policy_file.size}"
        if st.session_state.get("policy_sig") != file_sig:
            suffix = Path(policy_file.name).suffix
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(policy_file.getvalue())
                tmp_path = tmp.name

            try:
                with st.spinner("Reading and indexing HR policy..."):
                    policy_text = extract_resume_text(tmp_path)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)

            if not policy_text.strip():
                st.error("Policy file khali hai ya text extract nahi ho saka.")
            else:
                chunks = chunk_text(policy_text)
                embeddings = embed_texts(chunks)
                st.session_state["policy_sig"] = file_sig
                st.session_state["policy_chunks"] = chunks
                st.session_state["policy_embeddings"] = embeddings
                st.success(f"'{policy_file.name}' ready ho gayi ({len(chunks)} sections/chunks).")

    if st.session_state.get("policy_chunks"):
        question = st.text_input(
            "HR Policy ke baray mein sawal likhein",
            placeholder="e.g., Annual leaves kitni hain ya notice period kya hai?",
            key="hr_policy_question",
        )
        if st.button("Get Policy Answer", type="primary", key="ask_policy_btn") and question.strip():
            localized_question = apply_language_instruction(question.strip(), ui_language)
            with st.spinner("Searching policy and generating answer..."):
                result = ask_hr_policy(
                    question=localized_question,
                    chunks=st.session_state["policy_chunks"],
                    chunk_embeddings=st.session_state.get("policy_embeddings"),
                )

            st.markdown("### Answer")
            st.write(result.answer)

            if result.referenced_excerpts:
                st.markdown("### Referenced Policy Excerpts")
                for excerpt in result.referenced_excerpts:
                    st.markdown(f"> {excerpt}")

            if result.policy_gap_note:
                st.warning(result.policy_gap_note)
with tab3:
    st.subheader("Smart Conversational Voice Interviewer")

    starter_question = (
        f"Tell me about yourself and your core experience relevant to {job_title}."
    )
    interview_role = job_title
    candidate_context = ""

    if st.session_state.get("evaluated_results"):
        top_item = st.session_state["evaluated_results"][0]
        sr = top_item["score_result"]
        qr = top_item["questions_result"]
        interview_role = f"{job_title} (Candidate: {sr.candidate_name})"
        candidate_context = (
            f"Candidate: {sr.candidate_name} | Score: {sr.score_out_of_100}/100 | "
            f"Matched: {', '.join(sr.matched_skills)} | Missing: {', '.join(sr.missing_skills)}"
        )
        if qr.technical_questions:
            starter_question = qr.technical_questions[0]

    st.session_state.setdefault("vi_started", False)
    st.session_state.setdefault("vi_turn", 1)
    st.session_state.setdefault("vi_max_turns", 5)
    st.session_state.setdefault("vi_current_q", starter_question)
    st.session_state.setdefault("vi_last_eval", None)
    st.session_state.setdefault("vi_history", [])
    st.session_state.setdefault("vi_finished", False)

    if not st.session_state["vi_started"]:
        greeting_text = f"Assalam-o-Alaikum! Main aapka AI interviewer hoon for {interview_role}. Kya aap interview ke liye ready hain?"
        st.info(greeting_text)
        st.audio(
            text_to_speech_mp3("Hello! Are you ready to start the technical interview?"),
            format="audio/mp3",
            autoplay=True,
        )

        if st.button("Haan, Main Ready Hoon (Start Interview)", type="primary", key="vi_start_btn"):
            st.session_state["vi_started"] = True
            st.session_state["vi_turn"] = 1
            st.session_state["vi_current_q"] = starter_question
            st.session_state["vi_last_eval"] = None
            st.session_state["vi_history"] = []
            st.session_state["vi_finished"] = False
            st.rerun()

    elif st.session_state["vi_finished"]:
        st.success("Interview mukammal ho gaya! Shukriya.")
        st.audio(
            text_to_speech_mp3("Thank you! Your interview is complete."),
            format="audio/mp3",
            autoplay=True,
        )
        if st.session_state["vi_history"]:
            avg_score = sum(h["score"] for h in st.session_state["vi_history"]) / len(st.session_state["vi_history"])
            st.metric("Average Voice Score", f"{avg_score:.1f}/100")
            for item in st.session_state["vi_history"]:
                with st.expander(f"Turn {item['turn']} — Score: {item['score']}/100"):
                    st.write("**Question:**", item["question"])
                    st.write("**Strengths:**", item["strengths"])
                    st.write("**Improvements:**", item["improvements"])

        if st.button("Dobara Interview Shuru Karein", type="primary", key="vi_restart_btn"):
            st.session_state["vi_started"] = False
            st.session_state["vi_turn"] = 1
            st.session_state["vi_current_q"] = starter_question
            st.session_state["vi_last_eval"] = None
            st.session_state["vi_history"] = []
            st.session_state["vi_finished"] = False
            st.rerun()

    else:
        turn = st.session_state["vi_turn"]
        max_turns = st.session_state["vi_max_turns"]
        current_q = st.session_state["vi_current_q"]

        st.markdown(f"### Turn {turn} of {max_turns}")
        st.write(f"**Agent:** {current_q}")
        st.audio(text_to_speech_mp3(current_q), format="audio/mp3", autoplay=True)

        user_audio = st.audio_input("Apna jawab record karein", key=f"vi_audio_{turn}")

        col_a, col_b = st.columns(2)
        with col_a:
            if user_audio is not None and st.button(
                "Submit & Get Follow-Up",
                type="primary",
                key=f"vi_sub_{turn}",
            ):
                enriched_question = (
                    f"{current_q} (Context: {candidate_context})"
                    if candidate_context
                    else current_q
                )
                with st.spinner("Agent aapka jawab sun aur agla sawal tayar kar raha hai..."):
                    eval_res = evaluate_voice_answer(
                        job_title=interview_role,
                        question=enriched_question,
                        audio_bytes=user_audio.getvalue(),
                        mime_type=user_audio.type or "audio/wav",
                    )
                    st.session_state["vi_last_eval"] = eval_res

                    already_logged = any(h["turn"] == turn for h in st.session_state["vi_history"])
                    if not already_logged:
                        st.session_state["vi_history"].append({
                            "turn": turn,
                            "question": current_q,
                            "score": eval_res.score,
                            "strengths": eval_res.strengths,
                            "improvements": eval_res.improvements,
                            "next_question": eval_res.next_question,
                        })

        with col_b:
            if st.button("Finish Interview Now", key="vi_finish_early_btn"):
                st.session_state["vi_finished"] = True
                st.rerun()

        if st.session_state["vi_history"]:
            avg_voice = sum(h["score"] for h in st.session_state["vi_history"]) / len(st.session_state["vi_history"])
            st.metric("Average Voice Score", f"{avg_voice:.1f}/100")

            # Combined Final Hiring Scorecard
            resume_score = None
            candidate_name = "Candidate"
            if st.session_state.get("evaluated_results"):
                top_sr = st.session_state["evaluated_results"][0]["score_result"]
                resume_score = top_sr.score_out_of_100
                candidate_name = top_sr.candidate_name

            if resume_score is not None:
                final_score = round((resume_score * 0.5) + (avg_voice * 0.5), 1)
            else:
                final_score = round(avg_voice, 1)

            if final_score >= passing_score:
                decision = "Recommended / Shortlist"
            elif final_score >= max(passing_score - 15, 50):
                decision = "Maybe / Second Round"
            else:
                decision = "Not Recommended"

            st.markdown("### Final Hiring Scorecard")
            c1, c2, c3 = st.columns(3)
            c1.metric("Resume Score", f"{resume_score}/100" if resume_score is not None else "N/A")
            c2.metric("Voice Score", f"{avg_voice:.1f}/100")
            c3.metric("Final Score", f"{final_score}/100")
            st.info(f"**Candidate:** {candidate_name} | **Decision:** {decision}")

            scorecard_df = pd.DataFrame([{
                "Candidate": candidate_name,
                "Role": job_title,
                "Resume_Score": resume_score if resume_score is not None else "N/A",
                "Voice_Score": round(avg_voice, 1),
                "Final_Score": final_score,
                "Decision": decision,
            }])
            st.download_button(
                label="Download Final Scorecard (CSV)",
                data=scorecard_df.to_csv(index=False).encode("utf-8"),
                file_name=f"{candidate_name.lower().replace(' ', '_')}_final_scorecard.csv",
                mime="text/csv",
                key="vi_scorecard_csv_btn",
            )

            for item in st.session_state["vi_history"]:
                with st.expander(f"Turn {item['turn']} — Score: {item['score']}/100"):
                    st.write("**Question:**", item["question"])
                    st.write("**Strengths:**", item["strengths"])
                    st.write("**Improvements:**", item["improvements"])