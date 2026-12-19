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
if "evaluated_results" not in st.session_state:
    st.session_state.evaluated_results = []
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
    if st.session_state.evaluated_results:
        lib_rows = [
            {
                "Candidate": x["score_result"].candidate_name,
                "File": x["file_name"],
                "Score": x["score_result"].score_out_of_100,
                "Decision": x["email_result"].decision,
            }
            for x in st.session_state.evaluated_results
        ]
        st.dataframe(pd.DataFrame(lib_rows), use_container_width=True, hide_index=True)
    else:
        st.info("Screening run karne ke baad candidates yahan save honge.")
elif st.session_state.active_nav == "Images":
    st.subheader("Scorecards")
    st.caption("Latest shortlisted candidates and interview summaries.")
    if st.session_state.evaluated_results:
        for item in st.session_state.evaluated_results:
            sr = item["score_result"]
            st.write(f"**{sr.candidate_name}** ({item['file_name']}) — Score: {sr.score_out_of_100}/100")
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
    col1, col2 = st.columns(2)
    with col1:
        job_title = st.text_input(
            "Job Title",
            value="Junior Python Backend Developer",
            key="screening_job_title",
        )
        passing_score = st.slider(
            "Shortlist Passing Score",
            min_value=0,
            max_value=100,
            value=70,
            key="screening_passing_score",
        )
        job_description = st.text_area(
            "Job Description",
            height=180,
            value="Requirements: Python, FastAPI or Flask, REST APIs, SQL, Git.\nBonus: Docker, AWS or cloud knowledge.",
            key="screening_job_desc",
        )
    with col2:
        uploaded_files = st.file_uploader(
            "Upload Candidate Resumes (Single or Multiple PDF, DOCX, TXT)",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            key="screening_resumes",
        )

    if st.button("Evaluate Candidates", type="primary", key="btn_evaluate_candidates"):
        if not uploaded_files:
            st.warning("Pehle kam az kam ek resume file upload karein.")
        elif not job_description.strip():
            st.warning("Job Description khali nahi honi chahiye.")
        else:
            results = []
            progress_bar = st.progress(0)
            prompt_jd = apply_language_instruction(
                f"Job Title: {job_title}\nJob Description:\n{job_description}",
                ui_language,
            )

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

                        score_result = score_resume(prompt_jd, resume_text)
                        questions_result = generate_interview_questions(prompt_jd, resume_text)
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

    if st.session_state.get("evaluated_results"):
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
        st.dataframe(df, use_container_width=True, hide_index=True)

        csv_buffer = io.StringIO()
        df.to_csv(csv_buffer, index=False)
        st.download_button(
            label="Download Ranking Report (CSV)",
            data=csv_buffer.getvalue(),
            file_name="candidate_ranking_report.csv",
            mime="text/csv",
            key="btn_download_ranking_csv",
        )

        st.divider()
        st.subheader("Detailed Candidate Breakdown")

        for rank, item in enumerate(results, start=1):
            sr = item["score_result"]
            qr = item["questions_result"]
            er = item["email_result"]
            cand_key = f"{rank}_{item['file_name']}"

            with st.expander(
                f"#{rank} — {sr.candidate_name} ({sr.score_out_of_100}/100) | {er.decision}",
                expanded=(rank == 1),
            ):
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
                        question_audio = text_to_speech_mp3(
                            apply_language_instruction(selected_question, ui_language)
                        )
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
    policy_file = st.file_uploader(
        "Upload HR Policy",
        type=["pdf", "docx", "txt"],
        key="policy_up",
    )
    if policy_file is not None and st.button("Index Policy Document", key="btn_index_policy"):
        policy_text = _read_uploaded_file_text(policy_file)
        chunks = chunk_text(policy_text)
        embeddings = embed_texts(chunks)
        st.session_state.policy_chunks = chunks
        st.session_state.policy_embeddings = embeddings
        st.success(f"Indexed {len(chunks)} policy chunks.")

    policy_q = st.text_input("Ask a policy question", key="policy_question_input")
    if st.button("Ask Policy Agent", key="btn_ask_policy") and policy_q.strip():
        query_with_lang = apply_language_instruction(policy_q, ui_language)
        answer = ask_hr_policy(
            question=query_with_lang,
            chunks=st.session_state.policy_chunks,
            embeddings=st.session_state.policy_embeddings,
        )
        st.markdown(answer)

with tab3:
    cand_name = st.text_input("Candidate Name", placeholder="e.g. Ali Raza", key="voice_cand_name")
    interview_q = st.text_area(
        "Interview Question",
        value="Explain how you design a REST API in FastAPI with database transactions.",
        key="voice_interview_q",
    )
    if st.button("Generate Voice Question (MP3)", key="btn_gen_voice_q"):
        spoken_q = apply_language_instruction(interview_q, ui_language)
        mp3_bytes = text_to_speech_mp3(spoken_q)
        if isinstance(mp3_bytes, (bytes, bytearray)):
            st.audio(io.BytesIO(mp3_bytes), format="audio/mp3")
        else:
            st.audio(mp3_bytes, format="audio/mp3")

    voice_clip = st.audio_input("Record Candidate Answer", key="tab3_audio_input")
    if voice_clip is not None and st.button("Evaluate Recorded Answer", key="btn_eval_voice_clip"):
        evaluation = evaluate_voice_answer(
            job_title="Candidate Interview",
            question=interview_q,
            audio_bytes=voice_clip.getvalue(),
            mime_type=voice_clip.type or "audio/wav",
        )
        st.metric("Voice Answer Score", f"{evaluation.score}/100")
        st.write("**Strengths:**", evaluation.strengths)
        st.write("**Improvements:**", evaluation.improvements)
        st.write("**Next Question:**", evaluation.next_question)