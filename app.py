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
    page_title="Autonomous HR & Recruitment Agent",
    page_icon="💼",
    layout="wide",
)

st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }
    .hero-box {
        padding: 1.4rem 1.75rem;
        border-radius: 16px;
        border: 1px solid #DDD6FE;
        background: linear-gradient(120deg, #1E1B4B 0%, #4C1D95 58%, #7C3AED 100%);
        color: #F5F3FF;
        box-shadow: 0 10px 25px -12px rgba(91, 33, 182, 0.45);
        margin-bottom: 1.15rem;
    }
    .hero-title {
        font-size: 1.8rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0;
        line-height: 1.2;
        color: #FFFFFF;
    }
    .hero-sub {
        font-size: 0.96rem;
        color: #EDE9FE;
        margin-top: 0.4rem;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #DDD6FE;
        border-top: 3px solid #7C3AED;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 2px 8px rgba(109, 40, 217, 0.06);
    }
    .stButton > button[kind="primary"] {
        background-color: #7C3AED;
        border: none;
        border-radius: 10px;
        font-weight: 600;
    }
    .stButton > button[kind="primary"]:hover {
        background-color: #6D28D9;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        color: #7C3AED !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero-box">
    <div class="hero-title">Autonomous HR &amp; Recruitment Agent</div>
    <div class="hero-sub">Candidate Ranking • HR Policy RAG • Conversational Voice Interview • Final Scorecard</div>
</div>
""", unsafe_allow_html=True)

ui_language = st.selectbox(
    "Select Language / Zuban Chunein",
    ["English", "Urdu", "Roman Urdu"],
    key="global_language",
)

def get_tts_lang(selected_lang: str) -> str:
    if selected_lang == "Urdu":
        return "ur"
    return "en"

def apply_language_instruction(base_prompt: str, selected_lang: str) -> str:
    if selected_lang == "Urdu":
        return f"{base_prompt}\nRespond clearly in natural Urdu script (اردو)."
    if selected_lang == "Roman Urdu":
        return f"{base_prompt}\nRespond clearly in natural Roman Urdu (English alphabets)."
    return f"{base_prompt}\nRespond clearly in English."

tab1, tab2, tab3 = st.tabs([
    "Candidate Screening & Ranking",
    "HR Policy Q&A",
    "Live Voice Interview",
])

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