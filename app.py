
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from rag import make_article_chunks, rank_chunks, answer_question
from mock_llm import FALLBACK, REFUSAL


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"


@st.cache_resource
def build_index():
    articles = pd.read_csv(DATA_DIR / "kb_articles.csv")
    chunks = make_article_chunks(articles)

    with open(OUTPUT_DIR / "rag_choice.json", "r", encoding="utf-8") as file:
        choice = json.load(file)

    return chunks, choice


st.set_page_config(page_title="Care Desk", page_icon="📞")

st.title("Telecom Customer Care Desk")
st.write("Ask a question about telecom plans, billing, or support.")

if "history" not in st.session_state:
    st.session_state.history = []

chunks, choice = build_index()

question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    if question.strip():
        ranked = rank_chunks(question, chunks)

        result = answer_question(
            question,
            ranked,
            choice["k"],
            choice["threshold"]
        )

        answer = result["answer"]

        st.session_state.history.append({
            "question": question,
            "answer": answer
        })

        if answer == FALLBACK:
            st.info(answer)
        elif answer == REFUSAL:
            st.warning(answer)
        else:
            st.success(answer)

        with st.expander("Sources"):
            if result["retrieved_count"] == 0:
                st.write("No sources retrieved.")
            else:
                for chunk in ranked[:result["retrieved_count"]]:
                    st.write(
                        f"Article ID: {chunk['article_id']} "
                        f"| Similarity: {chunk['similarity']:.4f}"
                    )

if st.session_state.history:
    st.subheader("Question History")

    for item in reversed(st.session_state.history):
        st.write("**Question:**", item["question"])
        st.write("**Answer:**", item["answer"])

if st.sidebar.button("Clear", key="clear"):
    st.session_state.history = []
    st.rerun()
