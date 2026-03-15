# ============================================================
#  AI-Powered Sentiment Analysis Chatbot
# ============================================================

import streamlit as st
from transformers import pipeline
from langchain.chains import ConversationChain
from langchain.memory import ConversationBufferMemory
from langchain_community.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import time

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="Sentiment Analysis Chatbot",
    page_icon="🤖",
    layout="centered",
)

# ── Load models (cached) ─────────────────────────────────────
@st.cache_resource
def load_sentiment_model():
    """Load fine-tuned DistilBERT sentiment model."""
    return pipeline(
        "text-classification",
        model="distilbert-base-uncased-finetuned-sst-2-english",
        return_all_scores=True,
    )

@st.cache_resource
def load_chat_model():
    """Load lightweight text generation model for responses."""
    return pipeline(
        "text2text-generation",
        model="google/flan-t5-small",
        max_new_tokens=200,
    )

sentiment_model = load_sentiment_model()
chat_model      = load_chat_model()

# ── Helpers ──────────────────────────────────────────────────
SENTIMENT_EMOJI = {
    "POSITIVE": "😊",
    "NEGATIVE": "😔",
    "NEUTRAL" : "😐",
}

def analyse_sentiment(text: str) -> dict:
    results = sentiment_model(text)[0]
    top     = max(results, key=lambda x: x["score"])
    label   = top["label"].upper()
    score   = round(top["score"] * 100, 1)
    return {"label": label, "score": score, "all": results}

def generate_response(user_input: str, sentiment: dict) -> str:
    label = sentiment["label"]
    score = sentiment["score"]

    if label == "POSITIVE":
        tone = "warm and encouraging"
    elif label == "NEGATIVE":
        tone = "empathetic and supportive"
    else:
        tone = "neutral and informative"

    prompt = (
        f"You are a {tone} assistant. "
        f"The user said: '{user_input}'. "
        f"Their sentiment is {label} ({score}% confidence). "
        f"Respond helpfully in 2-3 sentences."
    )
    result = chat_model(prompt)[0]["generated_text"]
    return result

def sentiment_badge(label: str, score: float) -> str:
    colors = {"POSITIVE": "#4CAF50", "NEGATIVE": "#F44336", "NEUTRAL": "#FF9800"}
    emoji  = SENTIMENT_EMOJI.get(label, "🤖")
    color  = colors.get(label, "#9E9E9E")
    return (
        f'<span style="background:{color};color:white;padding:2px 10px;'
        f'border-radius:12px;font-size:0.8em;font-weight:bold;">'
        f'{emoji} {label} — {score}%</span>'
    )

# ── UI ───────────────────────────────────────────────────────
st.title("🤖 Sentiment Analysis Chatbot")
st.caption("Powered by DistilBERT + LangChain")
st.divider()

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"], unsafe_allow_html=True)

# Input
if user_input := st.chat_input("Type your message..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Analyse & respond
    with st.chat_message("assistant"):
        with st.spinner("Analysing..."):
            time.sleep(0.3)
            sentiment = analyse_sentiment(user_input)
            response  = generate_response(user_input, sentiment)

            badge = sentiment_badge(sentiment["label"], sentiment["score"])
            full_response = f"{badge}<br><br>{response}"

            st.markdown(full_response, unsafe_allow_html=True)

            # Score breakdown expander
            with st.expander("📊 Full sentiment breakdown"):
                for s in sentiment["all"]:
                    st.progress(
                        s["score"],
                        text=f"{s['label']}: {round(s['score']*100, 1)}%"
                    )

    st.session_state.messages.append({"role": "assistant", "content": full_response})

# Sidebar
with st.sidebar:
    st.header("About")
    st.markdown(
        "This chatbot analyses the **sentiment** of your message using a "
        "fine-tuned **DistilBERT** model, then generates a context-aware "
        "response tailored to your emotional tone."
    )
    st.divider()
    st.markdown("**Model:** `distilbert-base-uncased-finetuned-sst-2-english`")
    st.markdown("**Generator:** `google/flan-t5-small`")
    st.divider()
    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()
