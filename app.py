"""Streamlit interface for the ISOM5160 bank SOC request classifier."""

import streamlit as st
from transformers import pipeline

MODEL_ID = "Katie792/isom5160-web-attack-detector"
REVISION = "cc374e8563245a4355e82a97d52584ab1f27faa8"
STUDENT_ID = "21358125"
MAX_TOKENS = 256
MAX_CHARACTERS = 20_000
REVIEW_ADVICE = {
    "Payload": "Prioritise this request for analyst review.",
    "Benign": "Use the routine review queue.",
}


@st.cache_resource(show_spinner="Loading the request classifier…")
def load_classifier():
    """Load and cache the CPU classifier and tokenizer from the selected Hub revision."""
    try:
        token = st.secrets.get("HF_TOKEN", False)
    except FileNotFoundError:
        token = False
    return pipeline(
        "text-classification", model=MODEL_ID, tokenizer=MODEL_ID, revision=REVISION,
        device="cpu", model_kwargs={"low_cpu_mem_usage": False}, token=token,
    )


def show_prediction(request_text):
    """Validate one request string and display its predicted class and confidence."""
    if not request_text.strip():
        st.warning("Paste a request or log entry first.")
        return
    if len(request_text) > MAX_CHARACTERS:
        st.warning(f"Choose an excerpt of up to {MAX_CHARACTERS:,} characters.")
        return
    try:
        classify = load_classifier()
        result = classify(request_text, truncation=True, max_length=MAX_TOKENS)[0]
    except (OSError, RuntimeError, ValueError):
        st.error("Could not run the classifier. Check the Hub connection and access settings, then retry.")
        return
    label = result["label"]
    st.subheader(label)
    st.metric("Model confidence", f"{result['score']:.1%}")
    st.write(REVIEW_ADVICE[label])


def main():
    """Render the input form and analyse the submitted request."""
    print("Patch v3 | Run D, epoch 4", flush=True)
    st.set_page_config(page_title="Bank SOC | Request review", page_icon="🔎")
    st.title("Web request review")
    st.caption(f"Bank SOC · Student ID {STUDENT_ID} · Model D, epoch 4")
    st.write("Teaching prototype for analyst review only. Production security decisions require independent controls.")
    with st.form("request_review"):
        request_text = st.text_area(
            "HTTP request or log entry", height=150,
            placeholder="GET /accounts/summary HTTP/1.1",
            help="Paste one entry. Classification uses the first 256 tokens, including special tokens.",
        )
        submitted = st.form_submit_button("Classify request", type="primary")
    if submitted:
        show_prediction(request_text)


if __name__ == "__main__":
    main()
