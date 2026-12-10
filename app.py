"""Classify web requests for the ISOM5160 bank SOC teaching prototype."""

import streamlit as st

MODEL_ID = "Katie792/isom5160-web-attack-detector"
REVISION = "cc374e8563245a4355e82a97d52584ab1f27faa8"
STUDENT_ID = "21358125"
PATCH = "Patch v6"
MAX_TOKENS = 256
MAX_CHARACTERS = 20_000
REVIEW_ADVICE = {
    "Payload": "Possible attack. Send this entry to an analyst for review.",
    "Benign": "Looks routine. Keep this entry in the normal review queue.",
}


@st.cache_resource(show_spinner="Loading the model...")
def load_classifier():
    """Return the CPU pipeline using the published model and its matching tokenizer."""
    from transformers import pipeline

    try:
        token = st.secrets.get("HF_TOKEN", False)
    except FileNotFoundError:
        token = False
    print("Model access: " + ("Streamlit secret" if token else "anonymous"), flush=True)
    return pipeline(
        "text-classification", model=MODEL_ID, tokenizer=MODEL_ID, revision=REVISION,
        device="cpu", model_kwargs={"low_cpu_mem_usage": False}, token=token,
    )


def show_prediction(request_text):
    """Check the submitted text and display a prediction or a helpful message. Returns None."""
    if not request_text.strip():
        st.warning("Enter a request or log entry first.")
        return
    if len(request_text) > MAX_CHARACTERS:
        st.warning(f"This entry is too long. Paste an excerpt of up to {MAX_CHARACTERS:,} characters.")
        return
    try:
        classifier = load_classifier()
        result = classifier(request_text, truncation=True, max_length=MAX_TOKENS)[0]
    except (ImportError, OSError, RuntimeError, ValueError):
        st.error("The classifier is unavailable. Please try again in a moment.")
        return

    label = result["label"]
    st.subheader("Result")
    st.write(f"**{label}** · {result['score']:.1%} model confidence")
    st.write(REVIEW_ADVICE[label])


def main():
    """Display the homework form and handle one submission. Takes no arguments and returns None."""
    print(PATCH, flush=True)
    st.set_page_config(page_title="Web request classifier")
    st.title("Web request classifier")
    st.caption(f"ISOM5160 Homework 3 · Student ID {STUDENT_ID}")
    st.write("The sample below is a request parameter: `id=777` identifies record 777. "
             "Click Classify to try it, or replace it with one web request or log entry.")
    with st.form("request_review"):
        request_text = st.text_area(
            "Request or log entry", value="id=777", height=100,
        )
        st.caption(f"The model reads the first {MAX_TOKENS} tokens, including special tokens.")
        submitted = st.form_submit_button("Classify")
    if submitted:
        show_prediction(request_text)
    st.caption("Teaching prototype only. Production security decisions require independent controls.")


if __name__ == "__main__":
    main()
