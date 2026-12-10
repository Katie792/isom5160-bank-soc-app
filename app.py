"""Streamlit interface for the ISOM5160 bank SOC request classifier."""

import streamlit as st
from transformers import pipeline
from html import escape

MODEL_ID = "Katie792/isom5160-web-attack-detector"
REVISION = "cc374e8563245a4355e82a97d52584ab1f27faa8"
STUDENT_ID = "21358125"
MAX_TOKENS = 256
MAX_CHARACTERS = 20_000
REVIEW_ADVICE = {
    "Payload": "Prioritise this request for analyst review.",
    "Benign": "Use the routine review queue.",
}

PAGE_STYLE = """
<style>
.stMainBlockContainer { max-width: 54rem; padding-top: 3.7rem; padding-bottom: 2rem; }
.soc-hero, .soc-result, .soc-footer { font-family: Inter, "Segoe UI", sans-serif; }
.soc-hero {
    position: relative; isolation: isolate; overflow: hidden; padding: 27px 34px 30px;
    background: linear-gradient(110deg, #102d32 30%, #15483f 100%);
    border-radius: 18px; color: #f6fffc;
}
.soc-hero::after {
    content: ""; position: absolute; z-index: -1; inset: 0 0 0 45%; opacity: .7;
    background: repeating-radial-gradient(circle at 91% 73%, transparent 0 24px,
        #93dfc932 25px 26px, transparent 27px 42px),
        repeating-linear-gradient(0deg, transparent 0 27px, #a9eddb0d 28px 29px),
        repeating-linear-gradient(90deg, transparent 0 27px, #a9eddb0d 28px 29px);
}
.soc-brand { color: #a2e7d3; font-size: .77rem; font-weight: 700; letter-spacing: .15em; }
.soc-hero h1 { color: #f6fffc; font-size: clamp(2rem, 5vw, 3.15rem); letter-spacing: -.045em;
    line-height: 1.06; margin: 17px 0 10px; padding: 0; font-weight: 650; }
.soc-hero p { color: #d0e6df; margin: 0; font-size: 1rem; }
[data-testid="stForm"] { background: white; padding: 23px 27px; border: 1px solid #cddbd6;
    border-radius: 16px; box-shadow: 0 3px 12px #1c392d08; }
[data-testid="stTextArea"] label p { font-weight: 650; }
[data-testid="stTextArea"] textarea { font-family: "IBM Plex Mono", Consolas, monospace; font-size: .94rem; }
.soc-result { background: #e8f6ef; border: 1px solid #b7dbca; border-left: 5px solid #197452;
    padding: 17px 24px; border-radius: 12px; display: flex; justify-content: space-between;
    gap: 18px; align-items: center; flex-wrap: wrap; }
.soc-result.payload { background: #fff2e7; border-color: #ead0b6; border-left-color: #b55b1e; }
.soc-result strong { display: block; color: #18332e; font-size: 1.55rem; }
.soc-result p { margin: 2px 0 0; font-size: .94rem; }
.soc-result small { display: block; color: #485b54; font-size: .82rem; }
.soc-footer { border-top: 1px solid #ccd8d3; padding: 13px 2px; font-size: .82rem; color: #4c625d; }
.soc-meta { display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; font-weight: 600; }
.soc-footer p { margin: 6px 0 0; font-size: inherit; }
@media(max-width: 600px) {
    .soc-hero { padding: 24px 20px; }
    [data-testid="stForm"] { padding: 18px 16px; }
}
</style>
"""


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
    st.html(f"""
        <section class="soc-result {label.lower()}" aria-label="Classification result">
          <div><small>Predicted class</small><strong>{escape(label)}</strong>
          <p>{REVIEW_ADVICE[label]}</p></div>
          <div><small>Model confidence</small><strong>{result['score']:.1%}</strong></div>
        </section>
    """)


def main():
    """Render the input form and analyse the submitted request."""
    print("Patch v4 | Run D, epoch 4", flush=True)
    st.set_page_config(page_title="Bank SOC | Request review", page_icon=":material/shield:")
    st.html(PAGE_STYLE)
    st.html("""
        <section class="soc-hero">
          <div class="soc-brand">BANK SOC</div>
          <h1>Web request review</h1>
          <p>Screen an HTTP request or log entry for signs of a web attack.</p>
        </section>
    """)
    with st.form("request_review"):
        request_text = st.text_area(
            "HTTP request or log entry", height=130,
            placeholder="GET /accounts/summary HTTP/1.1",
            help="Paste one entry. Classification uses the first 256 tokens, including special tokens.",
        )
        submitted = st.form_submit_button("Classify request", type="primary", icon=":material/search:")
    if submitted:
        show_prediction(request_text)
    st.html(f"""
        <footer class="soc-footer"><div class="soc-meta">
          <span>DistilBERT · Model D, epoch 4</span><span>Student ID {STUDENT_ID}</span></div>
          <p>Teaching prototype for analyst review only. Production security decisions require independent controls.</p>
        </footer>
    """)


if __name__ == "__main__":
    main()
