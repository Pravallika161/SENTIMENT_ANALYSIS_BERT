
import streamlit as st
import torch
import pandas as pd
from datetime import datetime
from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.models.auto.modeling_auto import AutoModelForSequenceClassification

# PAGE CONFIG
st.set_page_config(
    page_title="BERT Sentiment Analyzer",
    page_icon="💬",
    layout="wide"
)

MODEL_PATH = "models/tweet-bert-sentiment-final/best_model"
LABELS = ["Negative", "Neutral", "Positive"]

# CUSTOM CSS
st.markdown("""
<style>
.title {
    font-size: 38px;
    font-weight: 800;
    color: #263b63;
}
.subtitle {
    color: #64748b;
    font-size: 17px;
}
</style>
""", unsafe_allow_html=True)

# LOAD MODEL
@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    return tokenizer, model

with st.spinner("Loading BERT model..."):
    tokenizer, model = load_model()

# SESSION STATE
if "history" not in st.session_state:
    st.session_state.history = []

if "result" not in st.session_state:
    st.session_state.result = None

if "user_text" not in st.session_state:
    st.session_state.user_text = ""

def clear_input():
    st.session_state.user_text = ""
    st.session_state.result = None

# HEADER
st.markdown(
    '<div class="title">💬 BERT Sentiment Analyzer</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">AI-powered text classification using fine-tuned BERT.</div>',
    unsafe_allow_html=True
)

st.write("")

# PROJECT INFORMATION
c1, c2, c3 = st.columns(3)

c1.info("🧠 **Model**\n\nBERT Base Uncased")
c2.info("📊 **Dataset**\n\nTweetEval Sentiment")
c3.info("🎯 **Classes**\n\nNegative | Neutral | Positive")

st.divider()

# INPUT SECTION
st.subheader("✍️ Enter Your Text")

text = st.text_area(
    "Type your sentence or review:",
    key="user_text",
    placeholder="Example: I absolutely love this product!",
    height=130
)

# SAMPLE TEXTS
st.write("**Try sample examples:**")

s1, s2, s3 = st.columns(3)

if s1.button("😊 Positive Example"):
    st.session_state.user_text = "I absolutely love this! It is amazing."
    st.session_state.result = None
    st.rerun()

if s2.button("😞 Negative Example"):
    st.session_state.user_text = "This is terrible. I am very disappointed."
    st.session_state.result = None
    st.rerun()

if s3.button("😐 Neutral Example"):
    st.session_state.user_text = "The meeting starts at 10 AM."
    st.session_state.result = None
    st.rerun()

a1, a2 = st.columns(2)

with a1:
    analyze = st.button(
        "🔍 Analyze Sentiment",
        type="primary",
        use_container_width=True
    )

with a2:
    st.button(
        "🗑️ Clear Text",
        on_click=clear_input,
        use_container_width=True
    )

# PREDICTION
if analyze:

    if not text.strip():
        st.warning("Please enter some text.")

    else:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        with torch.no_grad():
            outputs = model(**inputs)

        probs = torch.softmax(outputs.logits, dim=1)[0]

        pred_id = int(torch.argmax(probs))
        sentiment = LABELS[pred_id]

        result = {
            "Text": text,
            "Sentiment": sentiment,
            "Model Score (%)": round(probs[pred_id].item() * 100, 2),
            "Negative (%)": round(probs[0].item() * 100, 2),
            "Neutral (%)": round(probs[1].item() * 100, 2),
            "Positive (%)": round(probs[2].item() * 100, 2),
            "Date and Time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }

        st.session_state.result = result

        st.session_state.history.append(result)

# DISPLAY CURRENT RESULT
if st.session_state.result:

    result = st.session_state.result

    st.divider()
    st.subheader("📊 Sentiment Analysis Results")

    if result["Sentiment"] == "Positive":
        st.success("😊 Positive Sentiment Detected")
    elif result["Sentiment"] == "Negative":
        st.error("😞 Negative Sentiment Detected")
    else:
        st.info("😐 Neutral Sentiment Detected")

    c1, c2 = st.columns(2)

    c1.metric("Predicted Sentiment", result["Sentiment"])
    c2.metric("Model Score", f'{result["Model Score (%)"]:.2f}%')

    st.subheader("📈 Individual Sentiment Scores")

    for label in LABELS:
        score = result[f"{label} (%)"]
        st.write(f"**{label} — {score:.2f}%**")
        st.progress(score / 100)

    st.caption("Model scores are not calibrated probabilities.")

# PREDICTION HISTORY
st.divider()
st.subheader("📚 Prediction History")

if st.session_state.history:

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    csv = history_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Prediction History (CSV)",
        data=csv,
        file_name="bert_sentiment_history.csv",
        mime="text/csv"
    )

    if st.button("Clear Prediction History"):
        st.session_state.history = []
        st.session_state.result = None
        st.rerun()

else:
    st.info("Your prediction history will appear here.")

# ---------------- MODEL EVALUATION METRICS ----------------

st.divider()
st.subheader("🎯 Model Evaluation Results")

st.write(
    "Performance of the fine-tuned BERT model "
    "on the untouched TweetEval test dataset."
)

st.caption("Test dataset: 12,284 samples")

m1, m2, m3, m4 = st.columns(4)

m1.metric("Accuracy", "67.93%")
m2.metric("Precision", "67.23%")
m3.metric("Recall", "69.33%")
m4.metric("Macro F1-score", "67.96%")

st.info(
    "These metrics represent the model's test-set performance, "
    "not the confidence score of an individual prediction."
)

# FOOTER
st.divider()

st.markdown("""
<center>
<b>BERT Sentiment Analysis Project</b><br>
Built using Python, PyTorch, Hugging Face Transformers and Streamlit.
</center>
""", unsafe_allow_html=True)
