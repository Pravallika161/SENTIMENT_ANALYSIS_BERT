
import streamlit as st
import os

from predict import predict_sentiment


st.set_page_config(
    page_title="BERT Sentiment Analysis",
    page_icon="💬",
    layout="centered"
)


st.title("💬 Sentiment Analysis Using BERT")

st.write(
    "Analyze movie reviews using "
    "Bidirectional Encoder Representations "
    "from Transformers (BERT)."
)


MODEL_PATH = "models/bert-sentiment"


if not os.path.exists(MODEL_PATH):

    st.warning(
        "BERT model is not trained yet. "
        "Please run train.py first."
    )

else:

    review = st.text_area(
        "Enter your movie review:",
        placeholder="Type your review here..."
    )

    if st.button("Analyze Sentiment"):

        if review.strip():

            with st.spinner("Analyzing review..."):

                sentiment, confidence = predict_sentiment(
                    review
                )

            if sentiment == "POSITIVE":

                st.success("😊 Positive Sentiment")

            else:

                st.error("😞 Negative Sentiment")

            st.write(
                "Confidence:",
                f"{confidence * 100:.2f}%"
            )

        else:

            st.warning("Please enter a review.")
