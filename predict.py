
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline
)

MODEL_PATH = "models/bert-sentiment"


def load_sentiment_model():

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_PATH
    )

    sentiment_pipeline = pipeline(
        "text-classification",
        model=model,
        tokenizer=tokenizer,
        device=-1
    )

    return sentiment_pipeline


def predict_sentiment(text):

    sentiment_model = load_sentiment_model()

    result = sentiment_model(
        text,
        truncation=True,
        max_length=256
    )

    label = result[0]["label"]

    confidence = result[0]["score"]

    return label, confidence


if __name__ == "__main__":

    review = input("Enter a movie review: ")

    sentiment, confidence = predict_sentiment(review)

    print("\nPredicted Sentiment:", sentiment)

    print("Confidence:", round(confidence * 100, 2), "%")
