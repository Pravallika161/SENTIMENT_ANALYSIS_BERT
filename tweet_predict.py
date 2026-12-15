
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

MODEL_PATH = "models/tweet-bert-sentiment-final/best_model"

LABELS = ["negative", "neutral", "positive"]

print("Loading trained BERT model...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.eval()

print("BERT model loaded successfully!")


def predict_sentiment(text):

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=1)[0]

    predicted_id = int(torch.argmax(probabilities))

    return {
        "sentiment": LABELS[predicted_id],
        "score": float(probabilities[predicted_id])
    }


if __name__ == "__main__":

    print("\n===== BERT SENTIMENT ANALYSIS =====")

    while True:

        text = input("\nEnter text (or type exit): ").strip()

        if text.lower() == "exit":
            print("Program closed.")
            break

        if not text:
            print("Please enter some text.")
            continue

        result = predict_sentiment(text)

        print("\nPredicted Sentiment:", result["sentiment"])
        print("Model Score:", round(result["score"] * 100, 2), "%")
