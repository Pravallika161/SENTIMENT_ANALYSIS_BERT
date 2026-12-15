
import torch
from datasets import load_from_disk
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import DataLoader
from transformers import DataCollatorWithPadding
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix
)

MODEL_PATH = "models/tweet-bert-smoke-test"
DATA_PATH = "data/tweet_eval_tokenized"

torch.set_num_threads(4)
device = torch.device("cpu")

print("Loading validation dataset...")
dataset = load_from_disk(DATA_PATH)
val_data = dataset["validation"].select_columns(
    ["input_ids", "attention_mask", "token_type_ids", "label"]
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()

collator = DataCollatorWithPadding(tokenizer=tokenizer)

loader = DataLoader(
    val_data,
    batch_size=4,
    shuffle=False,
    collate_fn=collator
)

predictions = []
actual_labels = []

print("\nEvaluating all validation examples...")

with torch.no_grad():
    for batch in loader:
        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        labels = batch["labels"]

        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            token_type_ids=batch["token_type_ids"]
        )

        preds = torch.argmax(outputs.logits, dim=1)

        predictions.extend(preds.cpu().tolist())
        actual_labels.extend(labels.cpu().tolist())

labels = ["negative", "neutral", "positive"]

print("\n===== FULL VALIDATION RESULTS =====")

print("Accuracy:", accuracy_score(actual_labels, predictions))

print("\nClassification Report:")
print(classification_report(
    actual_labels,
    predictions,
    target_names=labels,
    zero_division=0
))

print("Confusion Matrix:")
print(confusion_matrix(actual_labels, predictions))

print("\nFull validation evaluation completed!")
