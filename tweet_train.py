
import torch
from torch.utils.data import DataLoader
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding
)
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, f1_score
from tqdm import tqdm
from pathlib import Path

# Configuration
MODEL_NAME = "google-bert/bert-base-uncased"
DATA_PATH = "data/tweet_eval_tokenized"
SAVE_PATH = "models/tweet-bert-sentiment"

BATCH_SIZE = 8
EPOCHS = 2
LEARNING_RATE = 2e-5

device = torch.device("cpu")

print("Using device:", device)

# Load tokenized dataset
print("\nLoading TweetEval dataset...")
dataset = load_from_disk(DATA_PATH)

# Keep only model input columns
columns = ["input_ids", "attention_mask", "token_type_ids", "label"]

train_data = dataset["train"].select_columns(columns)
val_data = dataset["validation"].select_columns(columns)

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Dynamic padding
collator = DataCollatorWithPadding(tokenizer=tokenizer)

train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collator
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collator
)

# Load pretrained BERT for 3-class classification
print("\nLoading BERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3
)

model.to(device)

# Optimizer
optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

# Training and validation
best_f1 = 0.0

for epoch in range(EPOCHS):

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")

    model.train()
    total_loss = 0

    progress = tqdm(train_loader, desc="Training")

    for batch in progress:

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        outputs = model(**batch)

        loss = outputs.loss
        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        progress.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(train_loader)

    print(f"\nAverage Training Loss: {avg_loss:.4f}")

    # Validation
    model.eval()

    predictions = []
    actual_labels = []

    with torch.no_grad():

        for batch in tqdm(val_loader, desc="Validation"):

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

    accuracy = accuracy_score(actual_labels, predictions)
    macro_f1 = f1_score(
        actual_labels,
        predictions,
        average="macro"
    )

    print(f"Validation Accuracy: {accuracy:.4f}")
    print(f"Validation Macro F1: {macro_f1:.4f}")

    # Save best model
    if macro_f1 > best_f1:

        best_f1 = macro_f1

        Path(SAVE_PATH).mkdir(  
            parents=True,
            exist_ok=True
        )

        model.save_pretrained(SAVE_PATH)
        tokenizer.save_pretrained(SAVE_PATH)

        print("Best model saved successfully!")

print("\nTweetEval BERT training completed!")
print(f"Best Validation Macro F1: {best_f1:.4f}")
