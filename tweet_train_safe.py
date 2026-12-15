
import torch
from torch.utils.data import DataLoader
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from tqdm import tqdm
from pathlib import Path

# ---------------- CONFIGURATION ----------------

MODEL_PATH = "models/tweet-bert-sentiment"
DATA_PATH = "data/tweet_eval_tokenized"
SAVE_PATH = "models/tweet-bert-smoke-test"

BATCH_SIZE = 4
GRADIENT_ACCUMULATION = 2
EPOCHS = 1

TRAIN_SAMPLES = 256
VALIDATION_SAMPLES = 128

LEARNING_RATE = 2e-5
NUM_THREADS = 4

# ---------------- DEVICE ----------------

torch.set_num_threads(NUM_THREADS)
device = torch.device("cpu")

print("Using device:", device)

# ---------------- LOAD DATA ----------------

print("\nLoading TweetEval dataset...")
dataset = load_from_disk(DATA_PATH)

train_data = dataset["train"].select(range(TRAIN_SAMPLES))
val_data = dataset["validation"].select(range(VALIDATION_SAMPLES))

columns = ["input_ids", "attention_mask", "token_type_ids", "label"]

train_data = train_data.select_columns(columns)
val_data = val_data.select_columns(columns)

# ---------------- TOKENIZER ----------------

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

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

# ---------------- LOAD EXISTING MODEL ----------------

print("\nLoading existing TweetEval model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.config.id2label = {
    0: "negative",
    1: "neutral",
    2: "positive"
}

model.config.label2id = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

model.to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

# ---------------- TRAINING ----------------

print("\nStarting small training test...")

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    optimizer.zero_grad()

    progress = tqdm(train_loader, desc=f"Epoch {epoch + 1}")

    for step, batch in enumerate(progress):

        batch = {
            key: value.to(device)
            for key, value in batch.items()
        }

        outputs = model(**batch)

        loss = outputs.loss
        total_loss += loss.item()

        (loss / GRADIENT_ACCUMULATION).backward()

        if (step + 1) % GRADIENT_ACCUMULATION == 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )
            optimizer.step()
            optimizer.zero_grad()

        progress.set_postfix(loss=f"{loss.item():.4f}")

    # Handle any remaining accumulated gradients
    if (step + 1) % GRADIENT_ACCUMULATION != 0:
        optimizer.step()
        optimizer.zero_grad()

    print(
        "\nAverage Training Loss:",
        round(total_loss / len(train_loader), 4)
    )

# ---------------- VALIDATION ----------------

print("\nEvaluating model...")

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

precision, recall, macro_f1, _ = (
    precision_recall_fscore_support(
        actual_labels,
        predictions,
        average="macro",
        zero_division=0
    )
)

print("\n===== VALIDATION RESULTS =====")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"Macro F1:  {macro_f1:.4f}")

# ---------------- SAVE TEST MODEL ----------------

Path(SAVE_PATH).mkdir(parents=True, exist_ok=True)

model.save_pretrained(SAVE_PATH)
tokenizer.save_pretrained(SAVE_PATH)

print("\nSmoke-test model saved successfully!")
print("Location:", SAVE_PATH)
print("\nSmall training test completed!")
