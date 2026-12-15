
import os

from transformers import (
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)

from load_data import load_imdb_dataset
from preprocess import (
    load_tokenizer,
    preprocess_dataset,
)

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


MODEL_NAME = "google-bert/bert-base-uncased"

MODEL_PATH = "models/bert-sentiment"


def compute_metrics(eval_pred):

    predictions, labels = eval_pred

    predictions = predictions.argmax(axis=-1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        labels,
        predictions,
        average="binary",
        zero_division=0
    )

    accuracy = accuracy_score(labels, predictions)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def train_model():

    print("Loading dataset...")

    train_data, test_data = load_imdb_dataset()

    print("Loading tokenizer...")

    tokenizer = load_tokenizer()

    print("Preprocessing dataset...")

    train_dataset = preprocess_dataset(
        train_data, tokenizer
    )

    test_dataset = preprocess_dataset(
        test_data, tokenizer
    )

    print("Loading BERT model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=2,
        id2label={
            0: "NEGATIVE",
            1: "POSITIVE"
        },
        label2id={
            "NEGATIVE": 0,
            "POSITIVE": 1
        }
    )

    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer
    )

    training_args = TrainingArguments(

        output_dir="results/checkpoints",

        eval_strategy="epoch",

        save_strategy="epoch",

        learning_rate=2e-5,

        per_device_train_batch_size=8,

        per_device_eval_batch_size=8,

        num_train_epochs=2,

        weight_decay=0.01,

        load_best_model_at_end=True,

        metric_for_best_model="accuracy",

        report_to="none",

        save_total_limit=1
    )

    trainer = Trainer(

        model=model,

        args=training_args,

        train_dataset=train_dataset,

        eval_dataset=test_dataset,

        processing_class=tokenizer,

        data_collator=data_collator,

        compute_metrics=compute_metrics
    )

    print("\nStarting BERT training...")

    trainer.train()

    os.makedirs(MODEL_PATH, exist_ok=True)

    trainer.save_model(MODEL_PATH)

    tokenizer.save_pretrained(MODEL_PATH)

    print("\nBERT model saved successfully!")

    print("\nFinal Evaluation:")

    print(trainer.evaluate())


if __name__ == "__main__":

    train_model()
