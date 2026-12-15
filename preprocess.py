
from transformers import AutoTokenizer


MODEL_NAME = "google-bert/bert-base-uncased"


def load_tokenizer():

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    return tokenizer


def preprocess_dataset(dataset, tokenizer):

    def tokenize_function(examples):

        return tokenizer(
            examples["text"],
            padding=False,
            truncation=True,
            max_length=256
        )

    tokenized_dataset = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=["text"]
    )

    return tokenized_dataset
