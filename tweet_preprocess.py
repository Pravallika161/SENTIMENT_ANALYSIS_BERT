
from datasets import load_from_disk
from transformers import AutoTokenizer
from pathlib import Path

print("Loading TweetEval dataset...")

# Load locally saved dataset
dataset = load_from_disk("data/tweet_eval")

# Load pretrained BERT tokenizer
MODEL_NAME = "google-bert/bert-base-uncased"

print("Loading BERT tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Tokenization function
def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128
    )

print("\nTokenizing dataset...")

# Apply tokenization to all splits
tokenized_dataset = dataset.map(
    tokenize_function,
    batched=True,
    desc="Tokenizing TweetEval"
)

# Save tokenized dataset
output_path = Path("data/tweet_eval_tokenized")

tokenized_dataset.save_to_disk(str(output_path))

# Save tokenizer separately
tokenizer_path = Path("models/tweet-bert-tokenizer")
tokenizer.save_pretrained(str(tokenizer_path))

print("\nTokenization completed successfully!")

# Display tokenized dataset
print("\nTokenized Dataset:")
print(tokenized_dataset)

# Display one tokenized example
sample = tokenized_dataset["train"][0]

print("\nSample Input IDs:")
print(sample["input_ids"])

print("\nSample Attention Mask:")
print(sample["attention_mask"])

print("\nSample Label:")
print(sample["label"])

print("\nAll dataset splits:")

for split in tokenized_dataset:
    print(f"{split}: {len(tokenized_dataset[split])} samples")

print("\nBERT tokenization completed!")
