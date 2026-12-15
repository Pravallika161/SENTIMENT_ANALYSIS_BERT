
from datasets import load_dataset
from collections import Counter
from pathlib import Path

print("Loading TweetEval Sentiment Dataset...")

# Download the official TweetEval sentiment dataset
dataset = load_dataset(
    "cardiffnlp/tweet_eval",
    "sentiment"
)

print("\nDataset loaded successfully!")

# Display dataset information
print("\nDataset Structure:")
print(dataset)

# Display features
print("\nDataset Features:")
print(dataset["train"].features)

# Sentiment label names
label_names = dataset["train"].features["label"].names

print("\nSentiment Classes:")
for index, name in enumerate(label_names):
    print(f"{index}: {name}")

# Display number of samples in each split
print("\nDataset Split Information:")

for split in dataset:
    print(f"{split}: {len(dataset[split])} samples")

# Display class distribution
print("\nTraining Data Class Distribution:")

label_counts = Counter(dataset["train"]["label"])

for label, count in sorted(label_counts.items()):
    print(f"{label_names[label]}: {count}")

# Display sample tweets
print("\nSample Tweets:")

for i in range(5):
    sample = dataset["train"][i]

    print(f"\nTweet {i + 1}: {sample['text']}")
    print(f"Sentiment: {label_names[sample['label']]}")

# Save dataset locally
output_path = Path("data/tweet_eval")
output_path.parent.mkdir(parents=True, exist_ok=True)

dataset.save_to_disk(str(output_path))

print("\nTweetEval dataset saved successfully!")
print(f"Location: {output_path}")
