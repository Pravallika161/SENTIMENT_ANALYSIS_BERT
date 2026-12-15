
from datasets import load_dataset


def load_imdb_dataset(train_samples=5000, test_samples=1000):

    print("Downloading IMDb dataset...")

    dataset = load_dataset("stanfordnlp/imdb")

    train_data = dataset["train"].shuffle(seed=42)
    test_data = dataset["test"].shuffle(seed=42)

    train_data = train_data.select(
        range(min(train_samples, len(train_data)))
    )

    test_data = test_data.select(
        range(min(test_samples, len(test_data)))
    )

    print("Dataset loaded successfully!")

    print("Training samples:", len(train_data))
    print("Testing samples:", len(test_data))

    return train_data, test_data


if __name__ == "__main__":

    train_data, test_data = load_imdb_dataset()

    print("\nSample review:")
    print(train_data[0]["text"])

    print("\nSentiment:", train_data[0]["label"])
