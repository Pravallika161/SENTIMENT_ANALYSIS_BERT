# Sentiment Analysis Using BERT

## 1. Project Overview
This project implements a three-class sentiment analysis system using a fine-tuned BERT (Bidirectional Encoder Representations from Transformers) model.

It predicts whether a given text expresses:
- Negative sentiment
- Neutral sentiment
- Positive sentiment

The project uses the TweetEval Sentiment dataset and provides an interactive web application built with Streamlit.

## 2. Objectives
- Understand and implement BERT for NLP.
- Perform text classification using deep learning.
- Fine-tune a pre-trained BERT model.
- Evaluate model performance.
- Build an interactive sentiment analysis application.

## 3. Technologies Used
- Python
- BERT
- PyTorch
- Hugging Face Transformers
- TweetEval Dataset
- Streamlit
- Pandas
- Scikit-learn
- Google Colab

## 4. Dataset
**Dataset:** TweetEval Sentiment  
**Source:** Cardiff NLP – Hugging Face

The dataset contains three sentiment classes:
- 0 – Negative
- 1 – Neutral
- 2 – Positive

Dataset splits:
- Training: 45,615 samples
- Validation: 2,000 samples
- Testing: 12,284 samples

## 5. Model Details
- Pre-trained model: BERT Base Uncased
- Fine-tuning: 3 epochs
- Maximum sequence length: 128
- Learning rate: 2e-5
- Number of classes: 3

## 6. Model Evaluation

The model was evaluated on the untouched test dataset.

| Metric | Score |
|---|---:|
| Accuracy | 67.93% |
| Precision | 67.23% |
| Recall | 69.33% |
| Macro F1-score | 67.96% |

## 7. Application Features
- Enter custom text for sentiment prediction.
- View predicted sentiment.
- View individual class confidence scores.
- Try sample positive, negative, and neutral texts.
- View prediction history.
- Download prediction history as CSV.
- View model evaluation metrics.

## 8. How to Run the Project

### Step 1: Clone or download the project

### Step 2: Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 3: Install dependencies

```powershell
pip install -r requirements.txt
```

### Step 4: Run the Streamlit application

```powershell
streamlit run tweet_app.py
```

### Step 5: Open the application

Open the local URL displayed in your terminal, usually:

`http://localhost:8501`

## 9. Project Structure

```text
Sentiment_Analysis_BERT/
│
├── data/
├── models/
│   └── tweet-bert-sentiment-final/
│       └── best_model/
├── results/
├── tweet_load_data.py
├── tweet_preprocess.py
├── tweet_train.py
├── tweet_evaluate.py
├── tweet_predict.py
├── tweet_app.py
├── TweetEval_BERT_Full_Training.ipynb
├── requirements.txt
└── README.md
```

## 10. Future Enhancements
- Improve model accuracy.
- Support multilingual sentiment analysis.
- Deploy the application online.
- Add sentiment visualizations and analytics.

## 11. Conclusion
This project demonstrates how a pre-trained BERT model can be fine-tuned for sentiment classification. It combines NLP, deep learning, model evaluation, and Streamlit application development in one practical project.