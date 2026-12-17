# Sentiment Analysis Using BERT

A three-class sentiment analysis application built using a fine-tuned **BERT (Bidirectional Encoder Representations from Transformers)** model. It classifies text into Negative, Neutral, and Positive sentiments through an interactive Streamlit web application.

## Live Demo

**Streamlit Application:** [https://sentimentanalysisbert-6ybfcbui8fztjugvr9yba6.streamlit.app]

**Hugging Face Model:** [Tweet BERT Sentiment Final](https://huggingface.co/Pravallika-161/tweet-bert-sentiment-final)

---

## 1. Project Overview

This project implements a deep learning-based sentiment classification system using BERT.

The model analyzes input text and predicts one of three sentiment categories:

- **Negative**
- **Neutral**
- **Positive**

It uses the TweetEval Sentiment dataset and a fine-tuned BERT Base Uncased model.

## 2. Project Objectives

- Understand and implement BERT for Natural Language Processing.
- Perform text classification using deep learning.
- Fine-tune a pre-trained transformer model.
- Evaluate model performance using standard classification metrics.
- Develop and deploy an interactive machine learning application.

## 3. Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| BERT | Pre-trained transformer model |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Model loading and fine-tuning |
| TweetEval | Sentiment analysis dataset |
| Pandas | Data handling |
| Scikit-learn | Model evaluation |
| Streamlit | Web application |
| Google Colab | Model training using GPU |

## 4. Dataset

**Dataset:** TweetEval – Sentiment  
**Source:** Cardiff NLP – Hugging Face

The dataset contains three sentiment labels:

| Label | Sentiment |
|---|---|
| 0 | Negative |
| 1 | Neutral |
| 2 | Positive |

### Dataset Distribution

| Dataset Split | Number of Samples |
|---|---:|
| Training | 45,615 |
| Validation | 2,000 |
| Testing | 12,284 |
| **Total** | **59,899** |

## 5. Model Architecture and Training

- **Pre-trained Model:** BERT Base Uncased
- **Architecture:** BERT Sequence Classification
- **Number of Classes:** 3
- **Training Epochs:** 3
- **Maximum Sequence Length:** 128
- **Learning Rate:** 2e-5
- **Training Environment:** Google Colab with Tesla T4 GPU

The pre-trained BERT model was fine-tuned on the TweetEval sentiment training dataset to learn sentiment-specific language patterns.

## 6. Model Evaluation

The model was evaluated using the untouched test dataset.

### Overall Performance

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 67.93% |
| Precision | 67.23% |
| Recall | 69.33% |
| Macro F1-Score | 67.96% |

### Class-wise Performance

| Sentiment | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Negative | 0.72 | 0.67 | 0.69 |
| Neutral | 0.69 | 0.66 | 0.67 |
| Positive | 0.61 | 0.76 | 0.67 |

These results provide an overview of the model's performance across all three sentiment classes.

## 7. Application Features

- Enter custom text for sentiment prediction.
- Predict Negative, Neutral, or Positive sentiment.
- View individual sentiment confidence scores.
- Try sample texts for all three sentiment classes.
- Maintain prediction history.
- Download prediction history as a CSV file.
- View model evaluation metrics through the application.

## 8. Application Screenshots

### Home Page
![Application Home](screenshots/home.png)

### Positive Sentiment Prediction
![Positive Result](screenshots/Positive_result.png)

### Neutral Sentiment Prediction
![Neutral Result](screenshots/neutral_result.png)

### Negative Sentiment Prediction
![Negative Result](screenshots/negative_result.png)

### Model Evaluation Metrics
![Model Metrics](screenshots/model_metrics.png)

## 9. How to Run the Project Locally

### Step 1: Clone the Repository

```bash
git clone https://github.com/Pravallika161/SENTIMENT_ANALYSIS_BERT.git
```

### Step 2: Navigate to the Project Folder

```bash
cd SENTIMENT_ANALYSIS_BERT
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run tweet_app.py
```

### Step 7: Open the Application

Open the local URL displayed in your terminal:

```text
http://localhost:8501
```

**Note:** The application requires access to the fine-tuned model files from the configured Hugging Face repository or a locally available model directory.

## 10. Project Structure

```text
Sentiment_Analysis_BERT/
│
├── data/
├── models/
│   └── tweet-bert-sentiment-final/
│       └── best_model/
├── results/
├── screenshots/
│   ├── home.png
│   ├── Positive_result.png
│   ├── neutral_result.png
│   ├── negative_result.png
│   └── model_metrics.png
│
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

## 11. Future Enhancements

- Improve classification performance.
- Explore advanced transformer models.
- Extend support for multilingual sentiment analysis.
- Add more interactive sentiment visualizations.
- Improve model efficiency and deployment.

## 12. Learning Outcomes

Through this project, I gained practical experience in:

- Natural Language Processing (NLP).
- Transformer architecture and BERT.
- Fine-tuning pre-trained models.
- Text preprocessing and classification.
- Model evaluation and performance analysis.
- Building interactive applications using Streamlit.
- Deploying machine learning applications.

## 13. Conclusion

This project demonstrates the practical application of BERT for three-class sentiment analysis. It brings together Natural Language Processing, deep learning, model evaluation, and web application development in a single project.

---

## Author

**K. Pravallika**  
B.Tech – Computer Science and Engineering (AI & ML)

GitHub: [Pravallika161](https://github.com/Pravallika161)
