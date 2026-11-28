# Fake News Detection Project

## Project Overview
This project aims to develop and evaluate machine learning models for detecting fake news. In an era where misinformation can spread rapidly, identifying and classifying news articles as 'fake' or 'true' is crucial. This notebook demonstrates a complete workflow, from data loading and preprocessing to model training, evaluation, and interpretability.

## Dataset
The dataset used consists of two CSV files:
- `Fake.csv`: Contains articles labeled as fake news (Label: 0).
- `True.csv`: Contains articles labeled as true news (Label: 1).
dataset link: https://www.kaggle.com/datasets/rahulogoel/isot-fake-news-dataset
These datasets were combined, labeled, and then shuffled to create a balanced dataset for model training.

## Data Preprocessing
1.  **Content Combination**: The `title` and `text` columns were merged into a new 'content' column for a more comprehensive input to the models.
2.  **Text Cleaning**: A custom function was applied to:
    - Convert text to lowercase.
    - Remove non-alphabetic characters.
    - Remove English stop words (e.g., 'the', 'is', 'a').
3.  **Feature Extraction & Tokenization**:
    - **TF-IDF Vectorization**: For traditional machine learning models (Logistic Regression, Random Forest), `TfidfVectorizer` was used to convert the cleaned text into numerical feature vectors.
    - **Tokenization and Padding**: For the LSTM model, sequence integers and pad sequences were used.
    - **BERT Tokenizer**: For the BERT model, the specialized pre-trained `bert-base-uncased` tokenizer was used directly on the combined raw text.

## Models Implemented
Four different machine learning models were trained and evaluated:

1.  **Logistic Regression** (Baseline)
2.  **Random Forest Classifier** (Ensemble)
3.  **Long Short-Term Memory (LSTM) Network** (RNN)
4.  **BERT (Bidirectional Encoder Representations from Transformers)**: A State-of-the-Art pretrained Transformer model fine-tuned for sequence classification.

## Model Performance
All models were evaluated based on classification accuracy on a held-out test set.

| Model                 | Accuracy (approx.) |
| :-------------------- | :----------------- |
| Logistic Regression   | 98.85%             |
| Random Forest         | 99.83%             |
| LSTM NN               | 98.44%             |
| BERT Transformer      | 100.00%            |

*Note: The BERT Transformer achieved an exceptional 100.00% evaluation accuracy, demonstrating the immense capability of pre-trained state-of-the-art architectures in understanding rich textual context and nuances.* 

## Model Interpretability (LIME)
Local Interpretable Model-agnostic Explanations (LIME) was integrated to understand individual predictions. It helps identify which words in a given news article contribute most to its classification, providing valuable transparency.

## Setup and Dependencies
To run this notebook, you will need the following libraries:
- `pandas`
- `numpy`
- `scikit-learn`
- `tensorflow` (Keras)
- `torch` (PyTorch)
- `transformers` (Hugging Face)
- `lime`
- `shap`
- `matplotlib`
- `seaborn`
