# FUTURE_ML_02 — Support Ticket Classification & Priority Tagging

**Future Interns — Machine Learning Internship (Task 2)**  
**Author:** Jeevan DJ

## Overview
This project builds an NLP-based **Customer Support Ticket Classification & Priority Tagging** system on **8,469 support tickets** (`customer_support_tickets.csv`). It cleans and tokenizes raw ticket messages with **NLTK**, extracts **TF-IDF** n-gram features, compares three classic text classification models to predict **Ticket Type**, and applies a rule-based urgency tagger to assign **High / Medium / Low** priority levels.

---

## Project Structure
```text
FUTURE_ML_02/
├── data/
│   └── customer_support_tickets.csv
├── notebooks/
│   └── ticket_classification.ipynb
├── outputs/
│   ├── 01_ticket_distribution.png
│   ├── 02_confusion_matrix.png
│   ├── 03_model_comparison.png
│   ├── category_model_metrics.csv
│   └── priority_distribution.csv
├── requirements.txt
└── README.md
```

---

## Methodology
1. **Exploratory Data Analysis (EDA):** Inspected missing values, duplicate rows, and the class distribution across `Ticket Type` and `Ticket Priority`.
2. **Text Cleaning & Tokenization (NLTK):**
   - Replaced `{product_purchased}` placeholders with the actual product name from `Product Purchased`.
   - Combined `Ticket Subject` and `Ticket Description`.
   - Lowercased text, removed punctuation/numbers via regex, tokenized with `word_tokenize`, removed English stopwords, and lemmatized words using `WordNetLemmatizer`.
3. **Feature Extraction (Leak-Free TF-IDF):**
   - Split data into **80% train / 20% test** using stratified sampling (`stratify=y`).
   - Fit `TfidfVectorizer(max_features=5000, ngram_range=(1, 2))` strictly on the training set before transforming test tickets.
4. **Model Training & Evaluation:** Trained and compared **Logistic Regression**, **Linear SVM (`LinearSVC`)**, and **Multinomial Naive Bayes** using Accuracy, Weighted F1-score, Classification Report, and Confusion Matrix.
5. **Priority Tagging (`High` / `Medium` / `Low`):** Applied urgency keyword rules for fast triage (flagging critical terms such as *urgent*, *hacked*, *charged twice*, *crash*, and *payment failed* as `High` priority).

---

## Results

### Ticket Category Classification (Test Set)
| Model | Accuracy | Weighted F1 |
|---|---:|---:|
| **Logistic Regression** | **0.2125** | **0.2121** |
| Linear SVM | 0.2084 | 0.2082 |
| Multinomial Naive Bayes | 0.2025 | 0.2013 |

### Priority Tagging Distribution (Rule-Based, 8,469 Tickets)
| Priority | Ticket Count | Share |
|---|---:|---:|
| **High** | 1,435 | 16.9% |
| **Medium** | 7,025 | 82.9% |
| **Low** | 9 | 0.1% |

> **Data Quality Observation (Honest Finding):**  
> With 5 balanced `Ticket Type` classes, random guessing scores ~20.0%. All three models score between **20.3% and 21.3%**, showing that the synthetic Kaggle dataset's template-generated ticket descriptions have very weak correlation with the assigned `Ticket Type` labels. The NLP pipeline, leak-free TF-IDF split, model comparison, confusion matrix, and priority triage logic are fully working and ready to drop onto real production support logs.

---

## Visualizations

### 1. Ticket Category & Priority Distribution
![Ticket Distribution](outputs/01_ticket_distribution.png)

### 2. Confusion Matrix — Ticket Type (Logistic Regression)
![Confusion Matrix](outputs/02_confusion_matrix.png)

### 3. Model Performance Comparison
![Model Comparison](outputs/03_model_comparison.png)

---

## How to Run
```bash
pip install -r requirements.txt
jupyter notebook notebooks/ticket_classification.ipynb
```
Run all cells from top to bottom. NLTK automatically downloads `punkt`, `punkt_tab`, `stopwords`, and `wordnet` on first run.
