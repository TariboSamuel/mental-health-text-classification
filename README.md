# Mental Health Text Classification

A comparative NLP study evaluating traditional machine learning baselines against deep learning architectures for detecting psychological distress in online mental health communities.

## Project Overview

This project classifies unstructured social media posts into two categories:
- **0 — Neutral**: General discussion and everyday conversation.
- **1 — Distress**: Posts expressing psychological distress or emotional strain.

The notebook [notebooks/mental-health-analysis-nlp.ipynb](notebooks/mental-health-analysis-nlp.ipynb) covers data cleaning, exploratory data analysis (EDA), text normalization (lemmatization, stopword removal, URL/punctuation stripping), feature extraction, model training, and clinical error analysis.

## Repository Structure

```text
mental-health-text-classification/
├── README.md
├── notebooks/
│   └── mental-health-analysis-nlp.ipynb
├── requirements.txt
├── results/
│   └── evaluation-results/
│       └── evaluation-summary.md
└── LICENSE
```

## Dataset

- **Source**: [Mental Health Corpus](https://github.com/nidub/Mental_Health_Corpus)
- **Size**: 27,977 raw entries (27,972 unique entries after removing 5 duplicates)
- **Class Balance**: 14,134 Neutral (50.5%) / 13,838 Distress (49.5%)
- **Splits**: Stratified 72% train (20,139) / 8% validation (2,238) / 20% test (5,595)

## Models Evaluated

1. **Multinomial Naive Bayes** — Tuned via 5-fold `GridSearchCV` over TF-IDF unigrams & bigrams (`max_features=10000`, `sublinear_tf=True`).
2. **Linear SVM (`LinearSVC`)** — Tuned via 5-fold `GridSearchCV` over TF-IDF features.
3. **1D Convolutional Neural Network (1D-CNN)** — `Embedding(20000, 100)` + `Conv1D(128, kernel_size=5)` + `GlobalMaxPooling1D` with `EarlyStopping` and `ReduceLROnPlateau`.
4. **Bidirectional LSTM (Bi-LSTM)** — `Embedding(20000, 100)` + `Bidirectional(LSTM(64, dropout=0.2, recurrent_dropout=0.2))` with `EarlyStopping` and `ReduceLROnPlateau`.

## Key Results

| Model | Overall Accuracy | Weighted F1 | Distress Recall | False Negatives (Missed Distress) |
| --- | --- | --- | --- | --- |
| **Linear SVM** | **92%** | **0.92** | 0.91 | 237 |
| **Bi-LSTM** | — | — | **0.93** | **182** |
| **1D-CNN** | 91% | 0.91 | — | 240 |
| **Multinomial Naive Bayes** | 90% | 0.91 | 0.96 | 115 *(435 FP)* |

- **Best General-Purpose Model**: **Linear SVM** (highest overall accuracy at 92% and balanced precision/recall).
- **Best Risk-Sensitive Model**: **Bi-LSTM** (0.93 Distress recall with 55 fewer missed distress posts than Linear SVM).

See [results/evaluation-results/evaluation-summary.md](results/evaluation-results/evaluation-summary.md) for the full breakdown.

## Getting Started

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Open and run `notebooks/mental-health-analysis-nlp.ipynb` in Jupyter, Google Colab, or Kaggle (expects `mental_health.csv` from the Mental Health Corpus).

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
