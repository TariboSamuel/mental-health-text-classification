# Evaluation Results Summary

Results recorded from `notebooks/mental-health-analysis-nlp.ipynb` on the stratified held-out test set (5,595 samples).

## Model Performance & Error Analysis

| Model | Hyperparameters / Setup | Accuracy | Weighted F1 | Distress Recall | False Negatives | False Positives |
| --- | --- | --- | --- | --- | --- | --- |
| **Multinomial Naive Bayes** | `alpha=1.0` (5-fold GridSearchCV, TF-IDF 1–2 grams) | 90% | 0.91 | 0.96 | 115 | 435 |
| **Linear SVM (`LinearSVC`)** | `C=1.0`, `loss='hinge'` (5-fold GridSearchCV, TF-IDF 1–2 grams) | 92% | 0.92 | 0.91 | 237 | 206 |
| **1D-CNN** | `Embedding(20000, 100)`, `Conv1D(128, 5)`, `MAX_SEQUENCE_LENGTH=90` | 91% | 0.91 | — | 240 | — |
| **Bi-LSTM** | `Embedding(20000, 100)`, `Bidirectional(LSTM(64, dropout=0.2, recurrent_dropout=0.2))` | — | — | 0.93 | 182 | — |

## Key Takeaways

- **Linear SVM** ranked first on overall accuracy (92%) and weighted F1 (0.92), with balanced precision (0.92 on both classes) and 93% Neutral recall.
- **Bi-LSTM** achieved the strongest clinical trade-off: 0.93 Distress recall and 182 false negatives (55 fewer missed distress posts than Linear SVM and 58 fewer than 1D-CNN).
- **Multinomial Naive Bayes** achieved the highest Distress recall (0.96) and fewest false negatives (115), but over-predicted Distress with 435 false positives (0.86 Distress precision, 0.85 Neutral recall).
- **1D-CNN** reached 91% test accuracy (peak validation accuracy 90.9%, Epoch 1 `val_loss=0.2155`), performing comparably to Linear SVM.
