# Incremental Forecasting of Toxicity in Online Conversations

A DistilBERT-GRU approach to predicting personal attacks before they happen.

*Natural Language Processing course project*

## Overview

Most toxicity detectors judge one comment at a time, after it has been posted. This project also asks whether a conversation is *heading towards* a personal attack, using only the messages seen so far.

It has two phases:

1. **Comment classification.** TF-IDF + Logistic Regression, CNN, BiLSTM and DistilBERT are trained to detect toxic comments.
2. **Conversation forecasting.** The fine-tuned DistilBERT encodes each message, and a GRU reads the messages in order, giving an attack probability after every turn.

```
message ─► DistilBERT ─► [768-d embedding + toxicity score] ─► GRU ─► P(personal attack)
```

## Datasets

| Dataset | Used for | How to get it |
|---|---|---|
| Jigsaw Toxic Comment (`train.csv`) | Comment classifiers | Download from the Kaggle *Toxic Comment Classification Challenge* |
| Conversations Gone Awry (Wikipedia talk pages) | Conversation forecasting | Downloaded by the notebook through ConvoKit |

After cleaning and duplicate removal, Jigsaw has 159,564 comments, of which 9.58% are toxic. It is split about 72/8/20 into train, validation and test sets.

## What the notebook covers

- Text cleaning and exploratory data analysis
- Comment classifiers, with a hyperparameter grid for CNN and BiLSTM
- Multi-seed training, bootstrap confidence intervals and paired comparisons
- Per-category results, calibration, error analysis and an identity-term bias probe
- Word-level prefix evaluation (how early in a comment toxicity can be detected)
- GRU forecasting with per-turn metrics, warning lead and false alarms

## Results

Comment-level results on the Jigsaw test set, as reported in the paper:

| Model | F1 (toxic) | Notes |
|---|---|---|
| **DistilBERT** | **0.8335** | Accuracy 96.84%, ROC-AUC 0.9866 |
| CNN | 0.7846 | |
| BiLSTM | 0.7768 | |
| TF-IDF + LR (threshold 0.5) | not reported | Precision 0.6410, recall 0.8643 |

DistilBERT's F1 on partial comments rises from 0.426 (first 3 words) to 0.729 (10 words) and 0.826 (50 words).

**Conversation-level status:** the DistilBERT-GRU pipeline is implemented in the notebook, but its results are not yet reported in the paper.

## How to run

1. Open `ED1.ipynb` in [Google Colab](https://colab.research.google.com/).
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Upload the Jigsaw `train.csv` to `/content/train.csv`.
4. Run all cells in order.

The first cell installs `wordcloud` and `convokit`. The other libraries used are PyTorch, Transformers, scikit-learn, NumPy, pandas, Matplotlib and Seaborn.

Training takes a while: the grid search and multiple seeds repeat many runs. The notebook also writes a sample of misclassified comments to `/content/error_audit_sample.csv` for manual review.

## Repository structure

| File | Description |
|---|---|
| `ED1.ipynb` | Code for all experiments |
| `NLP_.pdf` | Research paper |
| `Similarity_NLP_.pdf` | Turnitin similarity report (7% overall; bibliography, cited text and matches under 8 words excluded) |
| `AI_NLP_.pdf` | Turnitin AI writing report (score below the 20% display threshold, so no exact figure is shown) |

## Limitations and future work

- Early-warning performance still needs to be reported and compared with other forecasting methods.
- Training data is English Wikipedia text, so results may not carry over to other platforms or languages.
- Possible extensions: other encoders (BERT, RoBERTa), attention, explainability, bias mitigation and real-time deployment.

This model is meant to support human moderators, not to make moderation decisions on its own.

## Authors

Abhishek Deewakar, Arpit, Amarjeet Yadav, Aryan Tomar and Arnav Singh

Department of CSE (AI), KIET, Ghaziabad
