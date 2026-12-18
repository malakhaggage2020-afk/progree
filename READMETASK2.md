# Multi-Class Tweet Sentiment Classifier (TF-IDF + Logistic Regression)

A classical NLP pipeline that classifies tweets into **negative / neutral / positive**, built with Scikit-Learn and NLTK as part of the Progree AI internship (Task 2).

## Dataset
[`cardiffnlp/tweet_eval` (sentiment)](https://huggingface.co/datasets/cardiffnlp/tweet_eval) from Hugging Face.

| Split | Size |
|---|---|
| Train | 45,615 |
| Validation | 2,000 |
| Test | 12,284 |

Class distribution (train): neutral 20,673 · positive 17,849 · negative 7,093 (imbalanced, so `class_weight="balanced"` is used).

## Pipeline
1. **Cleaning**: lowercase, remove URLs, @mentions, `#` symbol, punctuation and digits.
2. **Stop-word removal** (NLTK). The negation words `not`, `no`, `nor` are kept because they flip sentiment.
3. **Lemmatization** with `WordNetLemmatizer`.
4. **TF-IDF**: `max_features=20000`, `ngram_range=(1, 2)`, `min_df=2`, fitted on the training set only (no data leakage).
5. **Models compared** on the validation set, then **GridSearchCV** (3-fold, scoring = macro-F1) on the best one.

Preprocessing example:

| Raw | Clean |
|---|---|
| `Sorry bout the stream last night I crashed out but will be on tonight for sure.` | `sorry bout stream last night crashed tonight sure` |

## Results

### Model comparison (validation set)
| Model | Macro-F1 | Weighted-F1 | Train time (s) |
|---|---|---|---|
| Logistic Regression | 0.637 | 0.662 | 16.05 |
| Linear SVM | 0.636 | 0.662 | 5.60 |
| Naive Bayes | 0.533 | 0.605 | 0.04 |

Best configuration after GridSearchCV: Logistic Regression, `C = 1` (CV macro-F1 = 0.617).

### Final evaluation (test set)
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| negative | 0.529 | 0.712 | 0.607 | 3,972 |
| neutral | 0.654 | 0.494 | 0.563 | 5,937 |
| positive | 0.551 | 0.570 | 0.561 | 2,375 |

**Accuracy:** 0.579 · **Macro-F1:** 0.577 · **Weighted-F1:** 0.577

Confusion matrix: see `confusion_matrix.png`.

## Analysis
- **Validation vs. test gap.** The test macro-F1 (0.577) is lower than validation (0.637). The test split of this benchmark is known to be harder, since its tweets come from a different set of topics and events than the training data.
- **Neutral is the hardest class.** It has the lowest recall (0.494): many neutral tweets are predicted as negative or positive, because neutral text has no strong lexical signal, while negative and positive have clear indicator words.
- **Top features.** Negative: *worst, hate, sad, suck, stupid*. Positive: *happy, love, excited, best, great, amazing*. Neutral features are mostly named entities (*kane, zayn, nirvana, murray*), which suggests the model learns topics rather than the absence of sentiment, and explains why neutral generalizes poorly.
- **Typical errors.** Sarcasm, questions with emojis (e.g. "How many more days until opening day? 😩"), and factual statements that contain emotionally charged words.

## Limitations and future work
- TF-IDF is a bag-of-words representation and ignores word order and context.
- Emojis are dropped by the cleaning step, although they carry strong sentiment.
- Possible improvements: keep or translate emojis, use sentence embeddings (e.g. `sentence-transformers`) with Logistic Regression, or fine-tune a transformer such as RoBERTa.

## Files
| File | Description |
|---|---|
| `task2_progree.ipynb` | Full notebook with outputs |
| `confusion_matrix.png` | Test-set confusion matrix |
| `sentiment_model.pkl`, `tfidf.pkl` | Trained model and vectorizer |

## Run it
Open the notebook in Google Colab and run all cells (Runtime → Run all). The dataset downloads automatically.

```python
import joblib
model, tfidf = joblib.load("sentiment_model.pkl"), joblib.load("tfidf.pkl")
```
