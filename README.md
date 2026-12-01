# Amazon Review Category Classifier

Predicts the product category of an Amazon review from its title and text, at three levels of detail.

- **Data:** 40,000 training and 10,000 validation reviews (not included in this repo).
- **Targets:** Cat1 (6 classes), Cat2 (64 classes) and Cat3 (464 classes, filtered to the 204 classes with 30+ samples).
- **Models:** Logistic Regression, Multinomial Naive Bayes and Linear SVM, each with Bag-of-Words and TF-IDF features.
- **Pre-processing:** lowercasing, HTML/URL removal, tokenising, stopword removal and lemmatising; the title is added twice to up-weight it.

## Results (best model: TF-IDF + Linear SVM, validation set)

| Target | Classes | Accuracy | Macro F1 |
|---|---|---|---|
| Cat1 | 6 | 0.9547 | 0.9549 |
| Cat2 | 64 | 0.8872 | 0.8180 |
| Cat3 (filtered) | 204 | 0.8848 | 0.8439 |

Cat1 beat Cat2 by 0.137 macro F1, as hypothesised. Naive Bayes degraded with TF-IDF on the finer targets. Cat3 is scored on a filtered subset, so it is not comparable to the full 464-class problem. No cross-validation was used beyond the provided train/validation split.

## Run

Notebook outputs are cleared. Put the train and validation CSVs next to the notebook and run all cells (pandas, scikit-learn, nltk, matplotlib).
