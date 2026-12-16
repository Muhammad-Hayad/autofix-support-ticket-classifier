# Model Card — AutoFix Workshop Support Ticket Classifier

## 1. Model Overview

The AutoFix Workshop Support Ticket Classifier is a text classification model designed to assign automotive workshop support tickets to one of six predefined categories.

The model uses TF-IDF text features and Logistic Regression to classify customer ticket descriptions.

It is an experimental project developed using a small synthetic dataset. It is intended for demonstration and educational purposes, not unsupervised production use.

## 2. Intended Use

**Primary intended use:**
- Demonstrate automated categorization of automotive workshop support tickets.
- Provide an initial category suggestion to support workshop ticket routing.
- Explore text preprocessing, feature extraction, model training, evaluation, and API integration.

**Not intended for:**
- Making vehicle safety or repair decisions.
- Replacing a qualified mechanic or service advisor.
- Automatically dismissing, prioritizing, or resolving customer complaints without human review.
- Production deployment without further validation.

## 3. Classification Categories

The model predicts one of six categories:

| Category | Description |
|---|---|
| `engine` | Engine performance, warning lights, and engine-related complaints |
| `brakes` | Brake-system problems and braking complaints |
| `electrical` | Battery, wiring, lighting, and electrical-system issues |
| `maintenance` | Routine servicing and general vehicle maintenance |
| `transmission` | Clutch, gearbox, and transmission-related problems |
| `other` | Administrative enquiries, appointments, pricing, and general requests |

## 4. Dataset

The model was trained and evaluated using a synthetic dataset created for this project.

| Property | Value |
|---|---|
| Total tickets | 120 |
| Categories | 6 |
| Tickets per category | 20 |
| Training samples | 96 |
| Holdout test samples | 24 |
| Split | Stratified 80/20 |
| Random seed | 42 |

The dataset contains Pakistani customer names and locally relevant vehicle details. It does not represent a verified collection of real customer support tickets.

## 5. Preprocessing and Features

The text-processing pipeline includes:
- Converting ticket text to lowercase.
- Removing unnecessary extra whitespace.
- Extracting word-level TF-IDF features.
- Using unigrams and bigrams.
- Applying sublinear term frequency scaling.

The TF-IDF configuration uses:
- `lowercase=True`
- `ngram_range=(1, 2)`
- `min_df=1`
- `stop_words=None`
- `sublinear_tf=True`

The vectorizer is fitted on training data only and then used to transform the holdout test data.

During cross-validation, TF-IDF vectorization is included in a scikit-learn Pipeline so that it is independently fitted within each fold.

The final training process generated 916 TF-IDF features.

## 6. Model Details

**Selected model:** Logistic Regression

**Library:** scikit-learn

**Configuration:**
- `max_iter=1000`
- `random_state=42`

A `DummyClassifier` using the `most_frequent` strategy was used as the baseline.

Logistic Regression was selected because it performed better than the baseline in both cross-validation and holdout evaluation.

## 7. Evaluation Results

### 7.1 Five-Fold Stratified Cross-Validation

Cross-validation was performed on the 96 training samples.

| Model | Mean Accuracy | Accuracy Range |
|---|---:|---:|
| DummyClassifier | 15.63% | 15.00%–15.79% |
| Logistic Regression | 68.68% | 57.89%–78.95% |

Logistic Regression outperformed the baseline in all five folds.

### 7.2 Holdout Test Evaluation

Both models were evaluated on the separate 24-ticket test set.

| Model | Accuracy | Correct Predictions |
|---|---:|---:|
| DummyClassifier | 16.67% | 4/24 |
| Logistic Regression | 79.17% | 19/24 |

### 7.3 Per-Category Metrics

The following results are from the Logistic Regression holdout evaluation.

| Category | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Brakes | 0.75 | 0.75 | 0.75 |
| Electrical | 1.00 | 1.00 | 1.00 |
| Engine | 0.75 | 0.75 | 0.75 |
| Maintenance | 0.57 | 1.00 | 0.73 |
| Other | 1.00 | 0.75 | 0.86 |
| Transmission | 1.00 | 0.50 | 0.67 |
| **Macro Average** | **0.85** | **0.79** | **0.79** |

## 8. Error Analysis

The model made 5 incorrect predictions out of 24 holdout tickets, producing an error rate of 20.83%.

Key observations:
- Transmission had the lowest recall at 0.50.
- Maintenance had the lowest precision at 0.57.
- Two of the four transmission test tickets were misclassified.
- Some complaints were confused across related or overlapping categories.

The error-analysis report is available at:

`data/processed/error_analysis.csv`

Estimated operational impact levels in that report are rule-based assessments, not measured financial losses or confirmed vehicle damage.

## 9. Limitations and Risks

- The dataset contains only 120 synthetic tickets.
- The holdout test set contains only four tickets per category.
- Small test samples make individual category metrics sensitive to a single incorrect prediction.
- Synthetic language may not represent the variety, spelling mistakes, abbreviations, and wording found in real customer complaints.
- Word-level TF-IDF may not handle unfamiliar spellings and typos effectively.
- Similar complaints can overlap across categories.
- The model has not been validated on real workshop data.
- A predicted category may be incorrect, including for a safety-related complaint.

Predictions should therefore be reviewed by a human before any operational routing decision. Safety-related complaints should receive appropriate human attention regardless of the model prediction.

## 10. Deployment and Model Artifact

The trained vectorizer and classifier are saved together using Joblib:

`models/ticket_classifier.joblib`

The saved bundle contains:
- `vectorizer`
- `classifier`

The Flask REST API loads this bundle and provides:
- `GET /health` for service health checks.
- `POST /predict` for ticket category predictions.

To regenerate the model, run:

```bash
python src/validate_dataset.py
python src/clean_tickets.py
python src/text_features.py
python src/train_model.py
```

To run the automated tests:

```bash
python -m pytest -v
```

The model artifact is generated locally and is not required to be committed to the repository if it is excluded by `.gitignore`.

## 11. Future Improvements

- Collect and label a larger dataset of real workshop support tickets.
- Evaluate performance on an independent real-world test set.
- Investigate character-level n-grams to improve handling of spelling variations.
- Improve category boundaries for overlapping complaints.
- Monitor category-specific precision and recall.
- Add human review and feedback to improve future training data.
- Evaluate the model before considering production deployment.

## 12. Project Status

This model card documents the current experimental Logistic Regression classifier and its evaluation. Reported metrics describe performance on the project's synthetic dataset only and should not be interpreted as guaranteed performance on real workshop tickets.