# AutoFix Workshop — Project Handover

## Completed Work

The project implements an end-to-end automotive workshop support ticket classification system.

Completed components include:
- Synthetic dataset creation, validation, and text cleaning.
- Stratified train/test splitting and TF-IDF feature extraction.
- Logistic Regression training and DummyClassifier baseline comparison.
- Five-fold stratified cross-validation and holdout evaluation.
- Error analysis with a generated CSV report.
- Flask REST API with prediction, health-check, and input validation endpoints.
- Automated tests covering the main project components.
- README documentation and model card.

The latest automated test run completed successfully with **40 passing tests**.

## Key Decisions and Trade-offs

- **Logistic Regression:** Selected because it outperformed the DummyClassifier baseline. Its limitation is that it may not capture complex language patterns as effectively as more advanced models.

- **Word-level TF-IDF:** Used unigrams and bigrams for a simple, interpretable text representation. The trade-off is that spelling mistakes and unusual words may not match the learned vocabulary. Character-level n-grams could help, but were not evaluated.

- **Preventing data leakage:** The vectorizer was fitted only on training data and used to transform test data. Cross-validation used a Scikit-learn Pipeline to fit a separate vectorizer within each fold. This prevents evaluation data from influencing feature extraction, at the cost of a slightly more complex workflow.

- **Synthetic dataset:** Used to develop and test the workflow without real customer data. The limitation is that synthetic tickets may not reflect real workshop language, spelling variations, or customer behaviour.

- **Evaluation strategy:** Five-fold stratified cross-validation was combined with a separate holdout test set. This provides multiple performance estimates, but the small dataset can cause results to vary between splits.

- **Metric selection:** Accuracy summarizes overall performance, while precision, recall, F1-score, and macro averages reveal category-level weaknesses. The trade-off is that multiple metrics require more interpretation than accuracy alone.

- **Flask:** Selected for its lightweight REST API and straightforward model integration. The current implementation does not include production features such as authentication, monitoring, or scaling.

## Evaluation Summary

- Holdout accuracy: 79.17% (19 out of 24 tickets).
- Cross-validation mean accuracy: 68.68%.
- Holdout error rate: 20.83% (5 out of 24 tickets).

These results are preliminary because the dataset is small and synthetic. They do not establish real-world performance.

## Not Included

- Training and validation on real workshop customer tickets.
- Character-level n-gram comparison.
- A publicly hosted production API.
- Automated workshop routing without human review.
- Production monitoring and feedback collection.

## Recommended Next Steps

1. Collect and label a larger dataset of real workshop tickets.
2. Evaluate the classifier on independent real-world data.
3. Investigate spelling variations and overlapping ticket categories.
4. Deploy the API in a suitable hosting environment after further validation.
5. Introduce human review and prediction monitoring before operational use.

## Project Resources

- GitHub repository: https://github.com/Muhammad-Hayad/autofix-support-ticket-classifier
- Main documentation: `README.md`
- Model documentation: `model_card.md`
- Prediction API: `src/api.py`
- Error report: `data/processed/error_analysis.csv`