# AutoFix Workshop â€” Support Ticket Classifier

## Project Handover: Completed Work, Limitations, and Next Steps

### What Was Done
- Created an end-to-end automotive support ticket classification system.
- Generated and validated a dataset of 120 synthetic workshop tickets across six categories.
- Implemented text cleaning and TF-IDF feature extraction.
- Trained and evaluated a Logistic Regression classifier against a DummyClassifier baseline.
- Added cross-validation, error analysis, and automated tests (40 passing).
- Developed a Flask REST API for ticket predictions.
- Documented installation, setup, usage, screenshots, model results, and design decisions.
- Recorded and published an end-to-end project demonstration: [Watch the AutoFix Workshop Demo](https://github.com/Muhammad-Hayad/autofix-support-ticket-classifier/releases/tag/v1.0-demo).

### What Was Left Out
- Evaluation using real workshop customer data.
- Character-level TF-IDF comparison.
- Production deployment, monitoring, and automated ticket routing.

### What I Would Do Next
- Collect real workshop support tickets and evaluate the model on them.
- Test performance with spelling mistakes and unfamiliar descriptions.
- Compare word-level and character-level TF-IDF.
- Deploy the API after further validation.
- Introduce human review and prediction monitoring.

## Project Overview

AutoFix Workshop needs a machine-learning system that can automatically classify customer support tickets into relevant categories.

This project aims to develop a reliable text-classification solution that helps workshop employees understand customer complaints, organize incoming requests, and direct tickets to the appropriate service area.

The system uses realistic automotive workshop support tickets and natural-language processing techniques to identify the main issue described by a customer.

## Project Objectives

- Create a realistic and consistently labelled support-ticket dataset.
- Clean and prepare customer ticket text for machine learning.
- Extract meaningful numerical text features.
- Train and evaluate classification models.
- Analyze incorrect predictions and improve model performance.
- Develop an API for making predictions.
- Document the model, its limitations, and usage.

## Ticket Categories

The initial classification system uses six categories.

| Category | Description |
|---|---|
| `engine` | Engine faults, overheating, misfires, unusual engine noise, warning lights, and engine-related diagnostic requests. |
| `brakes` | Brake pads, brake fluid, braking noise, pedal problems, and other braking-system faults. |
| `electrical` | Battery, alternator, starter motor, wiring, lighting, and electrical-system problems. |
| `maintenance` | Routine servicing, oil changes, filter replacements, fluid checks, and preventive maintenance. |
| `transmission` | Gearbox, clutch, transmission fluid, gear slipping, and gear-shifting problems. |
| `other` | General enquiries, appointment requests, pricing questions, and other non-technical requests. |

## Labelling Rules and Category Boundaries

Each ticket receives one primary category based on the customer's main reason for contacting the workshop.

- **Engine:** Engine faults, warning lights, or suspected engine problems requiring diagnosis belong to `engine`, even if the customer says the vehicle drives normally.
- **Brakes:** Problems involving braking performance, brake components, or brake-system warnings belong to `brakes`.
- **Electrical:** Battery, alternator, starter motor, wiring, and lighting problems belong to `electrical`.
- **Maintenance:** Routine or preventive servicing belongs to `maintenance` when no active fault or warning is the main reason for the visit.
- **Transmission:** Gearbox, clutch, and gear-shifting problems belong to `transmission`.
- **Other:** This category is limited to general enquiries and non-technical requests. It must not be used as a default label for unclear technical complaints.

### Engine vs. Maintenance Boundary

Tickets reporting an engine warning light or suspected engine fault are labelled `engine`, even when the customer says the car drives normally.

For example, "engine light on, car drives fine" is an engine diagnostic request.

Tickets requesting routine servicing without an active fault or warning as the main concern are labelled `maintenance`.

When both routine servicing and an engine warning are mentioned, the primary reason for contacting the workshop determines the category. If the engine warning is the main concern, the ticket belongs to `engine`.

### Unclear or Incomplete Tickets

A technical complaint that does not provide enough information should not automatically receive the `other` label. The system should request additional details from the customer rather than making an unsupported classification.

### Multiple Issues

When a ticket mentions more than one problem, assign the category corresponding to the customer's primary concern.

## Dataset

The project uses synthetic automotive workshop support tickets with Pakistani customer names and locally relevant vehicle details.

The dataset includes:

- Ticket ID
- Customer name
- Vehicle information
- Customer's original ticket description
- Assigned category

The original dataset and prepared dataset are stored separately to preserve the original ticket information.

The initial dataset contains 120 labelled tickets distributed equally across six categories, with 20 tickets per category.

## Project Structure

```text
autofix-support-ticket-classifier/
â”‚
â”œâ”€â”€ data/
â”‚   â”œâ”€â”€ raw/
â”‚   â”‚   â””â”€â”€ tickets.csv
â”‚   â””â”€â”€ processed/
â”‚       â”œâ”€â”€ tickets_cleaned.csv
â”‚       â”œâ”€â”€ ticket_features_train.csv
â”‚       â”œâ”€â”€ ticket_features_test.csv
â”‚       â””â”€â”€ error_analysis.csv
â”‚
â”œâ”€â”€ models/
â”‚   â””â”€â”€ ticket_classifier.joblib  (generated locally; ignored by Git)
â”‚
â”œâ”€â”€ src/
â”‚   â”œâ”€â”€ validate_dataset.py
â”‚   â”œâ”€â”€ clean_tickets.py
â”‚   â”œâ”€â”€ text_features.py
â”‚   â”œâ”€â”€ train_model.py
â”‚   â””â”€â”€ error_analysis.py
â”‚
â”œâ”€â”€ tests/
â”‚   â”œâ”€â”€ test_clean_tickets.py
â”‚   â”œâ”€â”€ test_text_features.py
â”‚   â”œâ”€â”€ test_train_model.py
â”‚   â””â”€â”€ test_error_analysis.py
â”‚
â”œâ”€â”€ .gitignore
â”œâ”€â”€ README.md
â””â”€â”€ requirements.txt
```


## Setup and Installation

**Prerequisite:** Python 3.11 is required. Make sure Python 3.11 is installed before proceeding.

Clone the repository and navigate to the project directory.

Create and activate a Python virtual environment.

**Windows PowerShell:**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

Upgrade pip and install the project dependencies:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Verify the Python version:

```bash
python --version
```

The expected version is Python 3.11.x.


## Dataset Validation

Run the dataset validation script:

```bash
python src/validate_dataset.py
```

The script checks:

- CSV column structure
- Total ticket count
- Missing values
- Duplicate ticket IDs
- Category distribution
- Valid category labels

## Text Cleaning

Run the text-cleaning script:

```bash
python src/clean_tickets.py
```

The script preserves the original ticket descriptions and generates a separate cleaned dataset at:

`data/processed/tickets_cleaned.csv`

The cleaning process normalizes Unicode text, converts text to lowercase, and removes unnecessary whitespace.

## Text Feature Extraction

The project uses **TF-IDF (Term Frequencyâ€“Inverse Document Frequency)** to convert customer ticket descriptions into numerical features that machine-learning algorithms can process.

Run the feature extraction script:

```bash
python src/text_features.py
```

The script reads `data/processed/tickets_cleaned.csv`, performs a stratified training/testing split, and generates two separate feature files:

- `data/processed/ticket_features_train.csv`
- `data/processed/ticket_features_test.csv`

Each output contains ticket IDs, category labels, and numerical TF-IDF feature values.

### Training and Testing Split

The dataset is divided using an 80/20 stratified split.

- Training data: 96 tickets (80%).
- Testing data: 24 tickets (20%).

The split uses:

- `test_size=0.20`
- `stratify=labels`
- `random_state=42`

Stratification preserves the category distribution across both sets.

| Category | Training Tickets | Testing Tickets |
|---|---:|---:|
| `brakes` | 16 | 4 |
| `electrical` | 16 | 4 |
| `engine` | 16 | 4 |
| `maintenance` | 16 | 4 |
| `other` | 16 | 4 |
| `transmission` | 16 | 4 |
| **Total** | **96** | **24** |

### Preventing Data Leakage

The TF-IDF vectorizer is fitted only on the training text using `fit_transform()`.

The testing text is processed using `transform()` with the already-fitted vectorizer.

This ensures that the vocabulary and IDF weights are learned from training data only. Information from the testing data is not used to fit the vectorizer.

Both feature matrices use the same vocabulary and therefore have the same number of columns.

### TF-IDF Configuration

The vectorizer uses the following settings:

- `ngram_range=(1, 2)`: Extracts individual words (unigrams) and two-word phrases (bigrams).
- `min_df=1`: Keeps terms that appear in at least one training ticket.
- `stop_words=None`: Preserves words such as "not" that can change the meaning of a workshop complaint.
- `sublinear_tf=True`: Applies logarithmic term-frequency scaling to reduce the impact of repeated words.
- `lowercase=True`: Keeps text features consistent.

This configuration helps capture workshop-specific expressions such as "engine warning", "brake pedal", "not working", and "oil change".

### Feature Extraction Results

The latest feature extraction run produced the following results:

| Measurement | Result |
|---|---:|
| Total tickets | 120 |
| Training tickets | 96 |
| Testing tickets | 24 |
| Training vocabulary features | 916 |
| Training matrix dimensions | 96 Ã— 916 |
| Testing matrix dimensions | 24 Ã— 916 |

The vocabulary contains 916 features because it is learned exclusively from the 96 training tickets. Words appearing only in testing data are not added to the vocabulary.

### Handling Unseen Words

When the testing data contains words that were not present in the training vocabulary, `TfidfVectorizer` ignores those unknown terms during transformation rather than raising an error.

This means an entirely unfamiliar ticket could produce a feature vector with no non-zero values if none of its words are known to the fitted vocabulary.

An automated test verifies this behaviour.

Character-level n-grams have not been added at this stage. Although they may help identify spelling variations and typos, they can increase the number of dimensions and make the feature representation harder to explain. Their usefulness should be evaluated against the small dataset before adding that complexity.

## Model Training and Evaluation

### Model Training

Two models were trained and compared:

- **DummyClassifier:** Used as a baseline with the `most_frequent` strategy.
- **Logistic Regression:** Used as the main support ticket classification model.

The existing stratified 80/20 train-test split was preserved:

- Training set: 96 tickets
- Testing set: 24 tickets
- TF-IDF features: 916

The TF-IDF vectorizer was fitted on the training data only and then used to transform the testing data to prevent data leakage.

### Cross-Validation

To evaluate model consistency beyond a single train-test split, 5-fold stratified cross-validation was performed using the 96 training tickets.

A scikit-learn Pipeline was used to combine TF-IDF vectorization and classification. This ensures that the vectorizer is fitted independently within each fold, preventing information leakage between training and validation data.

| Model | Mean Accuracy | Accuracy Range |
|---|---:|---:|
| DummyClassifier | 15.63% | 15.00%â€“15.79% |
| Logistic Regression | 68.68% | 57.89%â€“78.95% |

Logistic Regression outperformed the baseline in all five folds.

### Final Holdout Test Evaluation

After cross-validation, both models were evaluated on the separate 24-ticket test set.

| Model | Accuracy | Correct Predictions |
|---|---:|---:|
| DummyClassifier | 16.67% | 4/24 |
| Logistic Regression | 79.17% | 19/24 |

The Logistic Regression model achieved higher accuracy than the baseline on the holdout test set.

### Classification Metrics

The Logistic Regression classification report produced the following results:

| Category | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| Brakes | 0.75 | 0.75 | 0.75 |
| Electrical | 1.00 | 1.00 | 1.00 |
| Engine | 0.75 | 0.75 | 0.75 |
| Maintenance | 0.57 | 1.00 | 0.73 |
| Other | 1.00 | 0.75 | 0.86 |
| Transmission | 1.00 | 0.50 | 0.67 |
| **Macro Average** | **0.85** | **0.79** | **0.79** |

The confusion matrix was also used to examine classification errors. Transmission tickets had the lowest recall, while maintenance had lower precision due to incorrect predictions from other categories.

### Model Saving

The trained TF-IDF vectorizer and Logistic Regression classifier were saved together using Joblib:

`models/ticket_classifier.joblib`

The saved bundle contains:

- `vectorizer`
- `classifier`
- 
To regenerate the model, run:

```bash
python src/train_model.py
```

### Evaluation Limitations

The dataset contains 120 synthetic support tickets, with only four tickets per category in the holdout test set. Therefore, individual test-set metrics can change significantly with just one incorrect prediction.

Cross-validation provides a broader view of model performance, but the results should still be treated as an initial evaluation rather than evidence of production readiness. Evaluation on a larger dataset containing real workshop tickets would be needed to assess generalization more reliably.


## Error Analysis

### Running Error Analysis

After training the model, run the error-analysis script:

```bash
python src/error_analysis.py
```

The script loads the cleaned ticket dataset, held-out test features, and saved model. It compares actual ticket categories with model predictions.

The analysis reports:

- Total number of tickets analysed.
- Number and percentage of incorrect predictions.
- Errors grouped by actual ticket category.
- Confusion pairs showing actual and predicted categories.
- Estimated operational impact of misclassified tickets.

### Inspecting the Error Report

The script generates a detailed CSV report at:

`data/processed/error_analysis.csv`

The report includes ticket IDs, customer names, vehicle information, original ticket descriptions, actual categories, predicted categories, error status, estimated impact, and impact explanations.

The CSV can be opened in Excel or inspected using Python or PowerShell.

### Error Analysis Results

The analysis was performed on the 24-ticket held-out test set.

| Measurement | Result |
|---|---:|
| Tickets analysed | 24 |
| Correct predictions | 19 |
| Misclassified tickets | 5 |
| Error rate | 20.83% |

### Examples of Misclassified Tickets

The following examples show how the classifier incorrectly assigned categories to some held-out workshop tickets:

| Ticket ID | Ticket Description | Actual Category | Predicted Category | Estimated Impact |
|---|---|---|---|---|
| AF-1027 | Brake oil level keeps going down. Please inspect. | `brakes` | `maintenance` | Critical |
| AF-1095 | Clutch makes noise when I press the pedal. | `transmission` | `brakes` | High |
| AF-1115 | I need a copy of my previous service invoice. | `other` | `maintenance` | Low |

These examples highlight different classification problems. The brake-related ticket was incorrectly routed to routine maintenance despite its critical estimated impact. The clutch complaint was confused with a braking issue, while an administrative invoice request was incorrectly classified as maintenance.

These impact levels are rule-based estimates derived from the actual ticket categories, not confirmed vehicle damage or measured financial losses.

#### Errors by Actual Category

| Category | Misclassified | Error Rate |
|---|---:|---:|
| `brakes` | 1/4 | 25% |
| `electrical` | 0/4 | 0% |
| `engine` | 1/4 | 25% |
| `maintenance` | 0/4 | 0% |
| `other` | 1/4 | 25% |
| `transmission` | 2/4 | 50% |

Transmission had the highest error rate, with two of its four test tickets incorrectly classified.

#### Confusion Pairs

| Actual Category | Predicted Category | Errors |
|---|---|---:|
| `transmission` | `brakes` | 1 |
| `other` | `maintenance` | 1 |
| `brakes` | `maintenance` | 1 |
| `engine` | `maintenance` | 1 |
| `transmission` | `engine` | 1 |

#### Estimated Operational Impact

| Impact Level | Misclassified Tickets |
|---|---:|
| Critical | 1 |
| High | 3 |
| Medium | 0 |
| Low | 1 |

These impact levels are estimated using the actual ticket category. They represent potential workshop routing risks, not measured financial losses or confirmed vehicle damage.

A brake-system complaint incorrectly routed to routine maintenance is particularly concerning because it may delay attention to a safety-related issue.

### Limitations

The analysis is based on only 24 synthetic held-out tickets, with four tickets per category. Consequently, one incorrect prediction changes a category's error rate by 25 percentage points.

The operational impact levels are rule-based estimates rather than assessments from actual workshop repair costs or technician feedback.

A larger dataset containing real workshop tickets and expert-reviewed severity labels would be needed for more reliable operational risk assessment.

## Running Tests

Run the complete test suite from the project root:

```bash
python -m pytest -v
```

The project contains 40 automated tests covering data cleaning, feature extraction, model training, error analysis, and API functionality.

Error-analysis tests cover successful predictions, empty or invalid data, missing and duplicate ticket IDs, category mismatches, empty ticket text, and error-summary calculations.

Latest test result: **40 passed in 9.17 seconds**.
## Technologies

### Currently Used

- Python 3.11
- CSV
- Regular Expressions
- Scikit-learn
- TF-IDF (unigrams and bigrams)
- DummyClassifier baseline
- Logistic Regression
- Scikit-learn Pipeline
- Stratified 5-fold Cross-Validation
- Joblib
- Pytest

### Future Improvements

- Deployment to a production hosting environment
- Evaluation using real workshop ticket data
- Character-level TF-IDF comparison
- Production monitoring and prediction feedback


## Design Decisions and Trade-offs

### Operational Impact Assessment

Misclassified tickets are assigned estimated operational impact levels based on their actual categories.

The system uses the following impact levels:

- Critical: Brakes
- High: Engine and transmission
- Medium: Electrical
- Low: Maintenance and other

Each misclassified ticket also receives an explanation in the error-analysis CSV report.

This approach makes potential workshop routing risks easier to understand and prioritise. The trade-off is that impact is assigned at category level, so individual ticket severity may differ within the same category. These levels are estimates, not measured financial losses or confirmed vehicle damage. Real workshop cost data and expert-reviewed severity labels would be needed for more accurate assessment.

### Category Design

The initial system uses six broad categories instead of creating a separate category for every individual repair issue.

This keeps the classification system manageable and understandable for workshop employees. The trade-off is that the `other` category may contain different types of general requests. It is intentionally restricted to non-technical enquiries.

### TF-IDF Feature Extraction

TF-IDF was selected because it provides a straightforward and interpretable way to convert workshop ticket text into numerical features without requiring a large language model or extensive computing resources.

Both unigrams and bigrams are included so the system can recognize individual terms as well as meaningful phrases.

### Word-Level TF-IDF vs. Character-Level N-Grams

I chose word-level TF-IDF with unigrams and bigrams instead of character-level n-grams for the initial feature extraction.

This approach produces fewer dimensions and makes the extracted features easier to inspect and explain to the workshop client. However, it may be less effective at handling spelling mistakes, typos, and variations in how customers write technical terms.

Character-level n-grams could help with these variations, but they may increase feature dimensionality and complexity. I have therefore deferred them until their benefits can be evaluated using a larger dataset.

### Preventing Data Leakage

The vectorizer is fitted only on training data and then used to transform testing data.

This prevents the testing vocabulary and IDF information from influencing feature extraction during evaluation.

### Preserving Negation and Rare Terms

Stop-word removal is disabled to preserve words such as "not", which can reverse the meaning of a customer complaint.

The minimum document frequency is set to one so potentially important but uncommon workshop terms are not discarded from the small training dataset.

The trade-off is a larger vocabulary containing some less useful terms.

### Unseen Words and Tokenization

Unknown words are ignored by the fitted word-level TF-IDF vocabulary during transformation. Character n-grams may improve robustness to spelling variations, but they are deferred until their benefits can be evaluated against the additional feature complexity.

### Feature Storage

The training and testing feature matrices are exported as separate CSV files for easy inspection and compatibility with common data tools.

The matrices are stored in dense CSV format, which is manageable for the current dataset but can become inefficient as the vocabulary and dataset grow. Sparse storage may be more suitable for a larger production dataset.

### Evaluation Considerations

The dataset is relatively small, with 120 synthetic tickets and only four testing tickets per category. Therefore, individual test-set metrics can change significantly with just one incorrect prediction.

To address this limitation, 5-fold stratified cross-validation is performed on the training set. The evaluation includes mean accuracy, accuracy range, per-class precision, recall, F1-score, and a confusion matrix.

The results provide an initial assessment of model performance, but further evaluation using a larger dataset of real workshop tickets is necessary to assess generalization reliably.

## Project Status

The following components have been implemented:

- Dataset generation and validation
- Text cleaning and preprocessing
- Stratified train/test splitting
- Training-only TF-IDF feature extraction
- DummyClassifier baseline and Logistic Regression training
- 5-fold stratified cross-validation
- Holdout test evaluation and classification metrics
- Model saving using Joblib
- Error analysis by actual ticket category
- Confusion-pair analysis
- Estimated operational impact assessment
- CSV error-analysis report generation
- Flask prediction API with input validation and error handling
- Automated tests (40 passing)
- Model documentation (`model_card.md`)
- Project handover documentation (`HANDOVER.md`)
- Screenshots of the main project components

### Remaining Work

- Production deployment and evaluation using real workshop customer data.
- Further testing with spelling variations and unfamiliar ticket descriptions.


## Prediction API

### Overview

The project provides a Flask REST API that accepts car workshop support tickets and predicts their categories using the trained Logistic Regression model.

The API reuses the TF-IDF vectorizer and classifier saved in:

`models/ticket_classifier.joblib`

The model is loaded once when the API starts. Incoming ticket descriptions are transformed using the existing fitted vectorizer before classification.

### Preparing the Model

After cloning the repository and installing the dependencies, run the following commands from the project root:

```bash
python src/validate_dataset.py
python src/clean_tickets.py
python src/text_features.py
python src/train_model.py
```

These commands validate the original dataset, clean ticket descriptions, generate the training/testing feature files, and train and save the model.

The generated model is stored locally at:

`models/ticket_classifier.joblib`

The model file is ignored by Git and must be generated locally before starting the API.

### Starting the API

Run:

```bash
python src/api.py
```

The API starts locally at:

`http://127.0.0.1:5000`

### Health Check

Send a GET request to:

`http://127.0.0.1:5000/health`

Successful response (HTTP 200):

```json
{
  "status": "healthy",
  "message": "AutoFix prediction API is running."
}
```

### Making a Prediction

Send a POST request to:

`http://127.0.0.1:5000/predict`

Set the request Content-Type to:

`application/json`

Example request:

```json
{
  "ticket_text": "The brake pedal feels soft and the brake oil level keeps dropping."
}
```

Example response (HTTP 200):

```json
{
  "predicted_category": "brakes",
  "ticket_text": "The brake pedal feels soft and the brake oil level keeps dropping."
}
```

The predicted category is generated by the trained classifier.

### Input Validation and Error Handling

The API validates incoming requests before making predictions.

| Invalid Input | HTTP Status | Actual Error Message |
|---|---:|---|
| Missing `ticket_text` | 400 | `'ticket_text' is required and must be a string.` |
| Empty or whitespace-only text | 400 | `'ticket_text' cannot be empty.` |
| Non-string `ticket_text` | 400 | `'ticket_text' is required and must be a string.` |
| Non-JSON request | 400 | `Content-Type must be application/json.` |
| Invalid JSON body or non-object JSON | 400 | `Request body must be a valid JSON object.` |

Invalid requests receive a JSON error response instead of causing the API to crash.

### Running API Tests

Run the API-specific tests:

```bash
python -m pytest tests/test_api.py -v
```

Run the complete project test suite:

```bash
python -m pytest -v
```

The API tests cover successful predictions, the health endpoint, missing and empty ticket descriptions, non-string input, invalid content types, and malformed JSON requests.

### Design Decision and Trade-off

Flask was selected to implement the prediction API because it provides a lightweight way to expose the existing machine-learning model through HTTP endpoints.

Its simple routing and request-handling features are sufficient for this single-model classification service.

The trade-off is that Flask does not provide automatic API documentation or built-in request validation comparable to frameworks such as FastAPI. Input validation and error handling are therefore implemented explicitly in the API code.

## Project Demo

An end-to-end screen recording demonstrates the complete AutoFix Workshop support ticket classification workflow, including dataset validation, text cleaning, TF-IDF extraction, model training and evaluation, error analysis, automated tests, and Flask API predictions.

**Watch the project demonstration:** [AutoFix Workshop â€” Project Demo](https://github.com/Muhammad-Hayad/autofix-support-ticket-classifier/releases/tag/v1.0-demo)
