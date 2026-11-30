# AutoFix Workshop — Support Ticket Classifier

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

The initial dataset contains 120 labelled tickets distributed equally across six categories.

## Project Structure

```text
autofix-support-ticket-classifier/
│
├── data/
│   ├── raw/
│   │   └── tickets.csv
│   └── processed/
│       ├── tickets_cleaned.csv
│       └── ticket_features.csv
│
├── src/
│   ├── validate_dataset.py
│   ├── clean_tickets.py
│   └── text_features.py
│
├── tests/
│   ├── test_clean_tickets.py
│   └── test_text_features.py
│
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup and Installation

Create and activate a Python virtual environment.

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the project dependencies:

```bash
python -m pip install -r requirements.txt
```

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

The project uses **TF-IDF (Term Frequency–Inverse Document Frequency)** to convert customer ticket descriptions into numerical features that machine-learning algorithms can process.

Run the feature extraction script:

```bash
python src/text_features.py
```

The script reads `data/processed/tickets_cleaned.csv` and generates:

`data/processed/ticket_features.csv`

The generated CSV contains ticket IDs, category labels, and numerical TF-IDF feature values.

### TF-IDF Configuration

The vectorizer uses the following settings:

- `ngram_range=(1, 2)`: Extracts individual words (unigrams) and two-word phrases (bigrams).
- `min_df=1`: Keeps terms that appear in at least one ticket.
- `stop_words=None`: Preserves words such as "not" that can change the meaning of a workshop complaint.
- `sublinear_tf=True`: Applies logarithmic term-frequency scaling to reduce the impact of repeated words.
- `lowercase=True`: Keeps text features consistent.

This configuration helps capture workshop-specific expressions such as "engine warning", "brake pedal", "not working", and "oil change".

### Feature Extraction Results

The initial feature extraction run processed 120 tickets and produced the following measurements:

| Measurement | Result |
|---|---:|
| Tickets processed | 120 |
| Unique TF-IDF features | 1,092 |
| Feature matrix dimensions | 120 × 1,092 |
| Non-zero values | 1,809 |
| Matrix sparsity | 98.62% |

High sparsity is expected because each ticket contains only a small portion of the complete vocabulary.

These measurements describe the initial synthetic dataset and may change when the dataset grows or the vectorizer configuration changes.

## Running Tests

Run the complete automated test suite:

```bash
python -m pytest -v
```

The tests cover:

- Lowercase conversion
- Whitespace normalization
- Empty input handling
- Whitespace-only input handling
- TF-IDF feature matrix generation
- Unigram and bigram extraction
- Negation preservation
- Empty ticket-list handling
- Empty ticket-text handling
- Punctuation-only input handling
- Malformed CSV row rejection

The current test suite contains ten tests.

## Technologies

### Currently Used

- Python 3.11
- CSV
- Regular Expressions
- Scikit-learn
- TF-IDF
- Pytest

### Planned

- Machine-learning classification models
- Model evaluation and error analysis
- Flask for prediction API development

## Design Decisions and Trade-offs

### Category Design

The initial system uses six broad categories instead of creating a separate category for every individual repair issue.

This keeps the classification system manageable and understandable for workshop employees. The trade-off is that the `other` category may contain different types of general requests. It is intentionally restricted to non-technical enquiries.

### TF-IDF Feature Extraction

TF-IDF was selected because it provides a straightforward and interpretable way to convert workshop ticket text into numerical features without requiring a large language model or extensive computing resources.

Both unigrams and bigrams are included so the system can recognize individual terms as well as meaningful phrases.

### Preserving Negation and Rare Terms

Stop-word removal is disabled to preserve words such as "not", which can reverse the meaning of a customer complaint.

The minimum document frequency is set to one so potentially important but uncommon workshop terms are not discarded from the small initial dataset.

The trade-off is a larger vocabulary containing some less useful terms.

### Feature Storage

The initial feature matrix is exported as a CSV file for easy inspection and compatibility with common data tools.

This uses dense storage, which is manageable for the current 120-ticket dataset but can become inefficient as the vocabulary and dataset grow. Sparse storage may be more suitable for a larger production dataset.

### Training and Evaluation Consideration

The current feature extraction script fits the vectorizer on the complete dataset for initial feature inspection.

For future model training and evaluation, the vectorizer must be fitted only on training data using a Scikit-learn Pipeline. This prevents information from the test data leaking into training.

## Project Status

The initial labelled dataset, dataset validation, text cleaning, TF-IDF feature extraction, and automated tests are implemented.

The project is being developed as a complete support-ticket classification system, with model training, evaluation, error analysis, and prediction API capabilities planned for subsequent development.