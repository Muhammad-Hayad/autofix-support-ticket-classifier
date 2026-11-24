# AutoFix Workshop — Support Ticket Classifier

## Project Overview

AutoFix Workshop needs a machine-learning system that can automatically classify customer support tickets into relevant categories.

This project aims to develop a reliable text-classification solution that helps workshop employees understand customer complaints, organize incoming requests, and direct tickets to the appropriate service area.

The system will use realistic automotive workshop support tickets and natural-language processing techniques to identify the main issue described by a customer.

## Project Objectives

- Create a realistic and consistently labelled support-ticket dataset.
- Clean and prepare customer ticket text for machine learning.
- Extract meaningful text features.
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

The project uses synthetic automotive workshop support tickets with Pakistani customer names and vehicle details.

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
│       └── tickets_cleaned.csv
│
├── src/
│   ├── validate_dataset.py
│   └── clean_tickets.py
│
├── tests/
│   └── test_clean_tickets.py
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

## Running Tests

Run the automated tests:

```bash
python -m pytest -v
```

The current tests cover:

- Lowercase conversion
- Whitespace normalization
- Empty input handling
- Whitespace-only input handling

## Technologies

### Currently Used

- Python 3.11
- CSV
- Regular Expressions
- Pytest

### Planned Technologies

- Pandas
- Scikit-learn
- Natural Language Processing
- Machine Learning
- Flask for prediction API development

## Design Decisions and Trade-offs

The initial system uses six broad categories instead of creating a separate category for every individual repair issue.

This keeps the classification system manageable and understandable for workshop employees while providing enough distinction between major automotive service areas.

The trade-off is that the `other` category may contain different types of general requests. It is intentionally restricted to non-technical enquiries so that unclear technical complaints are not incorrectly treated as general requests.

If future workshop data shows a sufficient number of booking-related tickets, a separate `booking` category may be considered.

The classification decision is based on the primary reason for the customer's contact rather than isolated keywords. This helps maintain consistent labels when a ticket mentions multiple issues.

## Project Status

The initial labelled dataset, dataset validation, text-cleaning process, and automated cleaning tests are implemented.

The project is being developed as a complete support-ticket classification system, with text feature extraction, model development, evaluation, and prediction API capabilities planned for subsequent development.