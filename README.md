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

- **Engine:** Engine faults, warning lights, or suspected engine problems requiring diagnosis belong to `engine`, even if the customer says the vehicle drives normally. For example, "engine light on, car drives fine" is an engine diagnostic request.
- **Brakes:** Problems involving braking performance, brake components, or brake-system warnings belong to `brakes`.
- **Electrical:** Battery, alternator, starter motor, wiring, and lighting problems belong to `electrical`.
- **Maintenance:** Routine or preventive servicing belongs to `maintenance` when no active fault or warning is the main reason for the visit.
- **Transmission:** Gearbox, clutch, and gear-shifting problems belong to `transmission`.
- **Other:** This category is limited to general enquiries and non-technical requests. It must not be used as a default label for unclear technical complaints.

### Engine vs. Maintenance Boundary

Tickets reporting an engine warning light or suspected engine fault are labelled `engine`, even when the customer says the car drives normally.

Tickets requesting routine servicing without an active fault or warning as the main concern are labelled `maintenance`.

When both routine servicing and an engine warning are mentioned, the primary reason for contacting the workshop determines the category. If the engine warning is the main concern, the ticket belongs to `engine`.

### Unclear or Incomplete Tickets

A technical complaint that does not provide enough information should not automatically receive the `other` label. The system should request additional details from the customer rather than making an unsupported classification.

### Multiple Issues

When a ticket mentions more than one problem, assign the category corresponding to the customer's primary concern.

## Dataset

The project will use realistic automotive workshop support tickets with Pakistani customer names and vehicle details.

The dataset will include:

- Ticket ID
- Customer name
- Vehicle information
- Customer's ticket description
- Assigned category

Sample records will be synthetic and created for development and testing.

The original dataset and prepared dataset will be kept separately to preserve the original ticket information.

## Project Structure

```text
autofix-support-ticket-classifier/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│
├── tests/
│
├── .gitignore
└── README.md
```

## Design Decisions and Trade-offs

The initial system uses six broad categories instead of creating a separate category for every individual repair issue.

This keeps the classification system manageable and understandable for workshop employees while providing enough distinction between major automotive service areas.

The trade-off is that the `other` category may contain different types of general requests. It is intentionally restricted to non-technical enquiries so that unclear technical complaints are not incorrectly treated as general requests.

If future workshop data shows a sufficient number of booking-related tickets, a separate `booking` category may be considered.

The classification decision is based on the primary reason for the customer's contact rather than isolated keywords. This helps maintain consistent labels when a ticket mentions multiple issues.

## Technologies

- Python
- Pandas
- Scikit-learn
- Natural Language Processing
- Machine Learning
- Flask (for prediction API development)

## Project Status

The project is under development. The initial category definitions and labelling rules have been established. Dataset preparation, text processing, model development, evaluation, and API implementation will be incorporated into this repository as the system develops.