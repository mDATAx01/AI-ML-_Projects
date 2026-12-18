# IDFM Delay Risk Predictor

**Status: work in progress.** This folder is currently a README-only project placeholder.

The planned application estimates the probability of arriving late for a selected public-transport itinerary in Ile-de-France, departing within the next three hours.

The delay threshold depends on the original scheduled journey duration:

| Scheduled journey duration | Delay threshold |
|---|---:|
| Under 60 min | 10 min |
| 60 min to under 90 min | 15 min |
| 90 min or longer | 20 min |

The event is arrival delay strictly greater than the applicable threshold. The initial pilot focuses on direct RER B journeys from Gare du Nord to Chatelet - Les Halles.

Planned approach: an LR baseline, a CatBoost classifier, Bayesian HLR and, later, MCS for journeys with transfers. Evaluation will assess probability calibration and chronological out-of-sample performance.

Implementation, datasets, API credentials and local working documents are not published in this folder yet.
