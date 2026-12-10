# Pre-registration: human adjudication of prospective target verdicts

Frozen before any human label exists.  Analysis script:
`human_validation/compute_prospective_adjudication.py` (no discretion).

## Design
- Population: every pass-level (reader answer, judge verdict) pair of the
  primary-chain prospective evaluation (876 queries x 4 arms x 2 passes).
- Sample: 20 items per (arm x stored-verdict) stratum, 160 total, seed
  20260716.  Stratum population sizes are recorded in manifest.json and are
  the weights for pooled estimates.
- Annotators: two independent NON-AUTHOR annotators label each item's
  `human_correct` in {correct, incorrect, unclear} from question, gold, and
  answer alone (codebook below); a third adjudicates disagreements.

## Pre-registered analysis
1. Inter-annotator raw agreement + Cohen's kappa.
2. Human-vs-judge agreement: raw + kappa, per stratum and pooled with
   stratum-population weights.
3. Per-arm judge error rates: P(judge correct | human incorrect) and
   P(judge incorrect | human correct).
4. Differential-error test between enrich and no_edit (Fisher exact on the
   two arms' error counts, both error directions).

## Interpretation rule (fixed now)
- If pooled human-vs-judge kappa >= 0.8 and the differential-error test is
  non-significant (p >= .05), the prospective null is reported as
  human-corroborated at the verdict level.
- If errors are symmetric across arms but kappa < 0.8, the null stands but
  the MDE discussion must state verdict noise inflates it.
- If the differential test is significant, the null is flagged as judge-
  sensitive at the verdict level and the corrected contrast (reweighting
  verdicts by stratum error rates) replaces the headline sentence.

## Status
This protocol and packet were frozen before labeling. Completed non-author
labels, adjudication sheets, and the analysis report accompany this file.
