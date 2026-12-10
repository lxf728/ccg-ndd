# Pre-registration: human validation of the binary non-contradiction premise

Frozen BEFORE any human label exists.  Inputs, sample, and analysis are fixed
by this document and `manifest.json`; the analysis script is
`human_validation/compute_binary_premise_agreement.py`.

## Design
- Population: the 225 natural removal-target pairs of the released relation
  packet (all diagnosed singleton-removal records with their evidence record).
- Sample: 120 pairs, simple random sample, seed 20260716 (manifest lists ids).
- Annotators: two independent annotators who are NOT authors of the paper,
  each labeling all 120 items under `CODEBOOK_binary.md`, blind to the model
  panel's labels and to each other.  A third non-author annotator adjudicates
  items where the two disagree (majority-of-three becomes the human label);
  `unclear` is retained as its own class and never silently mapped.

## Pre-registered analysis (computed by the released script, no discretion)
1. Inter-annotator raw agreement and Cohen's kappa on {yes, no, unclear}
   and on the binarized {yes vs not-yes} split.
2. Adjudicated human label per item (majority of three where needed).
3. Human-vs-panel concordance: raw agreement and kappa between adjudicated
   human labels and the model-panel majority on the same items.
4. Human yes-share with Wilson 95% CI on the 120-item sample.
5. Misclassification-corrected population share: Rogan-Gladen correction of
   the panel's 225-item majority-yes rate using the panel's sensitivity and
   specificity measured against the adjudicated human labels.

## Reconciliation rule (fixed now)
- If the human yes-share Wilson 95% CI on the sample CONTAINS the panel's
  point estimate (94.7%), the paper reports the human figure alongside the
  panel figure and the premise is considered human-corroborated.
- If the CI EXCLUDES 94.7%, the paper's headline non-contradiction figure is
  REPLACED by the Rogan-Gladen corrected estimate (with the human-vs-panel
  agreement stated), and every dependent sentence is re-scoped.
- Either way the fine-grained relation typing remains unused by any claim.

## Status
This protocol and packet were frozen before labeling. Completed non-author
labels, adjudication sheets, and the analysis report accompany this file.
