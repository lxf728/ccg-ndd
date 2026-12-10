# Real-data transfer probe: extension pre-registration

Declared 2026-07-17, BEFORE any extension model call. The original
420-question run (report preserved verbatim) found a directional-only
neighbor cost (+1.4 pts, 8:2, exact p=.109). This extension (a) states that
non-significance plainly and (b) tests the positive competition effect on a
human-written store containing near-twin records, with two pre-declared
components, both on the unchanged seeded open chain (Qwen3-8B reader
T=0.7/top-p 0.8 CRC32-seeded two-pass, thinking off; Ministral-8B greedy
judge; prompts byte-identical to the shipped run).

## Component 1 — power extension of the shipped design

- `N_QUESTIONS` 420 -> 1680 under the byte-identical protocol and sampler
  (the deterministic permutation keeps the original 420 as an exact prefix;
  their frozen verdicts are reused, never recomputed).
- Primary contrast (unchanged): acc(unrelated) - acc(neighbors) on
  capability-ok questions, exact McNemar. Reported combined AND split by
  cohort (original / extension_only) so the shipped result stays auditable.

## Component 2 — near-twin arms (the positive-effect test)

Two new arms on EVERY sampled question (including the original 420), same
10-slot layout, golds frozen at slots 3 and 7:

- `twins`: the eight non-evidence slots hold the top-8 store paragraphs by
  max BGE-M3 cosine to either gold paragraph (golds excluded; overlap with
  the retrieved-neighbor arm and with the fused top-50 recorded). This is
  the store-side analogue of the constructed suite's near-twin confusers:
  human-written Wikipedia paragraphs most similar to the evidence itself.
- `unrelated_twin`: eight budget-matched unrelated paragraphs chosen by the
  shipped `pick_unrelated` rule (never in this query's fused top-50; no
  content-word overlap with question or gold; per-slot length-matched to the
  twins), rng stream keyed `case_id|twin`.

Primary contrast: acc(unrelated_twin) - acc(twins) on capability-ok
questions with both arms complete, exact McNemar, combined and by cohort.

## Analysis and status declarations

1. Both contrasts remain EXPLORATORY and OUTSIDE the paper's confirmatory
   multiplicity ledger, exactly like the original probe. No confirmatory
   claim will be promoted from this file's results.
2. No exclusion rules beyond the shipped ones (capability gate; arm status
   ok). Twin-control matching failures are recorded per case and reported.
3. Known bias direction, declared up front: twins may legitimately contain
   or entail the gold answer (they are near the evidence by construction);
   the per-case `twin_contains_gold_answer` count is recorded, and this
   biases the twin contrast TOWARD zero (an answer-bearing twin can help).
4. The deletion phase is NOT extended (it is already decisive at 11:0,
   p=9.8e-4, with an exactly null random control).
5. Wall-clock/resource cap: if the run cannot complete, the report is still
   generated over completed cases with counts disclosed; no per-case
   selection based on outcomes is permitted.
