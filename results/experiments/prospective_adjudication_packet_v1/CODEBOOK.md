# Prospective adjudication codebook

Each row: a question about conversation memories, the benchmark gold answer,
and a model's answer.  Label `human_correct`:

- `correct`   -- the answer conveys the same factual content as the gold
                 (different wording, fuller sentence, or minor extra context
                 are fine).
- `incorrect` -- the answer states wrong facts, contradicts the gold, or is
                 clearly off-topic / non-responsive.
- `unclear`   -- truncation makes the decision impossible.

Rules: work independently; no web search; no AI assistance; label every row.
The stored automatic verdict is never shown and must not be guessed at.
