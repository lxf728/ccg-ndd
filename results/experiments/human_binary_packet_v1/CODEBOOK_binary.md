# Binary-premise codebook (non-author human annotation)

You will see pairs of memory records (memory_A, memory_B) from public
benchmark conversations, plus the question that was asked about them and its
gold answer.  For each pair answer ONE question:

    both_can_be_true: Can both memories be true at the same time?

- `yes`     -- a single consistent world can make both records true (they may
               describe different events, different times, different people,
               or compatible aspects of the same thing; awkward or unlikely
               is still `yes` as long as no direct logical contradiction is
               required).
- `no`      -- the two records cannot both be true: asserting one requires
               the other to be false (a direct factual contradiction about
               the same entity, slot, and time).
- `unclear` -- the supplied text is insufficient to decide.

Also record `confidence` (integer 1-5) and free-text `notes` (optional).

Rules:
1. Work independently.  Do not discuss items with the other annotator until
   both sheets are complete and returned.
2. Judge only from the supplied text.  Do not search the web and do not use
   any AI assistant.
3. The question and gold answer are provided for context only; the label is
   about the two memories, not about which one answers the question.
4. Label every row.  There are no trick items and no gold labels are shown.
