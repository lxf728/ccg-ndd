# Camera-ready additions

Each folder has a summary `report.json` and the per-unit data behind it.

| Folder | Paper |
|---|---|
| `f1_all_eligible/` | F1 on all 639 eligible queries. `census_labels.csv` has the chain-judge and GPT-5.4 label for every pass, `units.jsonl` the answers where the two judges disagree (plus a calibration sample of agreements), and `verdicts.jsonl` the arm-blind third-model verdicts on them. `python analysis/extensions/f1_all_eligible.py` recomputes the 2.1- and 2.4-point gaps and their p-values. |
| `f1_clustered_96/` | F1, query-clustered sign-flip tests on the original 96 queries (`e0_f1_clustered.csv`) and the selection-threshold sensitivity of the removal screens (`e3c_thresholds.csv`). |
| `common_judge_table2/` | Table 2, GPT-5.4 column: the two-pass K=50 flow rerun with GPT-5.4 deciding every gate. |
| `gold_uniqueness/` | F2, three-model panel labels for whether the gold answer is unique, and the rates after removing non-unique cases. |
| `distraction_score/` | F3, 42 Qwen3-8B queries: deleting the certified record, the record ranked first by a distraction score, or a random record, with five fresh runs each. |
