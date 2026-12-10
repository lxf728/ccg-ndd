# Results

- `experiments/`: one folder per analysis, each with a `report.json` and the per-case, per-block or per-pass outcomes behind it. `human_binary_packet_v1/` and `prospective_adjudication_packet_v1/` are the two non-author studies, with their codebooks and adjudicated labels.
- `extensions/`: analyses added for the camera-ready version.
- `paper_stats/`: denominator-sensitivity rates for the earlier discovery screen and the lexical exposure proxies.
- `generated/`: files rebuilt by the analysis scripts.

Server logs, API retries and model caches are not included. The fixed inputs are under `../data_frozen/`.
