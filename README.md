# When Valid Records Interfere

Code and data for our AAAI-27 paper *When Valid Records Interfere: A Reader-Conditioned Audit of Confusion and Deletion Risk in Long-Term-Memory Benchmarks*.

The repository has the audit pipeline, the fixed cohorts we evaluate, and the per-case results behind the numbers in the paper.

## Layout

```
src/              stores, retrieval, judging, evaluation
experiments/      drivers for F1-F4
data_prep/        benchmark download, chunking, splits, retrieval and cohort freeze
data_frozen/      fixed cohorts and the constructed trap suite
results/          per-case results and reports (results/extensions: camera-ready additions)
configs/          model, retrieval and data manifests
prompts/          reader, judge and rewrite prompts
serving/          vLLM launch scripts for the open models
analysis/         statistics, multiplicity ledger, release checks
suite_gen/        generation and mining of the constructed traps
mechanism/        decision-token analyses
detectors/        gold-free feature baselines
human_validation/ agreement for the two non-author studies
```

## Setup

Python 3.11 or newer.

```bash
pip install -r requirements.txt
```

Hosted models (gemini-2.5-flash, gpt-4o-mini, gpt-5-nano) are called through an OpenAI-compatible endpoint:

```bash
export OPENAI_BASE_URL=...
export OPENAI_API_KEY=...
```

The open models run on local vLLM servers (one A100 80GB was enough for us):

```bash
bash serving/serve_local_models.sh                 # Qwen3-8B reader + Ministral-8B judge
READER_PORT=8003 bash serving/serve_llama_pair.sh  # Llama-3.1-8B reader
JUDGE_PORT=8001  bash serving/serve_qwen_judge.sh  # Qwen3-8B judge for the Ministral chain
```

Exact model ids and revisions are in `configs/model/`. The reader-judge chains are

| Reader | Judge |
|---|---|
| gemini-2.5-flash | gpt-5-nano |
| gpt-4o-mini | gpt-5-nano |
| Qwen/Qwen3-8B | mistralai/Ministral-8B-Instruct-2410 |
| NousResearch/Meta-Llama-3.1-8B-Instruct (rev. d10aef7) | mistralai/Ministral-8B-Instruct-2410 |
| mistralai/Ministral-8B-Instruct-2410 (rev. 2f494a1) | Qwen/Qwen3-8B, thinking off |

Hosted readers use temperature 0 where the API accepts it. Open readers use temperature 0.7, top-p 0.8, thinking off and a per-call CRC32 seed; judges decode greedily.

## Checking the released results

This needs no model calls and no benchmark download:

```bash
python analysis/verify_release.py
```

## Rerunning

LongMemEval (MIT) and LoCoMo (CC BY-NC 4.0) are public; `configs/data_manifest.yaml` pins their hashes.

```bash
bash data_prep/download_data.sh
bash data_prep/download_models.sh
python -m src.store.build_store longmemeval
python -m src.store.build_store longmemeval_m
python -m src.store.build_store locomo
python -m src.eval.make_splits
python data_prep/build_m_embeddings.py
python data_prep/eval_retrieval.py
python data_prep/build_suite.py
```

Retrieval is BM25 + BGE-M3 with reciprocal rank fusion (K=50, rrf_k=60, `configs/retrieval.yaml`). The retrieved contexts the natural-store drivers read are included under `results/longterm/_ctx_cache_v2/` (records from LongMemEval and LoCoMo, under their licenses). Before running the drivers, rebuild the fixed cohorts and the calibration sample:

```bash
python data_prep/freeze_evidence_chain.py              # fixed natural cohorts -> runs/clean_evidence_chain/
python data_prep/materialize_prospective_contexts.py   # top-50 contexts of the 876-query frame, hashed
python experiments/f2_incidence/run_prevalence_calibration.py --out results/experiments/prevalence_calibration_gemini25flash_v1 --freeze-only
```

The drivers check the context hashes against `data_frozen/` when they load. The drivers for each finding are in `experiments/f1_competition`, `f2_incidence`, `f3_removal` and `f4_interventions`, for example

```bash
python experiments/f1_competition/run_fixed_budget_hosted.py --reader-model gemini-2.5-flash --judge-model gpt-5-nano --workers 16
python experiments/f1_competition/run_fixed_budget_open.py --workers 24
python experiments/f2_incidence/run_reader_panel.py --workers 12
```

Reruns write to `runs/` or `results/` and do not touch the released files.

## Data

`data_frozen/` holds the inputs exactly as evaluated: the 876-query prospective frame, the 96 x 4 matched-budget blocks, the 300 mined traps with their store, the 9,331-candidate generation pool, and the enrichment map. Natural cohorts are stored as ids, hashes and arm schedules; the benchmark text itself comes from the original datasets.

`results/experiments/` has one folder per analysis with a `report.json` and the per-case, per-block or per-pass outcomes it is computed from. The two non-author studies are in `human_binary_packet_v1/` and `prospective_adjudication_packet_v1/`.

`results/extensions/` has the analyses added for the camera-ready version; see the README there.

## Citation

```bibtex
@inproceedings{li2027valid,
  title     = {When Valid Records Interfere: A Reader-Conditioned Audit of Confusion and Deletion Risk in Long-Term-Memory Benchmarks},
  author    = {Li, Xiangfang and Jin, Haotian and Dai, Feifei and Li, Hongcheng and Zhen, Zhao and Li, Yuzhe and Li, Bo},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```
