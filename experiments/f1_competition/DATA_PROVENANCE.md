# Real-data transfer probe: data provenance

Corpus: HotpotQA distractor dev (Yang et al., EMNLP 2018), obtained as the
Hugging Face parquet export and converted back to the official dict schema by
`run_realdata_transfer_probe.py --phase prepare`:

    source  https://huggingface.co/datasets/hotpotqa/hotpot_qa
            distractor/validation-00000-of-00001.parquet
    sha256  c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6
    rows    7,405 questions; 66,581 unique context paragraphs after
            title-level dedup; 936 gold titles serve >=2 questions

The converted JSON (`data/hotpotqa/hotpot_dev_distractor_v1.json`, sha256
d3ad9b87a18ba9a3ce5054f8633310e441ae9e13ada08d66e47acf8d0ae0f7f2), the store,
the reuse map, and the BGE-M3 store embeddings are all deterministic
functions of that parquet and are therefore NOT shipped in the artifact --
`--phase prepare` and `--phase embed` regenerate them (embeddings on any
CUDA device; the retrieval layer is exact given the store and embeddings).
Every reader/judge call in `state/cases` is per-call CRC32-seeded
(Qwen3-8B reader T=0.7/top-p 0.8 thinking-off, Ministral-8B greedy judge),
so the run re-executes end to end from public data plus open weights.
