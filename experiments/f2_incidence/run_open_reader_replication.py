#!/usr/bin/env python3
"""Replicate natural confusion with the open-weight Qwen3-8B reader.

The script first freezes 90 failure-unselected, evidence-retrieved K=50 cases.
`--generate-only` runs one deterministic greedy reader pass for the full and
evidence-only contexts on a local GPU. `--judge-only` later applies the same
two-judge-pass stability rule used by the hosted-reader experiments.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import hosted_core as core


SOURCE = ROOT / "results/experiments/prevalence_calibration/frozen_sample.jsonl"
DEFAULT_OUT = ROOT / "results/experiments/open_reader_replication"
MODEL_PATH = os.environ.get("CCG_READER_MODEL_PATH", "Qwen/Qwen3-8B")
LOCAL_JUDGE_PATH = os.environ.get("CCG_JUDGE_MODEL_PATH", "mistralai/Ministral-8B-Instruct-2410")
VERSION = "open-reader-replication-qwen3-8b-v1"
PER_DATASET = 30


def select_sample() -> list[dict[str, Any]]:
    rows = core.read_jsonl(SOURCE)
    output = []
    for dataset in sorted({row["dataset"] for row in rows}):
        candidates = [row for row in rows if row["dataset"] == dataset]
        by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in candidates:
            by_category[str(row["category"])].append(row)
        for category in by_category:
            by_category[category].sort(key=lambda row: core.sha256_text(f"qwen-open|{row['case_id']}"))
        indices = Counter()
        chosen = []
        while len(chosen) < PER_DATASET:
            progressed = False
            for category in sorted(by_category):
                index = indices[category]
                if index < len(by_category[category]):
                    chosen.append(by_category[category][index])
                    indices[category] += 1
                    progressed = True
                    if len(chosen) == PER_DATASET:
                        break
            if not progressed:
                raise RuntimeError(f"cannot sample {PER_DATASET} {dataset} cases")
        output.extend(chosen)
    output.sort(key=lambda row: (row["dataset"], row["case_id"]))
    return output


def freeze(out: Path) -> tuple[list[dict[str, Any]], str]:
    rows = select_sample()
    path = out / "frozen_sample.jsonl"
    text = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise RuntimeError("open-reader frozen sample changed")
    if not path.exists():
        core.atomic_write_text(path, text)
    return rows, core.sha256_text(path.read_text(encoding="utf-8"))


def prompt(question: str, entries: list[dict[str, Any]], tokenizer: Any) -> str:
    user = core.READER_USR.replace("{context}", core.format_context(entries)).replace("{question}", question)
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": core.READER_SYS}, {"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def generate(rows: list[dict[str, Any]], out: Path, model_path: str, max_new_tokens: int) -> None:
    import transformers.utils as transformers_utils
    import transformers.utils.import_utils as import_utils

    import_utils.is_torchvision_available.cache_clear()
    import_utils.is_torchvision_available = lambda: False
    transformers_utils.is_torchvision_available = lambda: False
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    )
    model.eval()
    state_dir = out / "state/reader"
    state_dir.mkdir(parents=True, exist_ok=True)
    total = len(rows) * 2
    done = 0
    with torch.inference_mode():
        for row in rows:
            case_path = state_dir / f"{core.sha256_text(row['case_id'])}.json"
            state = core.load_case_state(case_path) or {"case_id": row["case_id"], "arms": {}}
            for arm, entries in (("full", row["full_context"]), ("evidence", row["evidence_context"])):
                if state["arms"].get(arm, {}).get("status") == "ok":
                    done += 1
                    continue
                rendered = prompt(row["question"], entries, tokenizer)
                tokens = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(model.device)
                generated = model.generate(
                    **tokens,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
                answer = tokenizer.decode(generated[0, tokens.input_ids.shape[1] :], skip_special_tokens=True).strip()
                state["arms"][arm] = {
                    "status": "ok",
                    "answer": answer,
                    "input_tokens": int(tokens.input_ids.shape[1]),
                    "output_tokens": int(generated.shape[1] - tokens.input_ids.shape[1]),
                    "context_hash": core.context_hash(entries),
                }
                core.atomic_write_json(case_path, state)
                done += 1
                if done % 10 == 0 or done == total:
                    core.log(f"open reader generation progress {done}/{total}")


def judge_answer(
    question: str, gold: str, answer: str, client: core.ChatClient, args: argparse.Namespace,
) -> dict[str, Any]:
    prompt_text = (
        core.JUDGE_PROMPT.replace("{question}", question)
        .replace("{gold}", gold)
        .replace("{answer}", answer)
    )
    passes = []
    for index in (1, 2):
        response = client.chat([{"role": "user", "content": prompt_text}], args.judge_model)
        try:
            correct = core.parse_judge(response["content"])
            passes.append({**response, "pass": index, "status": "ok", "correct": correct})
        except Exception as exc:
            passes.append({**response, "pass": index, "status": "error", "error": str(exc)})
    ok = all(value["status"] == "ok" for value in passes)
    return {
        "status": "ok" if ok else "error",
        "stable_correct": all(bool(value["correct"]) for value in passes) if ok else None,
        "passes": passes,
    }


def judge(rows: list[dict[str, Any]], out: Path, args: argparse.Namespace) -> None:
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is required for --judge-only")
    client = core.ChatClient(args)
    reader_dir = out / "state/reader"
    judge_dir = out / "state/judge"
    judge_dir.mkdir(parents=True, exist_ok=True)
    for index, row in enumerate(rows, 1):
        reader = core.load_case_state(reader_dir / f"{core.sha256_text(row['case_id'])}.json")
        if not reader or any(reader.get("arms", {}).get(arm, {}).get("status") != "ok" for arm in ("full", "evidence")):
            raise RuntimeError(f"missing reader output for {row['case_id']}")
        path = judge_dir / f"{core.sha256_text(row['case_id'])}.json"
        state = core.load_case_state(path) or {"case_id": row["case_id"], "arms": {}}
        for arm in ("full", "evidence"):
            if state["arms"].get(arm, {}).get("status") == "ok":
                continue
            state["arms"][arm] = judge_answer(
                row["question"], row["gold"], reader["arms"][arm]["answer"], client, args
            )
            core.atomic_write_json(path, state)
        if index % 10 == 0 or index == len(rows):
            core.log(f"open reader judging progress {index}/{len(rows)}")


def local_judge(rows: list[dict[str, Any]], out: Path, args: argparse.Namespace) -> None:
    """Judge persisted Qwen answers with an independent open-weight model."""
    import transformers.utils as transformers_utils
    import transformers.utils.import_utils as import_utils

    import_utils.is_torchvision_available.cache_clear()
    import_utils.is_torchvision_available = lambda: False
    transformers_utils.is_torchvision_available = lambda: False
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        args.local_judge_model_path, fix_mistral_regex=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.local_judge_model_path, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    )
    model.eval()
    reader_dir = out / "state/reader"
    judge_dir = out / "state/judge"
    judge_dir.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for index, row in enumerate(rows, 1):
            reader = core.load_case_state(reader_dir / f"{core.sha256_text(row['case_id'])}.json")
            if not reader or any(reader.get("arms", {}).get(arm, {}).get("status") != "ok" for arm in ("full", "evidence")):
                raise RuntimeError(f"missing reader output for {row['case_id']}")
            path = judge_dir / f"{core.sha256_text(row['case_id'])}.json"
            state = core.load_case_state(path) or {"case_id": row["case_id"], "arms": {}}
            for arm in ("full", "evidence"):
                if state["arms"].get(arm, {}).get("status") == "ok":
                    continue
                prompt_text = (
                    core.JUDGE_PROMPT.replace("{question}", row["question"])
                    .replace("{gold}", row["gold"])
                    .replace("{answer}", reader["arms"][arm]["answer"])
                )
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": prompt_text}], tokenize=False, add_generation_prompt=True
                )
                tokens = tokenizer(rendered, return_tensors="pt", add_special_tokens=False).to(model.device)
                generated = model.generate(
                    **tokens, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.eos_token_id
                )
                raw = tokenizer.decode(
                    generated[0, tokens.input_ids.shape[1] :], skip_special_tokens=True
                ).strip()
                try:
                    correct = core.parse_judge(raw)
                    value = {"status": "ok", "stable_correct": correct, "passes": [{
                        "pass": 1, "status": "ok", "correct": correct, "content": raw,
                        "model": "Ministral-8B-Instruct-2410", "served_locally": True,
                    }]}
                except Exception as exc:
                    value = {"status": "error", "stable_correct": None, "passes": [{
                        "pass": 1, "status": "error", "content": raw, "error": str(exc),
                        "model": "Ministral-8B-Instruct-2410", "served_locally": True,
                    }]}
                state["arms"][arm] = value
                core.atomic_write_json(path, state)
            if index % 10 == 0 or index == len(rows):
                core.log(f"open local judge progress {index}/{len(rows)}")


def report(rows: list[dict[str, Any]], out: Path, sample_hash: str, args: argparse.Namespace) -> dict[str, Any]:
    reader_dir = out / "state/reader"
    judge_dir = out / "state/judge"
    materialized = []
    for row in rows:
        reader = core.load_case_state(reader_dir / f"{core.sha256_text(row['case_id'])}.json")
        judged = core.load_case_state(judge_dir / f"{core.sha256_text(row['case_id'])}.json")
        if not reader or not judged:
            continue
        full = judged["arms"]["full"].get("stable_correct")
        evidence = judged["arms"]["evidence"].get("stable_correct")
        materialized.append(
            {
                "case_id": row["case_id"], "dataset": row["dataset"], "category": row["category"],
                "reader": reader, "judge": judged, "full_correct": full, "evidence_correct": evidence,
                "confused": bool(evidence) and not bool(full),
            }
        )
    per_dataset = {}
    for dataset in sorted({row["dataset"] for row in materialized}):
        values = [row for row in materialized if row["dataset"] == dataset]
        capable = [row for row in values if row["evidence_correct"]]
        per_dataset[dataset] = {
            "n": len(values), "capability_ok": len(capable),
            "full_accuracy": sum(bool(row["full_correct"]) for row in values) / len(values),
            "stable_confusion_count": sum(bool(row["confused"]) for row in capable),
            "stable_confusion_rate_capability_ok": sum(bool(row["confused"]) for row in capable) / len(capable) if capable else None,
        }
    core.atomic_write_text(out / "per_case.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in materialized))
    value = {
        "protocol_version": VERSION,
        "sample_sha256": sample_hash,
        "reader": "Qwen3-8B local open weights, greedy decoding, thinking disabled",
        "reader_model_path": args.model_path,
        "judge": (
            "Ministral-8B-Instruct-2410 local open weights"
            if args.local_judge_only else args.judge_model
        ),
        "reader_passes": 1,
        "judge_passes": 1 if args.local_judge_only else 2,
        "n": len(rows),
        "n_complete": len(materialized),
        "failure_selected": False,
        "per_dataset": per_dataset,
        "api_key_persisted": False,
    }
    core.atomic_write_json(out / "report.json", value)
    return value


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--freeze-only", action="store_true")
    value.add_argument("--generate-only", action="store_true")
    value.add_argument("--judge-only", action="store_true")
    value.add_argument("--local-judge-only", action="store_true")
    value.add_argument("--out", type=Path, default=DEFAULT_OUT)
    value.add_argument("--model-path", default=MODEL_PATH)
    value.add_argument("--max-new-tokens", type=int, default=64)
    value.add_argument("--judge-model", default=core.DEFAULT_JUDGE)
    value.add_argument("--local-judge-model-path", default=LOCAL_JUDGE_PATH)
    value.add_argument("--network-retries", type=int, default=4)
    value.add_argument("--timeout", type=int, default=120)
    value.add_argument("--base-url", default=os.environ.get("OPENAI_BASE_URL", ""))
    value.add_argument("--proxy", default=os.environ.get("https_proxy") or "")
    return value


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    rows, sample_hash = freeze(args.out)
    audit = {
        "protocol_version": VERSION,
        "sample_sha256": sample_hash,
        "n": len(rows),
        "per_dataset": dict(Counter(row["dataset"] for row in rows)),
        "mode": (
            "freeze-only" if args.freeze_only else "generate-only" if args.generate_only
            else "judge-only" if args.judge_only else "local-judge-only" if args.local_judge_only
            else "report"
        ),
    }
    core.atomic_write_json(args.out / "input_audit.json", audit)
    if args.freeze_only:
        print(json.dumps(audit, indent=2))
        return 0
    if args.generate_only:
        generate(rows, args.out, args.model_path, args.max_new_tokens)
        return 0
    if args.judge_only:
        judge(rows, args.out, args)
    if args.local_judge_only:
        local_judge(rows, args.out, args)
    value = report(rows, args.out, sample_hash, args)
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0 if value["n_complete"] == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
