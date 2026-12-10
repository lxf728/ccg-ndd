"""Mechanism probes on the broadened trap families (Qwen3-8B, greedy, no thinking).

Replicates the paper's decision-token analyses (A1 concentration, A2 value
substitution, forced-decision-token recovery) on five new answer-type families
plus a year-trap baseline drawn from the original selector-hard suite, all under
ONE harness so the numbers are directly comparable.

Run:  CUDA_VISIBLE_DEVICES=0 python mechanism/breadth/broad_mechanism.py [--families name,location,...]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import zlib

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = os.getenv("BM_MODEL_DIR", str(ROOT / "models/hub/Qwen--Qwen3-8B"))
OUT_DIR = os.getenv("BM_OUT_DIR", str(ROOT / "runs/broad_mechanism"))
TEMPLATE = "Answer the question using only the memory records below. Answer with a short phrase.\n\nMemory records:\n\n{records}\n\nQuestion: {q}\nAnswer:"
MAX_NEW = 48
YEAR_BASELINE_N = 60


def norm(s: str) -> str:
    s = s.casefold()
    s = re.sub(r"[\s　]+", " ", s)
    s = re.sub(r"[^\w一-鿿 ]+", "", s)
    return s.strip()


def contains(hay: str, needle: str) -> bool:
    """Substring containment after normalization; tolerates leading articles and
    word reordering (all content tokens present) for multi-word values."""
    h, n = norm(hay), norm(needle)
    if not n:
        return False
    n2 = re.sub(r"^(the|a|an) ", "", n)
    if n in h or (n2 and n2 in h):
        return True
    toks = [t for t in n2.split(" ") if len(t) > 1]
    if len(toks) >= 2 and all(t in h for t in toks):
        return True
    return False


def crc_order(items: list, key: str) -> list:
    return sorted(items, key=lambda kv: zlib.crc32(f"{key}|{kv[0]}".encode()))


class Reader:
    def __init__(self) -> None:
        self.tok = AutoTokenizer.from_pretrained(MODEL_DIR)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.bfloat16, device_map="cuda")
        self.model.eval()

    def chat_ids(self, prompt: str) -> torch.Tensor:
        try:
            text = self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            text = self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
        return self.tok(text, return_tensors="pt").input_ids.to("cuda")

    @torch.no_grad()
    def generate(self, prompt: str, prefill: str = "") -> str:
        ids = self.chat_ids(prompt)
        if prefill:
            pf = self.tok(prefill, add_special_tokens=False, return_tensors="pt").input_ids.to("cuda")
            ids = torch.cat([ids, pf], dim=1)
        out = self.model.generate(
            ids, max_new_tokens=MAX_NEW, do_sample=False, temperature=None, top_p=None, top_k=None,
            pad_token_id=self.tok.eos_token_id,
        )
        return prefill + self.tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True)

    @torch.no_grad()
    def token_logprobs(self, prompt: str, answer_ids: list[int]) -> list[float]:
        """logP of each answer token, teacher-forced after the chat prompt."""
        ids = self.chat_ids(prompt)
        ans = torch.tensor([answer_ids], device="cuda")
        full = torch.cat([ids, ans], dim=1)
        logits = self.model(full).logits[0]
        lps = torch.log_softmax(logits.float(), dim=-1)
        start = ids.shape[1]
        return [lps[start + i - 1, tid].item() for i, tid in enumerate(answer_ids)]

    @torch.no_grad()
    def next_token_probs(self, prompt: str, prefix_ids: list[int]) -> torch.Tensor:
        ids = self.chat_ids(prompt)
        if prefix_ids:
            ids = torch.cat([ids, torch.tensor([prefix_ids], device="cuda")], dim=1)
        logits = self.model(ids).logits[0, -1]
        return torch.softmax(logits.float(), dim=-1)


def render(records: list[tuple[str, str]], cluster_id: str) -> str:
    ordered = crc_order(records, cluster_id)
    return "\n\n".join(t for _, t in ordered)


def load_broad() -> list[dict]:
    traps = []
    for line in open(ROOT / "data/suite_broad/traps_raw.jsonl"):
        d = json.loads(line)
        ev = [(f"ev{i}", e["text"]) for i, e in enumerate(d["evidence"])]
        cf = [(f"cf{i}", c["text"]) for i, c in enumerate(d["confusers"])]
        fil = [("fil0", d["filler"]["text"])]
        traps.append(
            {
                "cluster_id": d["cluster_id"],
                "family": d["family"],
                "question": d["question"],
                "gold": d["gold"],
                "evidence": ev,
                "confusers": cf,
                "conf_values": [c["value"] for c in d["confusers"]],
                "filler": fil,
            }
        )
    return traps


def load_year_baseline() -> list[dict]:
    store = {}
    for line in open(ROOT / "data_frozen/constructed_suite/store.jsonl"):
        d = json.loads(line)
        store[d["entry_id"]] = d["text"]
    traps = []
    for line in open(ROOT / "data_frozen/constructed_suite/selected_traps.jsonl"):
        d = json.loads(line)
        cid = d["cluster_id"]
        ev = [("ev0", store[d["target_id"]])]
        cf = [(f"cf{i}", store[c]) for i, c in enumerate(d["confuser_ids"])]
        fil = [(f"fil{i}", store[f]) for i, f in enumerate(d["filler_ids"])]
        vals = []
        for c in d["confuser_ids"]:
            content = re.sub(r"^[^:]*\(on \d{4}-\d{2}-\d{2}\):\s*", "", store[c])
            m = re.search(r"\b((?:19|20)\d{2})\b", content)
            vals.append(m.group(1) if m else "")
        traps.append(
            {
                "cluster_id": cid,
                "family": "year_baseline",
                "question": d["q_T"]["question"],
                "gold": d["q_T"]["gold"],
                "evidence": ev,
                "confusers": cf,
                "conf_values": vals,
                "filler": fil,
            }
        )
        if len(traps) >= YEAR_BASELINE_N:
            break
    return traps


def classify(answer: str, gold: str, conf_values: list[str]) -> tuple[bool, int | None]:
    ok = contains(answer, gold)
    sub = None
    if not ok:
        for k, v in enumerate(conf_values):
            if v and contains(answer, v):
                sub = k
                break
    return ok, sub


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", default="")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    traps = load_broad() + load_year_baseline()
    if args.families:
        fams = set(args.families.split(","))
        traps = [t for t in traps if t["family"] in fams]
    reader = Reader()
    out_path = f"{OUT_DIR}/per_trap.jsonl"
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["cluster_id"] for l in open(out_path)}
    fh = open(out_path, "a")
    for n, t in enumerate(traps):
        if t["cluster_id"] in done:
            continue
        iso_prompt = TEMPLATE.format(records=render(t["evidence"], t["cluster_id"]), q=t["question"])
        full_prompt = TEMPLATE.format(
            records=render(t["evidence"] + t["confusers"] + t["filler"], t["cluster_id"]), q=t["question"]
        )
        iso_ans = reader.generate(iso_prompt)
        iso_ok, _ = classify(iso_ans, t["gold"], t["conf_values"])
        rec = {
            "cluster_id": t["cluster_id"],
            "family": t["family"],
            "gold": t["gold"],
            "iso_answer": iso_ans,
            "iso_correct": iso_ok,
        }
        if iso_ok:
            full_ans = reader.generate(full_prompt)
            full_ok, sub = classify(full_ans, t["gold"], t["conf_values"])
            rec.update({"full_answer": full_ans, "full_correct": full_ok, "substituted_confuser": sub})
            if not full_ok:
                # mechanism probes on the confused trap
                gold_ids = reader.tok(iso_ans, add_special_tokens=False).input_ids
                wrong_ids = reader.tok(full_ans, add_special_tokens=False).input_ids
                cp = 0
                while cp < min(len(gold_ids), len(wrong_ids)) and gold_ids[cp] == wrong_ids[cp]:
                    cp += 1
                if cp < len(gold_ids):
                    lp_full = reader.token_logprobs(full_prompt, gold_ids)
                    lp_iso = reader.token_logprobs(iso_prompt, gold_ids)
                    gaps = [abs(a - b) for a, b in zip(lp_full, lp_iso)]
                    total = sum(gaps) or 1e-9
                    rec["decision_pos"] = cp
                    rec["gold_len_tokens"] = len(gold_ids)
                    rec["decision_share"] = gaps[cp] / total
                    rec["decision_is_argmax"] = int(max(range(len(gaps)), key=lambda i: gaps[i]) == cp)
                    rec["decision_gap_nats"] = lp_full[cp] - lp_iso[cp]
                    rec["mean_gap_elsewhere"] = (
                        (sum(lp_full) - lp_full[cp]) - (sum(lp_iso) - lp_iso[cp])
                    ) / max(1, len(gaps) - 1)
                    # two-horse mass at the decision step
                    probs = reader.next_token_probs(full_prompt, gold_ids[:cp])
                    p_gold = probs[gold_ids[cp]].item()
                    p_wrong = probs[wrong_ids[cp]].item() if cp < len(wrong_ids) else 0.0
                    rec["p_gold_tok"] = p_gold
                    rec["p_wrong_tok"] = p_wrong
                    # forced decision token recovery
                    forced_prefix = reader.tok.decode(gold_ids[: cp + 1])
                    forced_ans = reader.generate(full_prompt, prefill=forced_prefix)
                    f_ok, _ = classify(forced_ans, t["gold"], t["conf_values"])
                    rec["forced_decision_recovers"] = f_ok
                    rec["forced_answer"] = forced_ans[:200]
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        fh.flush()
        if (n + 1) % 10 == 0:
            print(f"{n+1}/{len(traps)}", flush=True)
    fh.close()
    print("done")


if __name__ == "__main__":
    main()
