from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class RoundRecord:
    session_id: str
    round_id: str
    timestamp: str
    user: str
    assistant: str
    source_ids: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class QueryRecord:
    question_id: str
    haystack_id: str
    question: str
    gold: str
    category: str
    is_abstention: bool
    evidence_refs: list[Any]
    timestamp: str = ""


@dataclass(frozen=True)
class HaystackRecord:
    haystack_id: str
    rounds: list[RoundRecord]
    queries: list[QueryRecord]


@dataclass(frozen=True)
class DatasetBundle:
    dataset: str
    haystacks: list[HaystackRecord]
    source: str
    raw_path: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


def processed_dir(dataset: str) -> Path:
    if dataset == "longmemeval_m":
        return PROJECT_ROOT / "data" / "longmemeval_m" / "processed"
    return PROJECT_ROOT / "data" / dataset / "processed"


def raw_dir(dataset: str) -> Path:
    return PROJECT_ROOT / "data" / dataset / "raw"


def load_dataset_bundle(dataset: str) -> DatasetBundle:
    if dataset == "demo_longmemeval":
        return DatasetBundle(dataset=dataset, haystacks=_demo_longmemeval(), source="demo")
    if dataset == "demo_locomo":
        return DatasetBundle(dataset=dataset, haystacks=_demo_locomo(), source="demo")
    if dataset == "longmemeval":
        path = find_longmemeval_file(raw_dir(dataset))
        haystacks, metadata = _parse_longmemeval(path)
        _assert_bundle(dataset, haystacks, path)
        return DatasetBundle(dataset=dataset, haystacks=haystacks, source="raw", raw_path=str(path), metadata=metadata)
    if dataset == "longmemeval_m":
        path = raw_dir("longmemeval") / "longmemeval_m"
        if not path.exists():
            raise FileNotFoundError(
                f"longmemeval_m not found at {path}. "
                "Download it with: curl -L -o data/longmemeval/raw/longmemeval_m "
                "https://huggingface.co/datasets/xiaowu0162/longmemeval/resolve/main/longmemeval_m"
            )
        haystacks, metadata = _parse_longmemeval(path)
        _assert_bundle(dataset, haystacks, path)
        return DatasetBundle(dataset=dataset, haystacks=haystacks, source="raw", raw_path=str(path), metadata=metadata)
    if dataset == "locomo":
        path = find_locomo_file(raw_dir(dataset))
        haystacks = parse_locomo(path)
        _assert_bundle(dataset, haystacks, path)
        return DatasetBundle(dataset=dataset, haystacks=haystacks, source="raw", raw_path=str(path))
    if dataset == "suite":
        path = find_suite_file()
        haystacks, metadata = parse_suite(path)
        _assert_bundle(dataset, haystacks, path)
        return DatasetBundle(dataset=dataset, haystacks=haystacks, source="synthetic", raw_path=str(path), metadata=metadata)
    raise ValueError(f"Unknown dataset '{dataset}'. Use longmemeval, longmemeval_m, locomo, suite, demo_longmemeval, or demo_locomo.")


def _assert_bundle(dataset: str, haystacks: list[HaystackRecord], path: Path) -> None:
    query_count = sum(len(haystack.queries) for haystack in haystacks)
    round_count = sum(len(haystack.rounds) for haystack in haystacks)
    if not haystacks or not query_count or not round_count:
        raise RuntimeError(f"{dataset} parser produced empty output from {path}")


def find_longmemeval_file(root: Path) -> Path:
    if not root.exists():
        raise FileNotFoundError(f"LongMemEval raw directory missing: {root}. Run data_prep/download_data.sh first.")
    all_files = [
        path
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and (path.name in {"longmemeval_s", "longmemeval_m", "longmemeval_oracle"} or path.suffix.lower() in {".json", ".jsonl"})
    ]
    # Prefer longmemeval_s when searching for the default S dataset; prevents M presence from shadowing S.
    prefer_s = [p for p in all_files if p.name == "longmemeval_s"]
    others   = [p for p in all_files if p.name != "longmemeval_s"]
    candidates = prefer_s + others
    for path in candidates:
        try:
            records = _load_json_records(path, limit=3)
        except Exception:
            continue
        if records and isinstance(records[0].get("haystack_sessions"), list):
            return path
    raise FileNotFoundError(f"No LongMemEval JSON/JSONL file with haystack_sessions found under {root}")


def find_locomo_file(root: Path) -> Path:
    exact = root / "locomo10.json"
    if exact.exists():
        return exact
    matches = sorted(path for path in root.rglob("locomo10.json") if path.is_file())
    if matches:
        return matches[0]
    raise FileNotFoundError(f"locomo10.json not found under {root}. Run data_prep/download_data.sh first.")


def find_suite_file() -> Path:
    path = PROJECT_ROOT / "data" / "suite" / "processed" / "suite.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Suite JSONL missing: {path}. Run python data_prep/build_suite.py first.")
    return path


def _load_json_records(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    value = json.loads(line)
                    if isinstance(value, dict):
                        records.append(value)
                if limit is not None and len(records) >= limit:
                    break
        return records
    value = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(value, list):
        records = [item for item in value if isinstance(item, dict)]
    elif isinstance(value, dict):
        for key in ("data", "examples", "records"):
            nested = value.get(key)
            if isinstance(nested, list):
                records = [item for item in nested if isinstance(item, dict)]
                break
        if not records:
            records = [value]
    return records[:limit] if limit is not None else records


def parse_longmemeval(path: Path) -> list[HaystackRecord]:
    haystacks, _metadata = _parse_longmemeval(path)
    return haystacks


def _parse_longmemeval(path: Path) -> tuple[list[HaystackRecord], dict[str, Any]]:
    records = _load_json_records(path)
    haystacks: list[HaystackRecord] = []
    role_stats = {
        "sessions": 0,
        "non_user_start_sessions": 0,
        "consecutive_same_role_sessions": 0,
    }
    for idx, record in enumerate(records):
        sessions = record.get("haystack_sessions")
        if not isinstance(sessions, list):
            raise ValueError(f"LongMemEval record {idx} missing list haystack_sessions")
        session_ids = [str(value) for value in _as_list(record.get("haystack_session_ids"))]
        session_dates = [str(value) for value in _as_list(record.get("haystack_dates"))]
        qid = str(record.get("question_id") or record.get("id") or f"lme_{idx:05d}")
        question = str(record.get("question") or record.get("query") or "")
        gold = _answer_text(record.get("answer") or record.get("gold") or record.get("target"))
        category = str(record.get("question_type") or record.get("category") or record.get("task") or "unlabeled")
        answer_session_ids = {str(value) for value in _as_list(record.get("answer_session_ids"))}
        rounds: list[RoundRecord] = []
        evidence_refs: list[dict[str, str]] = []
        for session_idx, session_turns in enumerate(sessions):
            if not isinstance(session_turns, list):
                raise ValueError(f"LongMemEval record {qid} session {session_idx} is not a turn list")
            session_id = session_ids[session_idx] if session_idx < len(session_ids) else _longmem_session_id(session_idx, session_turns)
            session_aliases = {session_id, str(session_idx), str(session_idx + 1)}
            timestamp = session_dates[session_idx] if session_idx < len(session_dates) else _session_timestamp(session_turns)
            _update_role_stats(session_turns, role_stats)
            for pair_idx, pair in enumerate(_pair_turns(session_turns, source_prefix=session_id)):
                source_ids = tuple(pair["source_ids"])
                rounds.append(
                    RoundRecord(
                        session_id=session_id,
                        round_id=str(pair_idx),
                        timestamp=timestamp,
                        user=pair["user"],
                        assistant=pair["assistant"],
                        source_ids=source_ids,
                    )
                )
                if _longmem_pair_has_answer(pair["turns"], session_aliases, answer_session_ids):
                    evidence_refs.append({"session_id": session_id, "round_id": str(pair_idx), "source_ids": list(source_ids)})
        query = QueryRecord(
            question_id=qid,
            haystack_id=qid,
            question=question,
            gold=gold,
            category=category,
            is_abstention=_longmem_is_abstention(qid, record),
            evidence_refs=evidence_refs,
            timestamp=str(record.get("timestamp") or record.get("time") or ""),
        )
        haystacks.append(HaystackRecord(haystack_id=qid, rounds=rounds, queries=[query]))
    return haystacks, {"role_stats": role_stats}


def _longmem_session_id(session_idx: int, session_turns: list[Any]) -> str:
    for turn in session_turns:
        if isinstance(turn, dict):
            for key in ("session_id", "session_idx", "session_index"):
                if key in turn:
                    return str(turn[key])
    return str(session_idx)


def _longmem_pair_has_answer(turns: list[dict[str, Any]], session_aliases: set[str], answer_session_ids: set[str]) -> bool:
    session_marked = not answer_session_ids or bool(session_aliases.intersection(answer_session_ids))
    return session_marked and any(bool(turn.get("has_answer")) for turn in turns)


def _longmem_is_abstention(qid: str, record: dict[str, Any]) -> bool:
    if qid.endswith("_abs"):
        return True
    value = record.get("is_abstention")
    if isinstance(value, bool):
        return value
    return str(record.get("question_type") or record.get("category") or "").lower() == "abstention"


def parse_locomo(path: Path) -> list[HaystackRecord]:
    records = _load_json_records(path)
    haystacks: list[HaystackRecord] = []
    for idx, record in enumerate(records):
        conversation = record.get("conversation")
        if not isinstance(conversation, dict):
            raise ValueError(f"LoCoMo record {idx} missing conversation dict")
        hid = str(record.get("conversation_id") or record.get("sample_id") or record.get("id") or f"locomo_{idx:05d}")
        rounds: list[RoundRecord] = []
        for session_id in _locomo_session_ids(conversation):
            turns = conversation.get(session_id)
            if not isinstance(turns, list):
                continue
            timestamp = str(conversation.get(f"{session_id}_date_time") or conversation.get(f"{session_id}_datetime") or "")
            for pair_idx, pair in enumerate(_pair_turns(turns, locomo=True)):
                rounds.append(
                    RoundRecord(
                        session_id=session_id,
                        round_id=str(pair_idx),
                        timestamp=timestamp,
                        user=pair["user"],
                        assistant=pair["assistant"],
                        source_ids=tuple(pair["source_ids"]),
                    )
                )
        queries: list[QueryRecord] = []
        qa_items = record.get("qa") or record.get("qas") or []
        if not isinstance(qa_items, list):
            raise ValueError(f"LoCoMo record {hid} has non-list qa")
        for q_idx, qa in enumerate(item for item in qa_items if isinstance(item, dict)):
            category_value = qa.get("category", record.get("category", "unlabeled"))
            qid = str(qa.get("question_id") or qa.get("qid") or f"{hid}_q{q_idx:04d}")
            queries.append(
                QueryRecord(
                    question_id=qid,
                    haystack_id=hid,
                    question=str(qa.get("question") or qa.get("query") or ""),
                    gold=_answer_text(qa.get("answer") or qa.get("gold")),
                    category=str(category_value),
                    is_abstention=str(category_value) == "5",
                    evidence_refs=_as_list(qa.get("evidence")),
                    timestamp=str(qa.get("timestamp") or qa.get("time") or ""),
                )
            )
        haystacks.append(HaystackRecord(haystack_id=hid, rounds=rounds, queries=queries))
    return haystacks


def parse_suite(path: Path) -> tuple[list[HaystackRecord], dict[str, Any]]:
    records = _load_json_records(path)
    haystacks: list[HaystackRecord] = []
    sim_band_counts: dict[str, int] = {}
    category_counts: dict[str, int] = {}
    for idx, scenario in enumerate(records):
        hid = str(scenario.get("scenario_id") or f"suite_{idx:05d}")
        category = str(scenario.get("category") or "unlabeled")
        sim_band = str(scenario.get("sim_band") or "")
        category_counts[category] = category_counts.get(category, 0) + 1
        sim_band_counts[sim_band] = sim_band_counts.get(sim_band, 0) + 1
        rounds: list[RoundRecord] = []
        for memory_idx, memory in enumerate(scenario.get("memories", []) or []):
            if not isinstance(memory, dict):
                continue
            source_id = str(memory.get("memory_id") or f"{hid}::memory_{memory_idx:02d}")
            rounds.append(
                RoundRecord(
                    session_id=str(memory.get("session_id") or f"memory_{memory_idx:02d}"),
                    round_id="0",
                    timestamp=str(memory.get("ts") or memory.get("timestamp") or ""),
                    user=str(memory.get("text") or ""),
                    assistant="",
                    source_ids=(source_id,),
                )
            )
        for filler_idx, filler in enumerate(scenario.get("filler_sessions", []) or []):
            if not isinstance(filler, dict):
                continue
            source_id = str(filler.get("filler_id") or f"{hid}::filler_{filler_idx:02d}")
            rounds.append(
                RoundRecord(
                    session_id=str(filler.get("session_id") or f"filler_{filler_idx:02d}"),
                    round_id="0",
                    timestamp=str(filler.get("ts") or filler.get("timestamp") or ""),
                    user=str(filler.get("text") or ""),
                    assistant="",
                    source_ids=(source_id,),
                )
            )
        queries: list[QueryRecord] = []
        for probe_idx, probe in enumerate(scenario.get("probes", []) or []):
            if not isinstance(probe, dict):
                continue
            qid = str(probe.get("probe_id") or f"{hid}__p{probe_idx:02d}")
            queries.append(
                QueryRecord(
                    question_id=qid,
                    haystack_id=hid,
                    question=str(probe.get("question") or ""),
                    gold=_answer_text(probe.get("gold")),
                    category=category,
                    is_abstention=False,
                    evidence_refs=[str(value) for value in _as_list(probe.get("target_ids"))],
                    timestamp=str(probe.get("timestamp") or ""),
                )
            )
        haystacks.append(HaystackRecord(haystack_id=hid, rounds=rounds, queries=queries))
    return haystacks, {
        "suite_path": str(path),
        "scenario_count": len(haystacks),
        "category_counts": dict(sorted(category_counts.items())),
        "sim_band_counts": dict(sorted(sim_band_counts.items())),
    }


def _locomo_session_ids(conversation: dict[str, Any]) -> list[str]:
    def order_key(value: str) -> tuple[int, str]:
        match = re.search(r"(\d+)$", value)
        return (int(match.group(1)) if match else 10**9, value)

    return sorted(
        [key for key, value in conversation.items() if re.fullmatch(r"session_\d+", key) and isinstance(value, list)],
        key=order_key,
    )


def _pair_turns(turns: list[Any], locomo: bool = False, source_prefix: str = "") -> list[dict[str, Any]]:
    normalized = [
        _normalize_turn(turn, idx, locomo=locomo, source_prefix=source_prefix)
        for idx, turn in enumerate(turns)
        if isinstance(turn, dict)
    ]
    pairs: list[dict[str, Any]] = []
    for pair_idx in range(0, len(normalized), 2):
        first = normalized[pair_idx]
        second = normalized[pair_idx + 1] if pair_idx + 1 < len(normalized) else None
        pairs.append(
            {
                "user": first["text"],
                "assistant": second["text"] if second else "",
                "source_ids": [first["source_id"]] + ([second["source_id"]] if second else []),
                "turns": [first["raw"]] + ([second["raw"]] if second else []),
            }
        )
    return pairs


def _normalize_turn(turn: dict[str, Any], idx: int, locomo: bool = False, source_prefix: str = "") -> dict[str, Any]:
    speaker = str(turn.get("speaker") or turn.get("role") or turn.get("from") or "")
    text = str(turn.get("text") or turn.get("content") or turn.get("message") or "")
    if locomo and speaker:
        text = f"{speaker}: {text}"
    source_id = f"{source_prefix}:{idx}" if source_prefix else str(turn.get("dia_id") or turn.get("turn_id") or turn.get("id") or idx)
    return {"text": text, "source_id": source_id, "raw": turn}


def _role_name(turn: dict[str, Any]) -> str:
    return str(turn.get("role") or turn.get("speaker") or turn.get("from") or "").strip().lower()


def _is_user_role(role: str) -> bool:
    return role in {"user", "human", "prompter"} or role.startswith("user")


def _update_role_stats(turns: list[Any], stats: dict[str, int]) -> None:
    roles = [_role_name(turn) for turn in turns if isinstance(turn, dict)]
    if not roles:
        return
    stats["sessions"] += 1
    if not _is_user_role(roles[0]):
        stats["non_user_start_sessions"] += 1
    if any(role and role == prev for prev, role in zip(roles, roles[1:])):
        stats["consecutive_same_role_sessions"] += 1


def _session_timestamp(turns: list[Any]) -> str:
    for turn in turns:
        if isinstance(turn, dict):
            for key in ("timestamp", "time", "date", "created_at"):
                if turn.get(key):
                    return str(turn[key])
    return ""


def _answer_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return "; ".join(str(item) for item in value)
    if isinstance(value, dict):
        for key in ("answer", "text", "value"):
            if key in value:
                return _answer_text(value[key])
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return str(value)


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def write_queries(dataset: str, bundle: DatasetBundle) -> list[dict[str, Any]]:
    out_dir = processed_dir(dataset)
    out_dir.mkdir(parents=True, exist_ok=True)
    queries = [asdict(query) for haystack in bundle.haystacks for query in haystack.queries]
    (out_dir / "queries.json").write_text(json.dumps(queries, ensure_ascii=False, indent=2), encoding="utf-8")
    if dataset == "locomo":
        sampled = stratified_sample(queries, n=300, seed=13)
        (out_dir / "sampled_300.json").write_text(json.dumps(sampled, ensure_ascii=False, indent=2), encoding="utf-8")
        future = locomo_future_split(queries, bundle)
        (out_dir / "future_split.json").write_text(json.dumps(future, ensure_ascii=False, indent=2), encoding="utf-8")
    if dataset == "suite":
        write_suite_splits(queries)
    return queries


SPLIT_QUERY_KEYS = ("question_id", "haystack_id", "question", "gold", "category", "is_abstention", "timestamp")


def _split_record(record: dict[str, Any]) -> dict[str, Any]:
    return {key: record.get(key) for key in SPLIT_QUERY_KEYS if key in record}


def write_suite_splits(queries: list[dict[str, Any]], seed: int = 13, audit_ratio: float = 0.6) -> dict[str, int]:
    split_dir = PROJECT_ROOT / "data" / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    scenarios: dict[str, dict[str, Any]] = {}
    for query in queries:
        hid = str(query.get("haystack_id"))
        scenarios.setdefault(hid, {"category": str(query.get("category", "unknown")), "queries": []})
        scenarios[hid]["queries"].append(query)
    by_category: dict[str, list[str]] = {}
    for hid, record in scenarios.items():
        by_category.setdefault(str(record["category"]), []).append(hid)
    rng = random.Random(seed)
    audit_scenarios: set[str] = set()
    test_scenarios: set[str] = set()
    for _category, hids in sorted(by_category.items()):
        items = sorted(hids)
        rng.shuffle(items)
        cut = int(round(len(items) * audit_ratio))
        if len(items) > 1:
            cut = min(max(cut, 1), len(items) - 1)
        audit_scenarios.update(items[:cut])
        test_scenarios.update(items[cut:])
    audit = sorted((_split_record(query) for query in queries if str(query.get("haystack_id")) in audit_scenarios), key=lambda row: str(row["question_id"]))
    test = sorted((_split_record(query) for query in queries if str(query.get("haystack_id")) in test_scenarios), key=lambda row: str(row["question_id"]))
    (split_dir / "suite_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    (split_dir / "suite_test.json").write_text(json.dumps(test, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"audit": len(audit), "test": len(test), "audit_scenarios": len(audit_scenarios), "test_scenarios": len(test_scenarios)}


def stratified_sample(records: list[dict[str, Any]], n: int, seed: int = 13) -> list[dict[str, Any]]:
    if len(records) <= n:
        return sorted(records, key=lambda item: item["question_id"])
    rng = random.Random(seed)
    groups: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        groups.setdefault(str(record.get("category", "unlabeled")), []).append(record)
    selected: list[dict[str, Any]] = []
    remaining = n
    group_items = sorted(groups.items())
    for idx, (_, items) in enumerate(group_items):
        quota = remaining if idx == len(group_items) - 1 else round(n * len(items) / len(records))
        quota = min(len(items), max(0, quota))
        selected.extend(rng.sample(items, quota))
        remaining = n - len(selected)
    while len(selected) < n:
        pool = [item for item in records if item not in selected]
        selected.append(rng.choice(pool))
    return sorted(selected[:n], key=lambda item: item["question_id"])


def locomo_future_split(queries: list[dict[str, Any]], bundle: DatasetBundle) -> dict[str, list[str]]:
    ordered = sorted(
        bundle.haystacks,
        key=lambda haystack: min((round_.timestamp for round_ in haystack.rounds if round_.timestamp), default=haystack.haystack_id),
    )
    cutoff = max(1, int(len(ordered) * 0.7)) if ordered else 0
    audit_haystacks = {haystack.haystack_id for haystack in ordered[:cutoff]}
    future_haystacks = {haystack.haystack_id for haystack in ordered[cutoff:]}
    return {
        "audit_candidate": [q["question_id"] for q in queries if q["haystack_id"] in audit_haystacks],
        "future_test": [q["question_id"] for q in queries if q["haystack_id"] in future_haystacks],
    }


def _demo_longmemeval() -> list[HaystackRecord]:
    cities = [
        "Lisbon",
        "Berlin",
        "Kyoto",
        "Nairobi",
        "Oslo",
        "Quito",
        "Seoul",
        "Dublin",
        "Prague",
        "Boston",
        "Madrid",
        "Helsinki",
        "Warsaw",
        "Zurich",
        "Taipei",
        "Vienna",
        "Athens",
        "Lima",
        "Reykjavik",
        "Tallinn",
    ]
    haystacks: list[HaystackRecord] = []
    for idx, city in enumerate(cities):
        qid = f"demo_lme_{idx:03d}"
        rounds = [
            RoundRecord("s0", "0", f"2025-01-{idx % 28 + 1:02d}", f"User {idx} likes espresso.", "Noted.", ("s0:0", "s0:1")),
            RoundRecord(
                "s1",
                "0",
                f"2025-02-{idx % 28 + 1:02d}",
                f"User {idx} visited {city} for the badge pickup and kept the receipt.",
                f"I will remember that the badge pickup trip was in {city}.",
                ("s1:0", "s1:1"),
            ),
            RoundRecord("s2", "0", f"2025-03-{idx % 28 + 1:02d}", f"User {idx} later discussed a workshop.", "Noted.", ("s2:0", "s2:1")),
        ]
        query = QueryRecord(
            question_id=qid,
            haystack_id=qid,
            question=f"What city did user {idx} visit for the badge pickup?",
            gold=city,
            category=["single-hop", "multi-hop", "temporal", "update"][idx % 4],
            is_abstention=False,
            evidence_refs=[{"session_id": "s1", "round_id": "0"}],
        )
        haystacks.append(HaystackRecord(qid, rounds, [query]))
    abs_qid = "demo_lme_abs_abs"
    haystacks.append(
        HaystackRecord(
            abs_qid,
            [RoundRecord("s0", "0", "2025-04-01", "The user did not provide their locker code.", "Noted.", ("s0:0", "s0:1"))],
            [QueryRecord(abs_qid, abs_qid, "What is the user's locker code?", "unavailable", "abstention", True, [])],
        )
    )
    return haystacks


def _demo_locomo() -> list[HaystackRecord]:
    categories = ["1", "2", "3", "5"]
    haystacks: list[HaystackRecord] = []
    for hid_idx in range(12):
        hid = f"demo_locomo_{hid_idx:03d}"
        rounds = [
            RoundRecord("session_1", "0", f"2025-01-{hid_idx + 1:02d}", f"Alex packed a blue notebook for meeting {hid_idx}.", "Recorded.", ("D1:1", "D1:2")),
            RoundRecord("session_2", "0", f"2025-02-{hid_idx + 1:02d}", f"Alex moved the notebook to shelf {hid_idx}.", "Recorded.", ("D2:1", "D2:2")),
        ]
        queries: list[QueryRecord] = []
        for q_idx, category in enumerate(categories):
            qid = f"{hid}_q{q_idx:02d}"
            is_abs = category == "5"
            queries.append(
                QueryRecord(
                    question_id=qid,
                    haystack_id=hid,
                    question=(
                        f"Where did Alex move the notebook for dialogue {hid_idx}?"
                        if not is_abs
                        else f"What was Alex's passport number in dialogue {hid_idx}?"
                    ),
                    gold=f"shelf {hid_idx}" if not is_abs else "unavailable",
                    category=category,
                    is_abstention=is_abs,
                    evidence_refs=["D2:1"] if not is_abs else [],
                    timestamp=f"2025-02-{hid_idx + 1:02d}",
                )
            )
        haystacks.append(HaystackRecord(hid, rounds, queries))
    return haystacks


def normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
