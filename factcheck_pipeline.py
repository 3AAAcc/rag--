#!/usr/bin/env python3
"""
Unified FEVER pipeline for Task 1 (baseline), Task 2, and Task 3 (CoT).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import random
import re
import statistics
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import requests
from tqdm import tqdm

faiss = None  # type: ignore
SentenceTransformer = None  # type: ignore


LABEL_SUPPORTS = "SUPPORTS"
LABEL_REFUTES = "REFUTES"
LABEL_NEI = "NOT_ENOUGH_INFO"
LABELS = [LABEL_SUPPORTS, LABEL_REFUTES, LABEL_NEI]
POSITIVE_LABELS = {LABEL_SUPPORTS, LABEL_REFUTES}


def normalize_page_title(title: str) -> str:
    return title.replace(" ", "_").strip()


def normalize_label(raw: Any) -> str:
    text = str(raw or "").strip().upper()
    text = text.replace("-", "_").replace(" ", "_")
    if "NOT_ENOUGH_INFO" in text or text == "NEI":
        return LABEL_NEI
    if "SUPPORTS" in text:
        return LABEL_SUPPORTS
    if "REFUTES" in text:
        return LABEL_REFUTES
    if "信息不足" in str(raw):
        return LABEL_NEI
    if "支持" in str(raw):
        return LABEL_SUPPORTS
    if "反驳" in str(raw):
        return LABEL_REFUTES
    return "UNKNOWN"


def safe_json_loads(line: str) -> Optional[Dict[str, Any]]:
    line = line.strip()
    if not line:
        return None
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            obj = safe_json_loads(line)
            if obj is not None:
                rows.append(obj)
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def setup_logger(verbose: bool) -> Tuple[logging.Logger, Path]:
    logs_dir = Path("logs")
    logs_dir.mkdir(parents=True, exist_ok=True)
    logfile = logs_dir / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

    logger = logging.getLogger("factcheck")
    logger.handlers.clear()
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    sh = logging.StreamHandler()
    sh.setLevel(logging.DEBUG if verbose else logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(logfile, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    return logger, logfile


def require_faiss() -> None:
    global faiss
    if faiss is None:
        try:
            import faiss as _faiss  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "Missing dependency: faiss-cpu. Install with: pip install faiss-cpu"
            ) from exc
        faiss = _faiss
    if faiss is None:
        raise ImportError(
            "Missing dependency: faiss-cpu. Install with: pip install faiss-cpu"
        )


def require_sentence_transformers() -> None:
    global SentenceTransformer
    if SentenceTransformer is None:
        try:
            from sentence_transformers import SentenceTransformer as _SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "Missing dependency: sentence-transformers. Install with: pip install sentence-transformers"
            ) from exc
        SentenceTransformer = _SentenceTransformer
    if SentenceTransformer is None:
        raise ImportError(
            "Missing dependency: sentence-transformers. Install with: pip install sentence-transformers"
        )


def load_env_file(env_path: Path, logger: logging.Logger) -> None:
    if not env_path.exists():
        logger.info("[INIT] Env file not found, skip: %s", env_path)
        return

    loaded = 0
    overwritten = 0
    pattern = re.compile(r"^\s*(?:\$?env:)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)\s*$")
    with env_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip().lstrip("\ufeff")
            if not line or line.startswith("#"):
                continue
            m = pattern.match(line)
            if not m:
                continue
            key = m.group(1).strip()
            value = m.group(2).strip()
            if (value.startswith('"') and value.endswith('"')) or (
                value.startswith("'") and value.endswith("'")
            ):
                value = value[1:-1]
            if key in os.environ and os.environ.get(key) != value:
                overwritten += 1
            os.environ[key] = value
            loaded += 1
    logger.info(
        "[INIT] Env file loaded: %s (set=%d, overwritten=%d)",
        env_path,
        loaded,
        overwritten,
    )


def parse_fever_evidence(
    evidence_field: Any,
) -> Tuple[List[str], List[str], List[List[Dict[str, Any]]]]:
    pages: Set[str] = set()
    sentence_uids: Set[str] = set()
    evidence_sets: List[List[Dict[str, Any]]] = []

    if not isinstance(evidence_field, list):
        return [], [], []

    for ev_set in evidence_field:
        parsed_set: List[Dict[str, Any]] = []
        if not isinstance(ev_set, list):
            continue
        for item in ev_set:
            if not isinstance(item, list) or len(item) < 4:
                continue
            page_raw = item[2]
            sid_raw = item[3]
            if page_raw is None:
                continue
            page = normalize_page_title(str(page_raw))
            sid = int(sid_raw) if isinstance(sid_raw, int) or str(sid_raw).isdigit() else None
            evidence_obj = {"page": page, "sentence_id": sid}
            parsed_set.append(evidence_obj)
            pages.add(page)
            if sid is not None:
                sentence_uids.add(f"{page}#{sid}")
        if parsed_set:
            evidence_sets.append(parsed_set)

    return sorted(pages), sorted(sentence_uids), evidence_sets


def load_fever_records(path: Path, logger: logging.Logger) -> List[Dict[str, Any]]:
    logger.info("[DATA] Loading FEVER records from %s", path)
    rows = read_jsonl(path)
    records: List[Dict[str, Any]] = []
    for row in rows:
        label = normalize_label(row.get("label"))
        if label not in LABELS:
            continue
        pages, sentence_uids, evidence_sets = parse_fever_evidence(row.get("evidence"))
        rec = {
            "id": str(row.get("id")),
            "claim": str(row.get("claim", "")).strip(),
            "gold_label": label,
            "gold_evidence_pages": pages,
            "gold_evidence_sent_ids": sentence_uids,
            "gold_evidence_sets": evidence_sets,
        }
        if rec["claim"]:
            records.append(rec)
    logger.info("[DATA] Loaded %d valid FEVER records", len(records))
    return records


def stratified_sample(
    records: Sequence[Dict[str, Any]], sample_size: int, seed: int
) -> List[Dict[str, Any]]:
    by_label: Dict[str, List[Dict[str, Any]]] = {k: [] for k in LABELS}
    for rec in records:
        by_label[rec["gold_label"]].append(rec)

    if any(len(v) == 0 for v in by_label.values()):
        missing = [k for k, v in by_label.items() if len(v) == 0]
        raise ValueError(f"Cannot stratify sample. Missing labels: {missing}")

    total = len(records)
    if sample_size > total:
        raise ValueError(f"sample_size={sample_size} exceeds dataset size={total}")

    rng = random.Random(seed)
    for lbl in LABELS:
        rng.shuffle(by_label[lbl])

    raw = {lbl: sample_size * len(by_label[lbl]) / total for lbl in LABELS}
    alloc = {lbl: int(math.floor(raw[lbl])) for lbl in LABELS}
    for lbl in LABELS:
        if alloc[lbl] == 0 and sample_size >= len(LABELS):
            alloc[lbl] = 1

    current = sum(alloc.values())
    remainder = sample_size - current
    if remainder > 0:
        fracs = sorted(
            LABELS,
            key=lambda x: (raw[x] - math.floor(raw[x])),
            reverse=True,
        )
        idx = 0
        while remainder > 0:
            lbl = fracs[idx % len(fracs)]
            if alloc[lbl] < len(by_label[lbl]):
                alloc[lbl] += 1
                remainder -= 1
            idx += 1
    elif remainder < 0:
        over = -remainder
        sorted_labels = sorted(LABELS, key=lambda x: alloc[x], reverse=True)
        idx = 0
        while over > 0:
            lbl = sorted_labels[idx % len(sorted_labels)]
            if alloc[lbl] > 1:
                alloc[lbl] -= 1
                over -= 1
            idx += 1

    sampled: List[Dict[str, Any]] = []
    for lbl in LABELS:
        sampled.extend(by_label[lbl][: alloc[lbl]])

    rng.shuffle(sampled)
    if len(sampled) != sample_size:
        raise RuntimeError(
            f"Stratified sample failed. expected={sample_size}, got={len(sampled)}"
        )
    return sampled


def freeze_eval_set(
    fever_path: Path,
    eval_set_path: Path,
    sample_size: int,
    seed: int,
    force_rebuild: bool,
    logger: logging.Logger,
) -> List[Dict[str, Any]]:
    if eval_set_path.exists() and not force_rebuild:
        rows = read_jsonl(eval_set_path)
        logger.info("[DATA] Reusing existing eval set: %s (%d rows)", eval_set_path, len(rows))
        return rows

    records = load_fever_records(fever_path, logger)
    sampled = stratified_sample(records, sample_size=sample_size, seed=seed)
    sampled = sorted(sampled, key=lambda x: x["id"])
    write_jsonl(eval_set_path, sampled)
    logger.info("[DATA] Wrote eval set to %s (%d rows)", eval_set_path, len(sampled))
    return sampled


def parse_wiki_lines(lines_field: Any) -> List[Tuple[int, str]]:
    if not isinstance(lines_field, str):
        return []
    out: List[Tuple[int, str]] = []
    for raw in lines_field.split("\n"):
        row = raw.strip()
        if not row:
            continue
        parts = row.split("\t", 1)
        if len(parts) != 2:
            continue
        sid_raw, sent = parts[0].strip(), parts[1].strip()
        if not sid_raw.isdigit() or not sent:
            continue
        out.append((int(sid_raw), sent))
    return out


def iter_wiki_pages(wiki_dump_dir: Path) -> Iterable[Tuple[str, List[Tuple[int, str]]]]:
    for file_path in sorted(wiki_dump_dir.rglob("*.jsonl")):
        with file_path.open("r", encoding="utf-8") as f:
            for line in f:
                obj = safe_json_loads(line)
                if not obj:
                    continue
                page_id_raw = obj.get("id")
                if page_id_raw is None:
                    continue
                page_id = normalize_page_title(str(page_id_raw))
                sentences = parse_wiki_lines(obj.get("lines"))
                if sentences:
                    yield page_id, sentences


def reservoir_sample_pages(
    wiki_dump_dir: Path,
    excluded_pages: Set[str],
    k: int,
    seed: int,
) -> List[str]:
    if k <= 0:
        return []
    rng = random.Random(seed)
    sample: List[str] = []
    seen = 0
    seen_pages: Set[str] = set()

    for page_id, _ in iter_wiki_pages(wiki_dump_dir):
        if page_id in excluded_pages or page_id in seen_pages:
            continue
        seen_pages.add(page_id)
        seen += 1
        if len(sample) < k:
            sample.append(page_id)
        else:
            j = rng.randint(0, seen - 1)
            if j < k:
                sample[j] = page_id
    return sample


def build_corpus(
    eval_rows: Sequence[Dict[str, Any]],
    wiki_dump_dir: Path,
    corpus_path: Path,
    distractor_ratio: int,
    seed: int,
    force_rebuild: bool,
    logger: logging.Logger,
) -> List[Dict[str, Any]]:
    if corpus_path.exists() and not force_rebuild:
        rows = read_jsonl(corpus_path)
        logger.info("[CORPUS] Reusing existing corpus: %s (%d sentences)", corpus_path, len(rows))
        return rows

    evidence_pages: Set[str] = set()
    for row in eval_rows:
        for p in row.get("gold_evidence_pages", []):
            evidence_pages.add(normalize_page_title(str(p)))

    n_evidence_pages = len(evidence_pages)
    # Retrieval mode in this project uses only gold evidence pages.
    logger.info(
        "[CORPUS] Evidence pages=%d, retrieval corpus uses evidence pages only (distractor_ratio=%d ignored)",
        n_evidence_pages,
        distractor_ratio,
    )
    selected_pages: Set[str] = set(evidence_pages)
    evidence_page_flags = {p: True for p in selected_pages}

    sentences_out: List[Dict[str, Any]] = []
    missing_evidence_pages: Set[str] = set(evidence_pages)
    for page_id, sentences in iter_wiki_pages(wiki_dump_dir):
        if page_id not in selected_pages:
            continue
        if page_id in missing_evidence_pages:
            missing_evidence_pages.remove(page_id)
        for sid, sent in sentences:
            sentences_out.append(
                {
                    "sentence_uid": f"{page_id}#{sid}",
                    "page_title": page_id,
                    "sentence_id": sid,
                    "text": sent,
                    "is_evidence_page": bool(evidence_page_flags.get(page_id, False)),
                }
            )

    write_jsonl(corpus_path, sentences_out)
    logger.info("[CORPUS] Wrote corpus to %s (%d sentences)", corpus_path, len(sentences_out))
    if missing_evidence_pages:
        logger.warning(
            "[CORPUS] Missing %d evidence pages in wiki dump. Example: %s",
            len(missing_evidence_pages),
            list(sorted(missing_evidence_pages))[:5],
        )
    return sentences_out


def load_sentence_encoder(model_name: str, logger: logging.Logger) -> SentenceTransformer:
    require_sentence_transformers()
    logger.info("[INDEX] Loading sentence encoder: %s", model_name)
    return SentenceTransformer(model_name)


def build_or_load_faiss_index(
    corpus_rows: Sequence[Dict[str, Any]],
    corpus_path: Path,
    index_path: Path,
    meta_path: Path,
    embed_model: str,
    force_rebuild: bool,
    logger: logging.Logger,
) -> faiss.Index:
    require_faiss()
    corpus_hash = file_sha256(corpus_path)
    n_rows = len(corpus_rows)

    if index_path.exists() and meta_path.exists() and not force_rebuild:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("corpus_hash") == corpus_hash
            and meta.get("embed_model") == embed_model
            and int(meta.get("sentence_count", -1)) == n_rows
        ):
            logger.info("[INDEX] Reusing index: %s", index_path)
            return faiss.read_index(str(index_path))
        logger.info("[INDEX] Existing index metadata mismatch. Rebuilding.")

    texts = [str(x["text"]) for x in corpus_rows]
    encoder = load_sentence_encoder(embed_model, logger)
    logger.info("[INDEX] Encoding %d sentences", len(texts))
    emb = encoder.encode(
        texts,
        batch_size=128,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    emb = np.asarray(emb, dtype=np.float32)
    dim = int(emb.shape[1])
    index = faiss.IndexFlatIP(dim)
    index.add(emb)

    index_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(index_path))
    meta = {
        "created_at": now_str(),
        "embed_model": embed_model,
        "corpus_hash": corpus_hash,
        "sentence_count": n_rows,
        "dimension": dim,
        "index_type": "IndexFlatIP",
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("[INDEX] Wrote index: %s", index_path)
    logger.info("[INDEX] Wrote metadata: %s", meta_path)
    return index


@dataclass
class ApiCallResult:
    content: str
    latency_ms: float
    retries: int
    error: Optional[str] = None


class QwenClient:
    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        timeout_sec: int = 60,
        max_retries: int = 3,
        backoff_sec: float = 1.2,
        dry_run: bool = False,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries
        self.backoff_sec = backoff_sec
        self.dry_run = dry_run

    def _mock_response(self, prompt: str) -> str:
        text = prompt.lower()
        if "final label" in text:
            return "Reasoning: Mock reasoning.\nFinal Label: NOT_ENOUGH_INFO"
        if "berlin" in text and "eiffel" in text:
            return LABEL_REFUTES
        return LABEL_NEI

    def call(self, prompt: str) -> ApiCallResult:
        if self.dry_run:
            start = time.perf_counter()
            content = self._mock_response(prompt)
            end = time.perf_counter()
            return ApiCallResult(content=content, latency_ms=(end - start) * 1000, retries=0)

        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a fact-checking assistant. "
                        "Return one label from SUPPORTS, REFUTES, NOT_ENOUGH_INFO."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
        }

        retries = 0
        last_error: Optional[str] = None
        while retries <= self.max_retries:
            start = time.perf_counter()
            try:
                resp = requests.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout_sec,
                )
                latency = (time.perf_counter() - start) * 1000
                if resp.status_code >= 400:
                    last_error = f"HTTP {resp.status_code}: {resp.text[:500]}"
                    raise RuntimeError(last_error)
                data = resp.json()
                content = (
                    data.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "")
                    .strip()
                )
                return ApiCallResult(content=content, latency_ms=latency, retries=retries)
            except Exception as exc:  # pylint: disable=broad-except
                last_error = str(exc)
                if retries == self.max_retries:
                    return ApiCallResult(
                        content="",
                        latency_ms=0.0,
                        retries=retries,
                        error=last_error,
                    )
                time.sleep(self.backoff_sec * (2 ** retries))
                retries += 1

        return ApiCallResult(content="", latency_ms=0.0, retries=retries, error=last_error)


def parse_predicted_label(raw_output: str) -> str:
    txt = (raw_output or "").strip()
    if not txt:
        return LABEL_NEI
    final_label_match = re.search(
        r"FINAL\s*LABEL\s*:\s*(SUPPORTS|REFUTES|NOT[_ ]ENOUGH[_ ]INFO|NEI)",
        txt.upper(),
    )
    if final_label_match:
        return normalize_label(final_label_match.group(1))
    label = normalize_label(txt)
    if label in LABELS:
        return label
    candidates = re.findall(r"(SUPPORTS|REFUTES|NOT[_ ]ENOUGH[_ ]INFO|NEI)", txt.upper())
    if candidates:
        return normalize_label(candidates[0])
    return LABEL_NEI


def build_baseline_prompt(claim: str) -> str:
    return (
        "Determine whether the following claim is factual.\n\n"
        f"Claim: {claim}\n\n"
        "Return one label only: SUPPORTS, REFUTES, or NOT_ENOUGH_INFO."
    )


def build_task3_cot_prompt(claim: str) -> str:
    return (
        "You are a fact-checking assistant.\n"
        "Please think step by step and determine whether the claim is correct.\n"
        "Use this exact output format:\n"
        "Reasoning: <step-by-step>\n"
        "Final Label: SUPPORTS|REFUTES|NOT_ENOUGH_INFO\n\n"
        f"Claim: {claim}"
    )


def build_rag_prompt(claim: str, evidences: Sequence[Dict[str, Any]]) -> str:
    lines = []
    for i, ev in enumerate(evidences, start=1):
        lines.append(
            f"{i}. ({ev['page_title']}#{ev['sentence_id']}, score={ev['score']:.4f}) {ev['text']}"
        )
    evidence_block = "\n".join(lines) if lines else "No evidence retrieved."
    return (
        "You are a fact-checking assistant.\n"
        "Given a claim and retrieved evidence, return exactly one label: "
        "SUPPORTS, REFUTES, or NOT_ENOUGH_INFO.\n\n"
        f"Claim: {claim}\n\n"
        f"Evidence:\n{evidence_block}\n\n"
        "Label:"
    )


def retrieve_top_k(
    claim: str,
    encoder: SentenceTransformer,
    index: faiss.Index,
    corpus_rows: Sequence[Dict[str, Any]],
    top_k: int,
) -> List[Dict[str, Any]]:
    vec = encoder.encode([claim], convert_to_numpy=True, normalize_embeddings=True)
    vec = np.asarray(vec, dtype=np.float32)
    scores, indices = index.search(vec, top_k)

    out: List[Dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0 or idx >= len(corpus_rows):
            continue
        src = corpus_rows[int(idx)]
        out.append(
            {
                "sentence_uid": src["sentence_uid"],
                "page_title": src["page_title"],
                "sentence_id": src["sentence_id"],
                "text": src["text"],
                "score": float(score),
            }
        )
    return out


def has_gold_evidence_hit(
    gold_sentence_uids: Sequence[str],
    retrieved: Sequence[Dict[str, Any]],
) -> bool:
    gold = set(gold_sentence_uids)
    if not gold:
        return False
    got = {str(x.get("sentence_uid")) for x in retrieved}
    return len(gold & got) > 0


def build_sentence_lookup(corpus_rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    return {str(row["sentence_uid"]): row for row in corpus_rows}


def collect_oracle_evidence(
    rec: Dict[str, Any],
    sentence_lookup: Dict[str, Dict[str, Any]],
    max_sentences: int = 5,
) -> List[Dict[str, Any]]:
    selected_uids: List[str] = []
    sets = rec.get("gold_evidence_sets", [])
    # Prefer the first complete evidence set.
    for ev_set in sets:
        candidate: List[str] = []
        ok = True
        for item in ev_set:
            page = normalize_page_title(str(item.get("page", "")))
            sid = item.get("sentence_id")
            if sid is None:
                ok = False
                break
            uid = f"{page}#{sid}"
            if uid not in sentence_lookup:
                ok = False
                break
            candidate.append(uid)
        if ok and candidate:
            selected_uids = candidate
            break

    # Fallback to any available gold sentence ids.
    if not selected_uids:
        for uid in rec.get("gold_evidence_sent_ids", []):
            if uid in sentence_lookup:
                selected_uids.append(uid)

    # Deduplicate while keeping order.
    seen: Set[str] = set()
    dedup: List[str] = []
    for uid in selected_uids:
        if uid in seen:
            continue
        seen.add(uid)
        dedup.append(uid)

    evidences: List[Dict[str, Any]] = []
    for uid in dedup[:max_sentences]:
        src = sentence_lookup[uid]
        evidences.append(
            {
                "sentence_uid": uid,
                "page_title": src["page_title"],
                "sentence_id": src["sentence_id"],
                "text": src["text"],
                "score": 1.0,
                "source": "gold",
            }
        )
    return evidences


def build_oracle_prompt(claim: str, evidences: Sequence[Dict[str, Any]]) -> str:
    lines = []
    for i, ev in enumerate(evidences, start=1):
        lines.append(f"{i}. ({ev['page_title']}#{ev['sentence_id']}) {ev['text']}")
    evidence_block = "\n".join(lines) if lines else "No gold evidence provided."
    return (
        "You are a fact-checking assistant.\n"
        "Use the provided gold evidence to judge the claim.\n"
        "Return exactly one label: SUPPORTS, REFUTES, or NOT_ENOUGH_INFO.\n\n"
        f"Claim: {claim}\n\n"
        f"Evidence:\n{evidence_block}\n\n"
        "Label:"
    )


def export_oracle_evidence_rows(
    eval_rows: Sequence[Dict[str, Any]],
    sentence_lookup: Dict[str, Dict[str, Any]],
    out_path: Path,
    oracle_max_evidence: int,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for rec in eval_rows:
        evidences = collect_oracle_evidence(
            rec=rec,
            sentence_lookup=sentence_lookup,
            max_sentences=oracle_max_evidence,
        )
        rows.append(
            {
                "id": rec["id"],
                "claim": rec["claim"],
                "gold_label": rec["gold_label"],
                "oracle_evidence": evidences,
            }
        )
    write_jsonl(out_path, rows)
    return rows


def run_oracle(
    eval_rows: Sequence[Dict[str, Any]],
    client: QwenClient,
    sentence_lookup: Dict[str, Dict[str, Any]],
    oracle_max_evidence: int,
    out_path: Path,
    verbose: bool,
    logger: logging.Logger,
) -> List[Dict[str, Any]]:
    logger.info("[ORACLE] Starting oracle inference (%d claims)", len(eval_rows))
    rows_out: List[Dict[str, Any]] = []
    ok = 0
    fail = 0
    retries_total = 0
    latencies: List[float] = []

    pbar = tqdm(eval_rows, desc="[ORACLE] claims", unit="claim")
    for rec in pbar:
        claim = rec["claim"]
        evidences = collect_oracle_evidence(
            rec=rec,
            sentence_lookup=sentence_lookup,
            max_sentences=oracle_max_evidence,
        )
        prompt = build_oracle_prompt(claim, evidences)
        result = client.call(prompt)
        retries_total += result.retries
        if result.latency_ms > 0:
            latencies.append(result.latency_ms)

        pred = parse_predicted_label(result.content)
        is_ok = result.error is None
        ok += int(is_ok)
        fail += int(not is_ok)
        evidence_available = len(evidences) > 0

        rows_out.append(
            {
                "id": rec["id"],
                "claim": claim,
                "gold_label": rec["gold_label"],
                "pred_label": pred,
                "raw_output": result.content,
                "latency_ms": round(result.latency_ms, 2),
                "retries": result.retries,
                "error": result.error,
                "method": "oracle",
                "oracle_evidence": evidences,
                "evidence_hit": evidence_available,
            }
        )
        avg_latency = statistics.mean(latencies) if latencies else 0.0
        pbar.set_postfix(
            {
                "ok": ok,
                "fail": fail,
                "retry": retries_total,
                "avg_ms": f"{avg_latency:.1f}",
            }
        )
        if verbose:
            logger.info(
                "[ORACLE] id=%s pred=%s gold=%s ev=%d retry=%d err=%s",
                rec["id"],
                pred,
                rec["gold_label"],
                len(evidences),
                result.retries,
                result.error,
            )

    write_jsonl(out_path, rows_out)
    logger.info(
        "[ORACLE] Done. ok=%d fail=%d retries=%d avg_latency_ms=%.2f out=%s",
        ok,
        fail,
        retries_total,
        statistics.mean(latencies) if latencies else 0.0,
        out_path,
    )
    return rows_out


def run_baseline(
    eval_rows: Sequence[Dict[str, Any]],
    client: QwenClient,
    out_path: Path,
    verbose: bool,
    logger: logging.Logger,
) -> List[Dict[str, Any]]:
    logger.info("[BASELINE] Starting baseline inference (%d claims)", len(eval_rows))
    rows_out: List[Dict[str, Any]] = []
    ok = 0
    fail = 0
    retries_total = 0
    latencies: List[float] = []

    pbar = tqdm(eval_rows, desc="[BASELINE] claims", unit="claim")
    for rec in pbar:
        claim = rec["claim"]
        prompt = build_baseline_prompt(claim)
        result = client.call(prompt)
        retries_total += result.retries
        if result.latency_ms > 0:
            latencies.append(result.latency_ms)

        pred = parse_predicted_label(result.content)
        is_ok = result.error is None
        ok += int(is_ok)
        fail += int(not is_ok)

        rows_out.append(
            {
                "id": rec["id"],
                "claim": claim,
                "gold_label": rec["gold_label"],
                "pred_label": pred,
                "raw_output": result.content,
                "latency_ms": round(result.latency_ms, 2),
                "retries": result.retries,
                "error": result.error,
                "method": "baseline",
            }
        )
        avg_latency = statistics.mean(latencies) if latencies else 0.0
        pbar.set_postfix(
            {
                "ok": ok,
                "fail": fail,
                "retry": retries_total,
                "avg_ms": f"{avg_latency:.1f}",
            }
        )
        if verbose:
            logger.info(
                "[BASELINE] id=%s pred=%s gold=%s retry=%d err=%s",
                rec["id"],
                pred,
                rec["gold_label"],
                result.retries,
                result.error,
            )

    write_jsonl(out_path, rows_out)
    logger.info(
        "[BASELINE] Done. ok=%d fail=%d retries=%d avg_latency_ms=%.2f out=%s",
        ok,
        fail,
        retries_total,
        statistics.mean(latencies) if latencies else 0.0,
        out_path,
    )
    return rows_out


def run_rag(
    eval_rows: Sequence[Dict[str, Any]],
    client: QwenClient,
    encoder: SentenceTransformer,
    index: faiss.Index,
    corpus_rows: Sequence[Dict[str, Any]],
    top_k: int,
    out_path: Path,
    verbose: bool,
    logger: logging.Logger,
) -> List[Dict[str, Any]]:
    require_faiss()
    require_sentence_transformers()
    logger.info(
        "[RETRIEVAL] Starting retrieval inference (%d claims, top_k=%d)",
        len(eval_rows),
        top_k,
    )
    rows_out: List[Dict[str, Any]] = []
    ok = 0
    fail = 0
    retries_total = 0
    latencies: List[float] = []

    pbar = tqdm(eval_rows, desc="[RETRIEVAL] claims", unit="claim")
    for rec in pbar:
        claim = rec["claim"]
        evidences = retrieve_top_k(
            claim=claim,
            encoder=encoder,
            index=index,
            corpus_rows=corpus_rows,
            top_k=top_k,
        )
        prompt = build_rag_prompt(claim, evidences)
        result = client.call(prompt)
        retries_total += result.retries
        if result.latency_ms > 0:
            latencies.append(result.latency_ms)
        pred = parse_predicted_label(result.content)
        hit = has_gold_evidence_hit(rec.get("gold_evidence_sent_ids", []), evidences)
        is_ok = result.error is None
        ok += int(is_ok)
        fail += int(not is_ok)

        rows_out.append(
            {
                "id": rec["id"],
                "claim": claim,
                "gold_label": rec["gold_label"],
                "pred_label": pred,
                "raw_output": result.content,
                "latency_ms": round(result.latency_ms, 2),
                "retries": result.retries,
                "error": result.error,
                "method": "retrieval",
                "retrieved_evidence": evidences,
                "evidence_hit": hit,
            }
        )
        avg_latency = statistics.mean(latencies) if latencies else 0.0
        pbar.set_postfix(
            {
                "ok": ok,
                "fail": fail,
                "retry": retries_total,
                "avg_ms": f"{avg_latency:.1f}",
            }
        )
        if verbose:
            logger.info(
                "[RETRIEVAL] id=%s pred=%s gold=%s hit=%s retry=%d err=%s",
                rec["id"],
                pred,
                rec["gold_label"],
                hit,
                result.retries,
                result.error,
            )

    write_jsonl(out_path, rows_out)
    logger.info(
        "[RETRIEVAL] Done. ok=%d fail=%d retries=%d avg_latency_ms=%.2f out=%s",
        ok,
        fail,
        retries_total,
        statistics.mean(latencies) if latencies else 0.0,
        out_path,
    )
    return rows_out


def run_task3_cot(
    eval_rows: Sequence[Dict[str, Any]],
    client: QwenClient,
    out_path: Path,
    verbose: bool,
    logger: logging.Logger,
) -> List[Dict[str, Any]]:
    logger.info("[TASK3-COT] Starting Task3 CoT inference (%d claims)", len(eval_rows))
    rows_out: List[Dict[str, Any]] = []
    ok = 0
    fail = 0
    retries_total = 0
    latencies: List[float] = []

    pbar = tqdm(eval_rows, desc="[TASK3-COT] claims", unit="claim")
    for rec in pbar:
        claim = rec["claim"]
        prompt = build_task3_cot_prompt(claim)
        result = client.call(prompt)
        retries_total += result.retries
        if result.latency_ms > 0:
            latencies.append(result.latency_ms)

        pred = parse_predicted_label(result.content)
        is_ok = result.error is None
        ok += int(is_ok)
        fail += int(not is_ok)

        rows_out.append(
            {
                "id": rec["id"],
                "claim": claim,
                "gold_label": rec["gold_label"],
                "pred_label": pred,
                "raw_output": result.content,
                "latency_ms": round(result.latency_ms, 2),
                "retries": result.retries,
                "error": result.error,
                "method": "task3_cot",
            }
        )
        avg_latency = statistics.mean(latencies) if latencies else 0.0
        pbar.set_postfix(
            {
                "ok": ok,
                "fail": fail,
                "retry": retries_total,
                "avg_ms": f"{avg_latency:.1f}",
            }
        )
        if verbose:
            logger.info(
                "[TASK3-COT] id=%s pred=%s gold=%s retry=%d err=%s",
                rec["id"],
                pred,
                rec["gold_label"],
                result.retries,
                result.error,
            )

    write_jsonl(out_path, rows_out)
    logger.info(
        "[TASK3-COT] Done. ok=%d fail=%d retries=%d avg_latency_ms=%.2f out=%s",
        ok,
        fail,
        retries_total,
        statistics.mean(latencies) if latencies else 0.0,
        out_path,
    )
    return rows_out


def compute_prf(conf_mat: Dict[str, Dict[str, int]], cls: str) -> Dict[str, float]:
    tp = conf_mat[cls][cls]
    fp = sum(conf_mat[g][cls] for g in LABELS if g != cls)
    fn = sum(conf_mat[cls][p] for p in LABELS if p != cls)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def compute_metrics(pred_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    conf: Dict[str, Dict[str, int]] = {g: {p: 0 for p in LABELS} for g in LABELS}
    n = 0
    correct = 0
    for row in pred_rows:
        gold = normalize_label(row.get("gold_label"))
        pred = normalize_label(row.get("pred_label"))
        if gold not in LABELS:
            continue
        if pred not in LABELS:
            pred = LABEL_NEI
        conf[gold][pred] += 1
        n += 1
        if gold == pred:
            correct += 1

    per_class = {cls: compute_prf(conf, cls) for cls in LABELS}
    macro_p = statistics.mean(per_class[c]["precision"] for c in LABELS) if n else 0.0
    macro_r = statistics.mean(per_class[c]["recall"] for c in LABELS) if n else 0.0
    macro_f1 = statistics.mean(per_class[c]["f1"] for c in LABELS) if n else 0.0
    acc = correct / n if n else 0.0

    return {
        "count": n,
        "accuracy": acc,
        "macro_precision": macro_p,
        "macro_recall": macro_r,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "confusion_matrix": conf,
    }


def compute_hallucination_rates(
    pred_rows: Sequence[Dict[str, Any]], method: str
) -> Dict[str, Any]:
    positive_denom = 0
    positive_num = 0
    nei_denom = 0
    nei_num = 0

    for row in pred_rows:
        gold = normalize_label(row.get("gold_label"))
        pred = normalize_label(row.get("pred_label"))

        if pred in POSITIVE_LABELS:
            positive_denom += 1
            if method == "retrieval":
                if not bool(row.get("evidence_hit", False)):
                    positive_num += 1
            else:
                if pred != gold:
                    positive_num += 1

        if gold == LABEL_NEI:
            nei_denom += 1
            if pred in POSITIVE_LABELS:
                nei_num += 1

    unsupported_positive_rate = (
        positive_num / positive_denom if positive_denom > 0 else 0.0
    )
    nei_false_positive_rate = nei_num / nei_denom if nei_denom > 0 else 0.0
    return {
        "unsupported_positive": {
            "numerator": positive_num,
            "denominator": positive_denom,
            "rate": unsupported_positive_rate,
        },
        "nei_false_positive": {
            "numerator": nei_num,
            "denominator": nei_denom,
            "rate": nei_false_positive_rate,
        },
    }


def check_id_consistency(
    eval_rows: Sequence[Dict[str, Any]],
    baseline_rows: Optional[Sequence[Dict[str, Any]]] = None,
    oracle_rows: Optional[Sequence[Dict[str, Any]]] = None,
    retrieval_rows: Optional[Sequence[Dict[str, Any]]] = None,
    task3_rows: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    base_ids = {str(x["id"]) for x in baseline_rows} if baseline_rows is not None else None
    oracle_ids = {str(x["id"]) for x in oracle_rows} if oracle_rows is not None else None
    retrieval_ids = (
        {str(x["id"]) for x in retrieval_rows} if retrieval_rows is not None else None
    )
    task3_ids = {str(x["id"]) for x in task3_rows} if task3_rows is not None else None
    eval_ids = {str(x["id"]) for x in eval_rows}

    result: Dict[str, Any] = {"ok": True, "details": {}}
    if base_ids is not None:
        result["details"]["baseline_match_eval"] = base_ids == eval_ids
        result["details"]["baseline_count"] = len(base_ids)
        if base_ids != eval_ids:
            result["ok"] = False
    if oracle_ids is not None:
        result["details"]["oracle_match_eval"] = oracle_ids == eval_ids
        result["details"]["oracle_count"] = len(oracle_ids)
        if oracle_ids != eval_ids:
            result["ok"] = False
    if retrieval_ids is not None:
        result["details"]["retrieval_match_eval"] = retrieval_ids == eval_ids
        result["details"]["retrieval_count"] = len(retrieval_ids)
        if retrieval_ids != eval_ids:
            result["ok"] = False
    if base_ids is not None and oracle_ids is not None:
        result["details"]["baseline_match_oracle"] = base_ids == oracle_ids
        if base_ids != oracle_ids:
            result["ok"] = False
    if base_ids is not None and retrieval_ids is not None:
        result["details"]["baseline_match_retrieval"] = base_ids == retrieval_ids
        if base_ids != retrieval_ids:
            result["ok"] = False
    if task3_ids is not None:
        result["details"]["task3_match_eval"] = task3_ids == eval_ids
        result["details"]["task3_count"] = len(task3_ids)
        if task3_ids != eval_ids:
            result["ok"] = False
    if base_ids is not None and task3_ids is not None:
        result["details"]["baseline_match_task3"] = base_ids == task3_ids
        if base_ids != task3_ids:
            result["ok"] = False
    return result


def summarize_errors(rows: Sequence[Dict[str, Any]], max_items: int = 10) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for row in rows:
        gold = normalize_label(row.get("gold_label"))
        pred = normalize_label(row.get("pred_label"))
        if gold != pred:
            item = {
                "id": row.get("id"),
                "gold": gold,
                "pred": pred,
                "claim": row.get("claim", "")[:300],
                "method": row.get("method"),
            }
            if row.get("method") == "retrieval":
                ev = row.get("retrieved_evidence", [])
                item["evidence_preview"] = [
                    f"{x.get('page_title')}#{x.get('sentence_id')}: {str(x.get('text', ''))[:120]}"
                    for x in ev[:2]
                ]
            if row.get("method") == "oracle":
                ev = row.get("oracle_evidence", [])
                item["evidence_preview"] = [
                    f"{x.get('page_title')}#{x.get('sentence_id')}: {str(x.get('text', ''))[:120]}"
                    for x in ev[:2]
                ]
            out.append(item)
            if len(out) >= max_items:
                break
    return out


def write_comparison_report(
    report_path: Path,
    metrics: Dict[str, Any],
    hallucination: Dict[str, Any],
    consistency: Dict[str, Any],
    method_errors: Dict[str, List[Dict[str, Any]]],
    method_rows: Dict[str, List[Dict[str, Any]]],
) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)

    def pct(x: float) -> str:
        return f"{x * 100:.2f}%"

    methods = [m for m in ("baseline", "oracle", "retrieval", "task3_cot") if m in metrics]

    lines: List[str] = []
    lines.append("# Task1 + Task2 + Task3 对比报告")
    lines.append("")
    lines.append("## 一致性检查")
    lines.append(f"- overall_ok: `{consistency.get('ok')}`")
    for k, v in consistency.get("details", {}).items():
        lines.append(f"- {k}: `{v}`")
    lines.append("")
    lines.append("## 分类指标")
    lines.append("")
    lines.append("| 指标 | " + " | ".join(m.upper() for m in methods) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(methods)) + "|")
    for metric_name, key in [
        ("Accuracy", "accuracy"),
        ("Macro Precision", "macro_precision"),
        ("Macro Recall", "macro_recall"),
        ("Macro F1", "macro_f1"),
    ]:
        vals = [pct(metrics.get(m, {}).get(key, 0.0)) for m in methods]
        lines.append(f"| {metric_name} | " + " | ".join(vals) + " |")

    if "baseline" in metrics:
        lines.append("")
        lines.append("## 相对 Baseline 提升")
        lines.append("")
        lines.append("| 模式 | ΔAccuracy | ΔMacro Precision | ΔMacro Recall | ΔMacro F1 |")
        lines.append("|---|---:|---:|---:|---:|")
        for m in methods:
            if m == "baseline":
                continue
            delta = metrics.get("delta_vs_baseline", {}).get(m, {})
            lines.append(
                f"| {m} | {pct(delta.get('accuracy', 0.0))} | {pct(delta.get('macro_precision', 0.0))} | {pct(delta.get('macro_recall', 0.0))} | {pct(delta.get('macro_f1', 0.0))} |"
            )

    lines.append("")
    lines.append("## 幻觉率指标")
    lines.append("")
    lines.append("| 指标 | " + " | ".join(m.upper() for m in methods) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(methods)) + "|")
    for metric_name, key in [
        ("Unsupported-Positive Rate", "unsupported_positive"),
        ("NEI False Positive Rate", "nei_false_positive"),
    ]:
        vals = [pct(hallucination.get(m, {}).get(key, {}).get("rate", 0.0)) for m in methods]
        lines.append(f"| {metric_name} | " + " | ".join(vals) + " |")

    for m in methods:
        lines.append("")
        lines.append(f"## 错误样例（{m}，1条）")
        for item in method_errors.get(m, []):
            evp = "; ".join(item.get("evidence_preview", []))
            lines.append(f"- Claim: {item['claim']}")
            lines.append(f"- 预测: {item['gold']} -> {item['pred']}")
            if evp:
                lines.append(f"- 证据片段: {evp}")

    # One-claim raw output comparison across methods.
    if methods:
        id_sets: List[Set[str]] = []
        for m in methods:
            rows = method_rows.get(m, [])
            id_sets.append({str(r.get('id')) for r in rows})
        common_ids = set.intersection(*id_sets) if id_sets else set()

        compare_id = None
        if "task3_cot" in methods:
            task3_rows = method_rows.get("task3_cot", [])
            for row in task3_rows:
                txt = str(row.get("raw_output", ""))
                if "Reasoning:" in txt and str(row.get("id")) in common_ids:
                    compare_id = str(row.get("id"))
                    break
        if compare_id is None and common_ids:
            compare_id = sorted(common_ids)[0]

        if compare_id is not None:
            lines.append("")
            lines.append("## 模型输出内容对比（同一条样本）")
            lines.append(f"- 样本ID: `{compare_id}`")
            lines.append("")
            lines.append("| 方法 | Gold | Pred | 模型输出摘录 |")
            lines.append("|---|---|---|---|")

            for m in methods:
                row = None
                for item in method_rows.get(m, []):
                    if str(item.get("id")) == compare_id:
                        row = item
                        break
                if row is None:
                    continue
                raw = str(row.get("raw_output", "")).replace("\n", " / ").replace("|", "¦").strip()
                limit = 220 if m == "task3_cot" else 120
                if len(raw) > limit:
                    raw = raw[: limit - 3] + "..."
                lines.append(
                    f"| {m} | {row.get('gold_label', '')} | {row.get('pred_label', '')} | {raw} |"
                )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ensure_nonempty(path: Optional[str], arg_name: str) -> Path:
    if not path:
        raise ValueError(f"Missing required argument: {arg_name}")
    return Path(path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Unified FEVER fact-check pipeline")
    parser.add_argument("--env-file", type=str, default=".env", help="dotenv file path")
    parser.add_argument("--fever-data", type=str, default=None, help="FEVER jsonl path")
    parser.add_argument("--wiki-dump", type=str, default=None, help="Wiki dump directory path")
    parser.add_argument("--eval-set", type=str, default="data/eval/eval_v1_50.jsonl")
    parser.add_argument("--corpus-version", type=str, default="v1")
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--distractor-ratio",
        type=int,
        default=0,
        help="Deprecated. Retrieval now uses only gold evidence pages.",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--run",
        choices=["baseline", "task2", "task3", "rag", "both", "all"],
        default="all",
        help="both=baseline+task2, all=baseline+task2+task3, rag is task2 alias",
    )
    parser.add_argument(
        "--task2-mode",
        choices=["oracle", "retrieval", "both"],
        default="both",
        help="Task2 mode selection",
    )
    parser.add_argument("--oracle-max-evidence", type=int, default=5)
    parser.add_argument(
        "--task3-mode",
        choices=["cot"],
        default="cot",
        help="Task3 mode selection (currently only cot)",
    )
    parser.add_argument("--embed-model", type=str, default="all-MiniLM-L6-v2")
    parser.add_argument("--qwen-model", type=str, default=None)
    parser.add_argument(
        "--qwen-base-url",
        type=str,
        default=None,
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="No external API call")
    parser.add_argument("--force-rebuild-eval", action="store_true")
    parser.add_argument("--force-rebuild-corpus", action="store_true")
    parser.add_argument("--force-rebuild-index", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    logger, logfile = setup_logger(args.verbose)
    load_env_file(Path(args.env_file), logger)

    qwen_model = args.qwen_model or os.getenv("QWEN_MODEL", "qwen-plus")
    qwen_base_url = args.qwen_base_url or os.getenv(
        "QWEN_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"
    )

    logger.info("[INIT] Started at %s", now_str())
    logger.info("[INIT] Log file: %s", logfile)
    logger.info(
        "[INIT] run=%s task2_mode=%s task3_mode=%s eval_set=%s corpus_version=%s sample_size=%d top_k=%d",
        args.run,
        args.task2_mode,
        args.task3_mode,
        args.eval_set,
        args.corpus_version,
        args.sample_size,
        args.top_k,
    )

    eval_set_path = Path(args.eval_set)
    corpus_path = Path(f"data/corpus/corpus_{args.corpus_version}_sentences.jsonl")
    index_path = Path(f"artifacts/index/faiss_corpus_{args.corpus_version}.index")
    index_meta_path = Path(f"artifacts/index/faiss_corpus_{args.corpus_version}.meta.json")

    tag = f"{args.corpus_version}_{args.sample_size}"
    baseline_pred_path = Path(f"results/pred_baseline_{tag}.jsonl")
    oracle_pred_path = Path(f"results/pred_oracle_{tag}.jsonl")
    retrieval_pred_path = Path(f"results/pred_retrieval_{tag}.jsonl")
    task3_cot_pred_path = Path(f"results/pred_task3_cot_{tag}.jsonl")
    oracle_evidence_path = Path(f"data/corpus/oracle_evidence_{tag}.jsonl")
    metrics_path = Path(f"results/metrics_{tag}.json")
    hallucination_path = Path(f"results/hallucination_{tag}.json")
    compare_report_path = Path(f"results/compare_task1_task2_task3_{tag}.md")

    if eval_set_path.exists() and not args.force_rebuild_eval:
        eval_rows = read_jsonl(eval_set_path)
        logger.info("[DATA] Loaded existing eval set: %s (%d rows)", eval_set_path, len(eval_rows))
    else:
        fever_path = ensure_nonempty(args.fever_data, "--fever-data")
        eval_rows = freeze_eval_set(
            fever_path=fever_path,
            eval_set_path=eval_set_path,
            sample_size=args.sample_size,
            seed=args.seed,
            force_rebuild=args.force_rebuild_eval,
            logger=logger,
        )

    if len(eval_rows) != args.sample_size:
        logger.warning(
            "[DATA] Eval set size mismatch with --sample-size. eval=%d sample_size=%d",
            len(eval_rows),
            args.sample_size,
        )

    eval_hash = file_sha256(eval_set_path)
    logger.info("[DATA] Eval SHA256: %s", eval_hash)

    run_task2 = args.run in ("task2", "rag", "both", "all")
    run_task3 = args.run in ("task3", "all")
    task2_do_oracle = run_task2 and args.task2_mode in ("oracle", "both")
    task2_do_retrieval = run_task2 and args.task2_mode in ("retrieval", "both")

    corpus_rows: List[Dict[str, Any]] = []
    index: Optional[faiss.Index] = None
    encoder: Optional[SentenceTransformer] = None

    if run_task2:
        wiki_dump_dir = ensure_nonempty(args.wiki_dump, "--wiki-dump")
        corpus_rows = build_corpus(
            eval_rows=eval_rows,
            wiki_dump_dir=wiki_dump_dir,
            corpus_path=corpus_path,
            distractor_ratio=args.distractor_ratio,
            seed=args.seed,
            force_rebuild=args.force_rebuild_corpus,
            logger=logger,
        )
        logger.info("[CORPUS] Corpus SHA256: %s", file_sha256(corpus_path))

        if task2_do_retrieval:
            require_faiss()
            require_sentence_transformers()
            index = build_or_load_faiss_index(
                corpus_rows=corpus_rows,
                corpus_path=corpus_path,
                index_path=index_path,
                meta_path=index_meta_path,
                embed_model=args.embed_model,
                force_rebuild=args.force_rebuild_index,
                logger=logger,
            )
            encoder = load_sentence_encoder(args.embed_model, logger)

    qwen_api_key = os.getenv("QWEN_API_KEY", "")
    if not args.dry_run and not qwen_api_key:
        raise RuntimeError(
            "QWEN_API_KEY is missing. Set env vars or put it in .env:\n"
            "QWEN_API_KEY=<your_key>\n"
            "QWEN_BASE_URL=<optional>\n"
            "QWEN_MODEL=<optional>"
        )

    client = QwenClient(
        api_key=qwen_api_key,
        base_url=qwen_base_url,
        model=qwen_model,
        dry_run=args.dry_run,
    )
    logger.info(
        "[INIT] Qwen model=%s base_url=%s dry_run=%s",
        qwen_model,
        qwen_base_url,
        args.dry_run,
    )

    baseline_rows: Optional[List[Dict[str, Any]]] = None
    oracle_rows: Optional[List[Dict[str, Any]]] = None
    retrieval_rows: Optional[List[Dict[str, Any]]] = None
    task3_rows: Optional[List[Dict[str, Any]]] = None

    if args.run in ("baseline", "both", "all"):
        baseline_rows = run_baseline(
            eval_rows=eval_rows,
            client=client,
            out_path=baseline_pred_path,
            verbose=args.verbose,
            logger=logger,
        )

    sentence_lookup: Dict[str, Dict[str, Any]] = {}
    if run_task2:
        sentence_lookup = build_sentence_lookup(corpus_rows)
        export_oracle_evidence_rows(
            eval_rows=eval_rows,
            sentence_lookup=sentence_lookup,
            out_path=oracle_evidence_path,
            oracle_max_evidence=args.oracle_max_evidence,
        )
        logger.info("[ORACLE] Oracle evidence exported: %s", oracle_evidence_path)

    if task2_do_oracle:
        oracle_rows = run_oracle(
            eval_rows=eval_rows,
            client=client,
            sentence_lookup=sentence_lookup,
            oracle_max_evidence=args.oracle_max_evidence,
            out_path=oracle_pred_path,
            verbose=args.verbose,
            logger=logger,
        )

    if task2_do_retrieval:
        if index is None or encoder is None:
            raise RuntimeError("Retrieval run requested but index/encoder not initialized")
        retrieval_rows = run_rag(
            eval_rows=eval_rows,
            client=client,
            encoder=encoder,
            index=index,
            corpus_rows=corpus_rows,
            top_k=args.top_k,
            out_path=retrieval_pred_path,
            verbose=args.verbose,
            logger=logger,
        )

    if run_task3:
        if args.task3_mode != "cot":
            raise RuntimeError(f"Unsupported task3 mode: {args.task3_mode}")
        task3_rows = run_task3_cot(
            eval_rows=eval_rows,
            client=client,
            out_path=task3_cot_pred_path,
            verbose=args.verbose,
            logger=logger,
        )

    metrics: Dict[str, Any] = {}
    hallucination: Dict[str, Any] = {}

    if baseline_rows is not None:
        metrics["baseline"] = compute_metrics(baseline_rows)
        hallucination["baseline"] = compute_hallucination_rates(baseline_rows, method="baseline")
    if oracle_rows is not None:
        metrics["oracle"] = compute_metrics(oracle_rows)
        hallucination["oracle"] = compute_hallucination_rates(oracle_rows, method="oracle")
    if retrieval_rows is not None:
        metrics["retrieval"] = compute_metrics(retrieval_rows)
        hallucination["retrieval"] = compute_hallucination_rates(
            retrieval_rows, method="retrieval"
        )
    if task3_rows is not None:
        metrics["task3_cot"] = compute_metrics(task3_rows)
        hallucination["task3_cot"] = compute_hallucination_rates(
            task3_rows, method="task3_cot"
        )
    if "baseline" in metrics:
        metrics["delta_vs_baseline"] = {}
        for mode in ("oracle", "retrieval", "task3_cot"):
            if mode not in metrics:
                continue
            metrics["delta_vs_baseline"][mode] = {
                "accuracy": metrics[mode]["accuracy"] - metrics["baseline"]["accuracy"],
                "macro_precision": metrics[mode]["macro_precision"]
                - metrics["baseline"]["macro_precision"],
                "macro_recall": metrics[mode]["macro_recall"] - metrics["baseline"]["macro_recall"],
                "macro_f1": metrics[mode]["macro_f1"] - metrics["baseline"]["macro_f1"],
            }

    consistency = check_id_consistency(
        eval_rows=eval_rows,
        baseline_rows=baseline_rows,
        oracle_rows=oracle_rows,
        retrieval_rows=retrieval_rows,
        task3_rows=task3_rows,
    )
    metrics["consistency"] = consistency
    metrics["eval_set"] = {"path": str(eval_set_path), "sha256": eval_hash, "count": len(eval_rows)}
    if corpus_path.exists():
        metrics["corpus"] = {
            "path": str(corpus_path),
            "sha256": file_sha256(corpus_path),
            "sentence_count": len(corpus_rows),
        }

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    hallucination_path.write_text(
        json.dumps(hallucination, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_comparison_report(
        report_path=compare_report_path,
        metrics=metrics,
        hallucination=hallucination,
        consistency=consistency,
        method_errors={
            "baseline": summarize_errors(baseline_rows or [], max_items=1),
            "oracle": summarize_errors(oracle_rows or [], max_items=1),
            "retrieval": summarize_errors(retrieval_rows or [], max_items=1),
            "task3_cot": summarize_errors(task3_rows or [], max_items=1),
        },
        method_rows={
            "baseline": baseline_rows or [],
            "oracle": oracle_rows or [],
            "retrieval": retrieval_rows or [],
            "task3_cot": task3_rows or [],
        },
    )

    logger.info("[EVAL] Metrics saved: %s", metrics_path)
    logger.info("[EVAL] Hallucination saved: %s", hallucination_path)
    logger.info("[EVAL] Comparison report saved: %s", compare_report_path)
    logger.info("[DONE] Finished all requested steps.")


if __name__ == "__main__":
    main()
