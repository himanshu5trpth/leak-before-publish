"""Bounded pure-Python TF-IDF cosine + MinHash LSH near-duplicate detector."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from typing import Any

from .models import (
    STATUS_FAIL,
    STATUS_NOT_RUN,
    STATUS_PASS,
    STATUS_UNKNOWN,
    CheckRecord,
    Finding,
)
from .tabular_loader import TabularDataset, redact_value

_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_WS_RE = re.compile(r"\s+")

_NUM_HASHES = 64
_BANDS = 16
_ROWS_PER_BAND = _NUM_HASHES // _BANDS
_MOD_PRIME = (1 << 61) - 1

# Deterministic odd multipliers and offsets for 64 MinHash permutations
_HASH_PARAMS = [
    ((i * 2654435761 + 1013904223) % (_MOD_PRIME - 1) + 1, (i * 1597334677 + 3812015801) % _MOD_PRIME)
    for i in range(_NUM_HASHES)
]


def _normalize_text(text: str) -> str:
    lowered = text.lower()
    cleaned = _NON_ALNUM_RE.sub(" ", lowered)
    return _WS_RE.sub(" ", cleaned).strip()


def _extract_shingles(text: str, *, max_shingles: int = 512) -> list[str]:
    norm = _normalize_text(text)
    if not norm:
        return []
    words = norm.split()
    shingles: list[str] = []
    seen: set[str] = set()

    # Word unigrams and bigrams
    for w in words:
        tok = f"w:{w}"
        if tok not in seen:
            seen.add(tok)
            shingles.append(tok)
    for i in range(len(words) - 1):
        tok = f"bg:{words[i]}_{words[i + 1]}"
        if tok not in seen:
            seen.add(tok)
            shingles.append(tok)

    # Character 4-grams (captures punctuation edits, typos, and slight jitter)
    compact = norm.replace(" ", "_")
    if len(compact) >= 4:
        for i in range(len(compact) - 3):
            tok = f"c4:{compact[i : i + 4]}"
            if tok not in seen:
                seen.add(tok)
                shingles.append(tok)
            if len(shingles) >= max_shingles:
                break
    return shingles[:max_shingles]


def _shingle_int(tok: str) -> int:
    digest = hashlib.blake2b(tok.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def _minhash_signature(shingle_ids: list[int]) -> list[int]:
    if not shingle_ids:
        return [0] * _NUM_HASHES
    sig = [_MOD_PRIME] * _NUM_HASHES
    for x in shingle_ids:
        for idx, (a, b) in enumerate(_HASH_PARAMS):
            hv = (a * x + b) % _MOD_PRIME
            if hv < sig[idx]:
                sig[idx] = hv
    return sig


def _tfidf_vector(shingles: list[str], idf: dict[str, float]) -> dict[str, float]:
    counts = Counter(shingles)
    vec: dict[str, float] = {}
    norm_sq = 0.0
    for tok, tf in counts.items():
        w = (1.0 + math.log(tf)) * idf.get(tok, 1.0)
        vec[tok] = w
        norm_sq += w * w
    if norm_sq <= 0.0:
        return {}
    inv_norm = 1.0 / math.sqrt(norm_sq)
    for tok in vec:
        vec[tok] *= inv_norm
    return vec


def _cosine(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    return sum(val * vec_b[k] for k, val in vec_a.items() if k in vec_b)


def run_near_duplicate_check(
    datasets: dict[str, TabularDataset],
    *,
    text_col: str | None = None,
    sim_threshold: float = 0.85,
    redact: bool = True,
    max_candidates_per_row: int = 40,
) -> tuple[CheckRecord, list[Finding], list[dict[str, Any]]]:
    """Detect paraphrased text or slightly jittered rows across splits."""
    split_names = [s for s in ("train", "val", "test") if s in datasets]
    if len(split_names) < 2:
        return (
            CheckRecord(
                check_id="near_duplicate",
                name="Near-Duplicate Text / Row Similarity",
                status=STATUS_NOT_RUN,
                summary="Requires at least two splits to compare.",
            ),
            [],
            [],
        )

    if not text_col:
        return (
            CheckRecord(
                check_id="near_duplicate",
                name="Near-Duplicate Text / Row Similarity",
                status=STATUS_NOT_RUN,
                summary="Skipped: pass --text-col to run TF-IDF + MinHash near-duplicate checks.",
            ),
            [],
            [],
        )

    missing = [s for s in split_names if text_col not in datasets[s].columns]
    if missing:
        finding = Finding(
            rule_id="LEAK-NEARDUP-000",
            category="NEAR_DUPLICATE",
            status=STATUS_UNKNOWN,
            severity="medium",
            title=f"Configured --text-col '{text_col}' missing from split(s)",
            message=f"Cannot run near-duplicate similarity because '{text_col}' is missing in: {', '.join(missing)}.",
            splits=missing,
            remediation=f"Verify column name '{text_col}' across all splits.",
            quip="Your text column disappeared before evaluation.",
            fingerprint=f"missing-text-col:{text_col}",
        )
        return (
            CheckRecord(
                check_id="near_duplicate",
                name="Near-Duplicate Text / Row Similarity",
                status=STATUS_UNKNOWN,
                summary=f"Column '{text_col}' missing in: {', '.join(missing)}.",
            ),
            [finding],
            [],
        )

    # Extract shingles per row
    docs: list[tuple[str, int, str, list[str], list[int]]] = []
    df_counts: Counter[str] = Counter()
    for sname in split_names:
        for r_idx, row in enumerate(datasets[sname].rows, start=1):
            raw_text = row.get(text_col, "")
            shingles = _extract_shingles(raw_text)
            if not shingles:
                continue
            for tok in shingles:
                df_counts[tok] += 1
            sids = [_shingle_int(tok) for tok in shingles]
            sig = _minhash_signature(sids)
            docs.append((sname, r_idx, raw_text, shingles, sig))

    if not docs:
        return (
            CheckRecord(
                check_id="near_duplicate",
                name="Near-Duplicate Text / Row Similarity",
                status=STATUS_UNKNOWN,
                summary=f"Column '{text_col}' had no non-empty tokens across splits.",
            ),
            [],
            [],
        )

    n_docs = len(docs)
    idf = {tok: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0 for tok, df in df_counts.items()}
    vectors = [_tfidf_vector(sh, idf) for _, _, _, sh, _ in docs]

    # Build MinHash LSH buckets + inverted token index for short texts so small cohorts have zero LSH misses
    band_buckets: list[dict[tuple[int, ...], list[int]]] = [defaultdict(list) for _ in range(_BANDS)]
    small_corpus = n_docs <= 400
    token_index: dict[str, list[int]] = defaultdict(list)

    for doc_idx, (sname, _, _, shingles, sig) in enumerate(docs):
        for b in range(_BANDS):
            start = b * _ROWS_PER_BAND
            band_key = tuple(sig[start : start + _ROWS_PER_BAND])
            band_buckets[b][band_key].append(doc_idx)
        if small_corpus:
            for tok in shingles[:32]:
                token_index[tok].append(doc_idx)

    seen_pairs: set[tuple[int, int]] = set()
    matches: list[dict[str, Any]] = []
    edge_counts: dict[tuple[str, str], int] = defaultdict(int)

    for idx_a, (s_a, r_a, text_a, sh_a, sig_a) in enumerate(docs):
        cand_counts: Counter[int] = Counter()
        for b in range(_BANDS):
            start = b * _ROWS_PER_BAND
            band_key = tuple(sig_a[start : start + _ROWS_PER_BAND])
            for cand_idx in band_buckets[b][band_key]:
                if cand_idx > idx_a and docs[cand_idx][0] != s_a:
                    cand_counts[cand_idx] += 1

        if small_corpus:
            for tok in sh_a[:32]:
                for cand_idx in token_index[tok]:
                    if cand_idx > idx_a and docs[cand_idx][0] != s_a:
                        cand_counts[cand_idx] += 1

        for idx_b, _ in cand_counts.most_common(max_candidates_per_row):
            pair_key = (idx_a, idx_b)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            sim = _cosine(vectors[idx_a], vectors[idx_b])
            if sim >= sim_threshold:
                s_b, r_b, text_b, _, _ = docs[idx_b]
                # Skip strictly identical text if exact match? Keep all >= threshold, note exact vs near
                norm_same = _normalize_text(text_a) == _normalize_text(text_b)
                edge_key = tuple(sorted((s_a, s_b)))
                edge_counts[edge_key] += 1
                matches.append(
                    {
                        "split_a": s_a,
                        "row_a": r_a,
                        "split_b": s_b,
                        "row_b": r_b,
                        "similarity": round(sim, 4),
                        "match_type": "exact_normalized_text" if norm_same else "near_duplicate_text",
                        "text_a": redact_value(text_a, kind="text", redact=redact),
                        "text_b": redact_value(text_b, kind="text", redact=redact),
                    }
                )

    matches.sort(key=lambda m: (-m["similarity"], m["split_a"], m["row_a"]))
    edges = [
        {
            "source": s_a,
            "target": s_b,
            "kind": "near_duplicate",
            "count": cnt,
            "status": STATUS_FAIL,
        }
        for (s_a, s_b), cnt in sorted(edge_counts.items())
    ]

    if matches:
        finding = Finding(
            rule_id="LEAK-NEARDUP-001",
            category="NEAR_DUPLICATE",
            status=STATUS_FAIL,
            severity="high",
            title=f"Near-duplicate '{text_col}' entries across splits ({len(matches)} pair(s) >= {sim_threshold:.2f})",
            message=(
                f"Detected {len(matches)} cross-split text pair(s) in '{text_col}' with TF-IDF n-gram "
                f"cosine similarity >= {sim_threshold:.2f}. Paraphrased or copy-edited notes leak target signal."
            ),
            splits=split_names,
            evidence=matches[:10],
            remediation="Cluster near-duplicate text records before splitting and assign each cluster to one split.",
            quip="Changing 'patient reports chest pain' to 'pt reports chest pain' does not fool n-gram cosine.",
            fingerprint=f"near-dup:{text_col}:{len(matches)}",
        )
        check = CheckRecord(
            check_id="near_duplicate",
            name="Near-Duplicate Text / Row Similarity",
            status=STATUS_FAIL,
            summary=f"{len(matches)} cross-split pair(s) exceeded similarity threshold {sim_threshold:.2f}.",
            details={"pair_count": len(matches), "threshold": sim_threshold},
        )
        return check, [finding], edges

    return (
        CheckRecord(
            check_id="near_duplicate",
            name="Near-Duplicate Text / Row Similarity",
            status=STATUS_PASS,
            summary=f"No detected overlap under configured checks ('{text_col}', threshold={sim_threshold:.2f}).",
            details={"documents_checked": n_docs, "threshold": sim_threshold},
        ),
        [],
        [],
    )
