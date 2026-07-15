"""
Blood Pressure Thresholds — Metadata as the backbone of recency-aware RAG.

We close episode 7 by materializing the "recency clock" that episode 6
promised: similarity alone cannot break ties between contradictory guidelines
(JNC-8, ACC/AHA 2017, ESC/ESH 2024). The tiebreaker lives in chunk_metadata.

Requires: Python 3.10+, numpy. No external RAG deps — we rebuild the tiny
ANN step inline so the weighting math is fully visible.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

import numpy as np


# ---------- 1. Corpus: three guideline versions, one clinical question ----------
@dataclass(frozen=True)
class ChunkMetadata:
    """Metadata pegada al chunk (ep.6: 'vive pegada al chunk')."""
    source: str            # p.ej. "JNC-8", "ACC/AHA 2017", "ESC/ESH 2024"
    issued_at: datetime    # fecha de publicación → reloj de recencia
    authority: float       # 0.0-1.0; guía de sociedad médica vs. preprint
    modality: str = "text" # herencia del ep.6 (keyframe sampling)
    chunk_id: str = ""


@dataclass
class Chunk:
    text: str
    embedding: np.ndarray
    meta: ChunkMetadata


@dataclass(frozen=True)
class HypertensionGuide:
    systolic_threshold: int
    diastolic_threshold: int
    age_group: str
    notes: str


CORPUS: list[tuple[HypertensionGuide, ChunkMetadata]] = [
    # JNC-8 (2013): umbral más permisivo
    (HypertensionGuide(140, 90, "≥60 años", "Umbral clásico JNC-8"),
     ChunkMetadata("JNC-8", datetime(2013, 12, 18), authority=0.85,
                   chunk_id="jnc8-001")),
    # ACC/AHA 2017: bajó el umbral a 130/80
    (HypertensionGuide(130, 80, "≥18 años", "Guideline ACC/AHA 2017"),
     ChunkMetadata("ACC/AHA 2017", datetime(2017, 11, 13), authority=0.95,
                   chunk_id="aha-2017-014")),
    # ESC/ESH 2024: matiza por edad pero mantiene 140/90 como diagnóstico
    (HypertensionGuide(140, 90, "≥18 años", "ESC/ESH 2024 mantiene diagnóstico en 140/90"),
     ChunkMetadata("ESC/ESH 2024", datetime(2024, 8, 30), authority=0.97,
                   chunk_id="esc-2024-007")),
]


# ---------- 2. Embeddings (hash-based toy, deterministic & unit-norm) ----------
def _hash_embed(text: str, dim: int = 64) -> np.ndarray:
    """Embedding determinista para el ejemplo (sin descargar modelos)."""
    rng = np.random.default_rng(abs(hash(text)) % (2**32))
    v = rng.standard_normal(dim)
    return v / np.linalg.norm(v)


def build_corpus() -> list[Chunk]:
    return [
        Chunk(text=guide.notes,
              embedding=_hash_embed(f"{guide.systolic_threshold}/{guide.diastolic_threshold} {guide.age_group} {guide.notes}"),
              meta=meta)
        for guide, meta in CORPUS
    ]


# ---------- 3. Recency clock: convierte "issued_at" en peso ----------
REFERENCE_DATE = datetime(2025, 6, 1)  # "hoy" del curso
RECENCY_HALF_LIFE_DAYS = 365 * 4       # ≈ 4 años, vida media del conocimiento


def recency_weight(issued_at: datetime, ref: datetime = REFERENCE_DATE,
                   half_life_days: int = RECENCY_HALF_LIFE_DAYS) -> float:
    """Decaimiento exponencial: w = 0.5 ** (Δdías / vida_media)."""
    delta_days = max((ref - issued_at).days, 0)
    return 0.5 ** (delta_days / half_life_days)


# ---------- 4. El score correcto: similitud + recencia · autoridad ----------
WEIGHT_RECENCY = 0.6   # peso del reloj de recencia
WEIGHT_SIMILARITY = 0.4


def score_chunk(query_emb: np.ndarray, chunk: Chunk) -> float:
    sim = float(np.dot(query_emb, chunk.embedding))  # coseno (vectores normalizados)
    rec = recency_weight(chunk.meta.issued_at)
    return (WEIGHT_SIMILARITY * sim
            + WEIGHT_RECENCY  * rec * chunk.meta.authority)


def retrieve(query: str, chunks: Iterable[Chunk], k: int = 3) -> list[tuple[Chunk, float]]:
    q_emb = _hash_embed(query)
    ranked = sorted(((c, score_chunk(q_emb, c)) for c in chunks),
                    key=lambda x: x[1], reverse=True)
    return ranked[:k]


# ---------- 5. Demo: misma pregunta → 3 versiones, RAG decide por recencia+autoridad ----------
def main() -> None:
    chunks = build_corpus()
    query = "¿Cuál es el umbral de presión arterial para diagnosticar hipertensión?"

    print(f"Q: {query}\n")
    print(f"{'rank':<4} {'score':>6}  {'sim':>5}  {'rec':>5}  {'src':<14}  {'issued':<10}  text")
    print("-" * 95)
    for rank, (chunk, score) in enumerate(retrieve(query, chunks), start=1):
        sim = float(np.dot(_hash_embed(query), chunk.embedding))
        rec = recency_weight(chunk.meta.issued_at)
        print(f"{rank:<4} {score:6.3f}  {sim:5.3f}  {rec:5.3f}  "
              f"{chunk.meta.source:<14}  {chunk.meta.issued_at:%Y-%m}  {chunk.text}")

    winner = retrieve(query, chunks, k=1)[0][0]
    print(f"\n→ El RAG elige: {winner.meta.source} "
          f"(autoridad={winner.meta.authority:.2f}, "
          f"publicado {winner.meta.issued_at:%Y-%m-%d})")


if __name__ == "__main__":
    main()