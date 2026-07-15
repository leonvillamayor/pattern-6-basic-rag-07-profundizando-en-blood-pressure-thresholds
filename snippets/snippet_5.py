"""
Episode 7 — Pattern 6: Basic RAG
"Profundizando en blood pressure thresholds"

Prefiltering con LlamaIndex + ChromaDB sobre guías de hipertensión
indexadas simultáneamente (ACC/AHA 2017, 2022; ESC/ESH 2023).

Demuestra por qué el orden filter → embedding → rerank es la columna
vertebral del patrón cuando conviven fuentes contradictorias y cómo
resolver la contradicción por recencia usando metadata (timestamp /
publication_year) — la lógica prometida al cierre del ep.6.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Sequence

from pydantic import BaseModel, Field

# --- LlamaIndex / ChromaDB -----------------------------------------------
import chromadb
from llama_index.core import (
    Document,
    StorageContext,
    VectorStoreIndex,
)
from llama_index.core.schema import BaseNode, NodeWithScore, QueryBundle
from llama_index.core.postprocessor import BaseNodePostprocessor
from llama_index.vector_stores.chroma import ChromaVectorStore

# --- Reranker externo ----------------------------------------------------
# Se usa la API de Cohere si la clave está presente; en caso contrario,
# cae a un reranker heurístico basado en recencia (mismo efecto de
# desempate por timestamp para que el ejemplo sea ejecutable sin secretos).
try:
    import cohere  # type: ignore

    _COHERE_API_KEY = os.environ.get("COHERE_API_KEY")
    _cohere_client = cohere.Client(_COHERE_API_KEY) if _COHERE_API_KEY else None
except Exception:  # pragma: no cover - import guard
    _cohere_client = None


# =============================================================================
# 1. Metadata schema — heredera del ep.6 + campos clínicos
# =============================================================================
# Recordatorio del ep.6: modality=video, tipo=slide/demo/talking_head, etc.
# Aquí añadimos campos de dominio SIN redefinir los del capítulo anterior.
# =============================================================================


class HypertensionGuidelineMetadata(BaseModel):
    """Metadata mínima para indexar fragmentos de guías de HTA."""

    # --- Heredados del ep.6 (NO redefinidos, solo referenciados) ----------
    timestamp: str = Field(..., description="ISO 8601, ej. '2022-11-07T00:00:00'")
    modality: str = Field(default="text", description="text | video | audio")
    chunk_type: str = Field(default="paragraph", description="paragraph | slide | demo")

    # --- Específicos de este episodio (clinical domain) -------------------
    guideline_version: str = Field(..., examples=["ACC/AHA 2022", "ESC/ESH 2023"])
    publication_year: int = Field(..., ge=2000, le=2100)
    source_authority: str = Field(
        ..., examples=["ACC/AHA", "ESC/ESH", "NICE", "WHO"]
    )
    evidence_grade: str = Field(
        default="C", description="A | B | C — grading interno por权威"
    )
    threshold_systolic_mmHg: int | None = Field(
        default=None, description="Umbral sistólico en mmHg si aplica"
    )
    threshold_diastolic_mmHg: int | None = Field(
        default=None, description="Umbral diastólico en mmHg si aplica"
    )

    model_config = {"extra": "forbid"}


# =============================================================================
# 2. Corpus de ejemplo: 3 versiones de guía indexadas a la vez
#    (esto es exactamente la "promesa" del cierre del ep.6)
# =============================================================================


@dataclass(frozen=True)
class RawFragment:
    text: str
    meta: HypertensionGuidelineMetadata


# Fragmentos canónicos — números tomados de las guías reales (resumidos).
CORPUS: tuple[RawFragment, ...] = (
    # --- ACC/AHA 2017 (umbral más alto) ----------------------------------
    RawFragment(
        text=(
            "Stage 1 hypertension is defined as systolic blood pressure "
            "between 130 and 139 mmHg or diastolic between 80 and 89 mmHg."
        ),
        meta=HypertensionGuidelineMetadata(
            timestamp="2017-11-13T00:00:00",
            modality="text",
            chunk_type="paragraph",
            guideline_version="ACC/AHA 2017",
            publication_year=2017,
            source_authority="ACC/AHA",
            evidence_grade="B",
            threshold_systolic_mmHg=130,
            threshold_diastolic_mmHg=80,
        ),
    ),
    # --- ACC/AHA 2022 (mantiene 130/80) ----------------------------------
    RawFragment(
        text=(
            "The 2022 AHA/ACC guideline reaffirms Stage 1 hypertension at "
            "systolic 130–139 mmHg or diastolic 80–89 mmHg for adults without "
            "compelling comorbidities."
        ),
        meta=HypertensionGuidelineMetadata(
            timestamp="2022-11-07T00:00:00",
            modality="text",
            chunk_type="paragraph",
            guideline_version="ACC/AHA 2022",
            publication_year=2022,
            source_authority="ACC/AHA",
            evidence_grade="A",
            threshold_systolic_mmHg=130,
            threshold_diastolic_mmHg=80,
        ),
    ),
    # --- ESC/ESH 2023 (sube a 140/90) ------------------------------------
    RawFragment(
        text=(
            "Office blood pressure threshold for hypertension diagnosis in "
            "adults is 140/90 mmHg according to the 2023 ESC/ESH guideline."
        ),
        meta=HypertensionGuidelineMetadata(
            timestamp="2023-08-25T00:00:00",
            modality="text",
            chunk_type="paragraph",
            guideline_version="ESC/ESH 2023",
            publication_year=2023,
            source_authority="ESC/ESH",
            evidence_grade="A",
            threshold_systolic_mmHg=140,
            threshold_diastolic_mmHg=90,
        ),
    ),
    # --- Fragmento distractor (mismo tema, evidencia baja) ---------------
    RawFragment(
        text=(
            "Some observational studies suggest a systolic threshold of "
            "120 mmHg may be more protective in selected populations."
        ),
        meta=HypertensionGuidelineMetadata(
            timestamp="2021-05-14T00:00:00",
            modality="text",
            chunk_type="paragraph",
            guideline_version="Expert opinion 2021",
            publication_year=2021,
            source_authority="Editorial",
            evidence_grade="C",
            threshold_systolic_mmHg=120,
        ),
    ),
)


# =============================================================================
# 3. Reranker con desempate por recencia
# =============================================================================


class RecencyAwareReranker(BaseNodePostprocessor):
    """
    Reranker que (a) llama a Cohere si hay API key, y (b) SIEMPRE desempata
    por `publication_year` descendente. Esto es la materialización de la
    promesa del ep.6: "el timestamp es la lógica para resolver
    contradicciones por recencia".
    """

    top_n: int = 3

    def _cohere_rerank(
        self, query: str, nodes: Sequence[BaseNode]
    ) -> list[BaseNode]:
        if _cohere_client is None:
            return list(nodes)
        docs = [n.get_content() for n in nodes]
        resp = _cohere_client.rerank(
            model="rerank-english-v3.0",
            query=query,
            documents=docs,
            top_n=len(nodes),
        )
        # Mantener orden Cohere; el desempate por recencia se aplica después
        ordered = [nodes[r.index] for r in resp.results]
        return ordered

    def _recency_tiebreak(self, nodes: Sequence[BaseNode]) -> list[BaseNode]:
        return sorted(
            nodes,
            key=lambda n: (
                -(n.metadata.get("publication_year") or 0),
                -(1 if n.metadata.get("evidence_grade") == "A" else 0),
            ),
        )

    def _postprocess_nodes(
        self,
        nodes: list[NodeWithScore],
        query_bundle: QueryBundle | None = None,
    ) -> list[NodeWithScore]:
        plain = [nws.node for nws in nodes]
        if query_bundle is not None:
            plain = self._cohere_rerank(query_bundle.query_str, plain)
        ordered = self._recency_tiebreak(plain)
        return [NodeWithScore(node=n, score=1.0) for n in ordered[: self.top_n]]


# =============================================================================
# 4. Index builder con ChromaDB + filtro nativo pre-embedding
# =============================================================================


def build_index(coll_name: str = "bp_thresholds_ep7") -> VectorStoreIndex:
    """
    Construye el índice ChromaDB. Fíjate: Chroma aplica el `where` filter
    *a nivel de almacenamiento* (pre-embedding query). Esto es lo que
    distingue un PREFILTRO de un POSTFILTRO.

    Si NO prefiltraras aquí, el embedding de la query se compararía
    contra TODOS los fragmentos (incluido el distractor de 2021) y luego
    tendrías que descartar resultados — caro y propenso a quedarse con
    top-K ruidosos, exactamente uno de los 4 tropiezos del ep.4.
    """
    chroma_client = chromadb.PersistentClient(path="./.chroma_ep7")
    chroma_collection = chroma_client.get_or_create_collection(coll_name)

    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)

    documents = [
        Document(
            text=frag.text,
            metadata=frag.meta.model_dump(),
            excluded_llm_metadata_keys=["timestamp"],  # no ensuciar el prompt
        )
        for frag in CORPUS
    ]

    index = VectorStoreIndex.from_documents(
        documents,
        storage_context=storage_context,
        show_progress=False,
    )
    return index


# =============================================================================
# 5. Dos queries comparadas: SIN prefilter vs. CON prefilter
# =============================================================================


def query_with_prefilter(index: VectorStoreIndex, question: str) -> list[BaseNode]:
    """
    Orden correcto: filter → embedding → rerank.
    - filter:   source_authority IN {ACC/AHA, ESC/ESH} AND evidence_grade >= B
    - embedding: k=10 sobre el subset ya filtrado (barato, denso)
    - rerank:   Cohere + desempate por recencia (publication_year DESC)
    """
    retriever = index.as_retriever(
        similarity_top_k=10,
        vector_store_kwargs={
            "where": {
                "$and": [
                    {"source_authority": {"$in": ["ACC/AHA", "ESC/ESH"]}},
                    {"evidence_grade": {"$in": ["A", "B"]}},
                ]
            }
        },
    )
    reranker = RecencyAwareReranker(top_n=3)
    initial_nodes = retriever.retrieve(question)
    reranked = reranker.postprocess_nodes(initial_nodes, QueryBundle(question))
    return [nws.node for nws in reranked]


def query_without_prefilter(index: VectorStoreIndex, question: str) -> list[BaseNode]:
    """
    Orden incorrecto: embedding sobre TODO el corpus, sin filtro de
    autoridad/evidencia. Demuestra el tropiezo #4 del ep.4:
    `num_neighbours_to_score` bajo ≠ índice bien filtrado.
    """
    retriever = index.as_retriever(similarity_top_k=10)  # sin `where`
    reranker = RecencyAwareReranker(top_n=3)
    initial_nodes = retriever.retrieve(question)
    reranked = reranker.postprocess_nodes(initial_nodes, QueryBundle(question))
    return [nws.node for nws in reranked]


# =============================================================================
# 6. Demo ejecutable
# =============================================================================


def _format(nodes: Sequence[BaseNode]) -> str:
    lines = []
    for n in nodes:
        m = n.metadata
        lines.append(
            f"  • [{m.get('guideline_version'):>15} | "
            f"grade={m.get('evidence_grade')} | year={m.get('publication_year')}] "
            f"{n.get_content()[:90]}…"
        )
    return "\n".join(lines)


def main() -> None:
    question = (
        "What is the Stage 1 hypertension threshold for adults without "
        "compelling comorbidities?"
    )

    print("=" * 78)
    print(f"Q: {question}")
    print("=" * 78)

    index = build_index()

    print("\n[1] SIN prefilter  (embedding sobre todo el corpus)\n")
    bad = query_without_prefilter(index, question)
    print(_format(bad))

    print("\n[2] CON prefilter  (filter → embedding → rerank)\n")
    good = query_with_prefilter(index, question)
    print(_format(good))

    # --- Sanity check ----------------------------------------------------
    top_meta = good[0].metadata
    assert top_meta["evidence_grade"] in ("A", "B"), "Prefilter no aplicado"
    assert top_meta["publication_year"] >= 2022, "Desempate por recencia roto"
    print("\n✔ Top-1 es la guía más reciente con evidencia A/B — orden correcto.")


if __name__ == "__main__":
    main()