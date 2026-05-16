"""
Retrieval module – builds and queries a ChromaDB vector store.
Embedding model: all-MiniLM-L6-v2  (local, CPU, no GPU needed)

The vector store holds text descriptions of known X-ray cases
(either ground-truth reports or Llama 4 Scout descriptions of the images).
At query time, the uploaded X-ray is described by Llama 4 Scout,
embedded, and the top-k nearest cases are returned.
"""

import os
import json
from pathlib import Path
from typing import Optional

import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# ── Config ───────────────────────────────────────────────────────────────────
DB_PATH        = Path(__file__).parent.parent.parent / "data" / "chroma_db"
COLLECTION_NAME = "chest_xray_cases"
EMBED_MODEL     = "all-MiniLM-L6-v2"
SAMPLE_DATA_DIR = Path(__file__).parent.parent.parent / "data" / "samples"
QA_DATA_PATH    = Path(__file__).parent.parent.parent / "data" / "qa_dataset" / "qa_dataset.json"


class VectorStore:
    """ChromaDB vector store backed by sentence-transformer embeddings."""

    def __init__(self):
        DB_PATH.mkdir(parents=True, exist_ok=True)
        self._embedder = SentenceTransformer(EMBED_MODEL)
        self._client   = chromadb.PersistentClient(
            path=str(DB_PATH),
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Indexing ─────────────────────────────────────────────────────────────

    def add_cases(self, cases: list[dict]) -> int:
        """
        Add a list of cases to the vector store.

        Each case dict:
            {
                "id":        str,   # unique identifier
                "report":    str,   # ground-truth or generated report
                "findings":  str,   # text for embedding (report or description)
                "metadata":  dict,  # any extra fields (source, split, …)
            }
        """
        if not cases:
            return 0

        texts   = [c["findings"] for c in cases]
        embeds  = self._embedder.encode(texts, show_progress_bar=True).tolist()
        ids     = [c["id"] for c in cases]
        docs    = [c["report"] for c in cases]
        metas   = [c.get("metadata", {}) for c in cases]

        # Upsert in batches of 100
        batch = 100
        for i in range(0, len(ids), batch):
            self._collection.upsert(
                ids=ids[i:i+batch],
                embeddings=embeds[i:i+batch],
                documents=docs[i:i+batch],
                metadatas=metas[i:i+batch],
            )
        return len(ids)

    def count(self) -> int:
        return self._collection.count()

    def reset(self):
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    # ── Querying ─────────────────────────────────────────────────────────────

    def query(self, text: str, n_results: int = 3) -> list[dict]:
        """
        Query the vector store with a text description.
        Returns a list of dicts with 'report', 'score', 'metadata'.
        """
        if self._collection.count() == 0:
            return []

        embedding = self._embedder.encode([text]).tolist()
        results   = self._collection.query(
            query_embeddings=embedding,
            n_results=min(n_results, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )

        out = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            out.append({
                "report":   doc,
                "metadata": meta,
                "score":    round(1 - dist, 4),   # cosine similarity
            })
        return out

    # ── Sample data loader ───────────────────────────────────────────────────

    def load_sample_cases(self) -> list[dict]:
        """
        Load sample cases from data/samples/*.json or a bundled fallback.
        """
        cases = []

        # Try user-provided JSON files in data/samples/
        for p in sorted(SAMPLE_DATA_DIR.glob("*.json")):
            with open(p) as f:
                data = json.load(f)
            if isinstance(data, list):
                cases.extend(data)
            elif isinstance(data, dict):
                cases.append(data)

        # Fallback: built-in synthetic cases so the demo always works
        if not cases:
            cases = _FALLBACK_CASES

        return cases


# ── Built-in fallback cases (used when no dataset is provided) ───────────────
_FALLBACK_CASES = [
    {
        "id": "case_001",
        "findings": (
            "bilateral lower lobe consolidation, air bronchograms present, "
            "no pleural effusion, normal cardiac silhouette, no pneumothorax"
        ),
        "report": (
            "## CLINICAL REPORT\n\n"
            "**FINDINGS:**\n"
            "- **Lungs:** Bilateral lower lobe consolidation with air bronchograms. "
            "No pleural effusion identified.\n"
            "- **Heart:** Normal cardiothoracic ratio.\n"
            "- **Pleura:** No pneumothorax.\n\n"
            "**IMPRESSION:**\n"
            "1. Bilateral pneumonia — lower lobe predominant.\n"
            "2. No complications identified.\n\n"
            "**RECOMMENDATIONS:** Clinical correlation; sputum culture; follow-up CXR in 4–6 weeks."
        ),
        "metadata": {"diagnosis": "pneumonia", "source": "fallback"},
    },
    {
        "id": "case_002",
        "findings": (
            "enlarged cardiac silhouette, cardiothoracic ratio > 0.55, "
            "bilateral pulmonary vascular congestion, Kerley B lines, "
            "small bilateral pleural effusions"
        ),
        "report": (
            "## CLINICAL REPORT\n\n"
            "**FINDINGS:**\n"
            "- **Lungs:** Bilateral pulmonary vascular congestion. "
            "Kerley B lines noted at lung bases.\n"
            "- **Heart:** Cardiomegaly — CTR > 0.55.\n"
            "- **Pleura:** Small bilateral pleural effusions.\n\n"
            "**IMPRESSION:**\n"
            "1. Cardiomegaly with pulmonary venous hypertension.\n"
            "2. Findings consistent with congestive heart failure (CHF).\n\n"
            "**RECOMMENDATIONS:** Echocardiogram; cardiology referral; BNP levels."
        ),
        "metadata": {"diagnosis": "CHF", "source": "fallback"},
    },
    {
        "id": "case_003",
        "findings": (
            "right-sided pleural effusion, blunting of right costophrenic angle, "
            "left lung clear, no consolidation, normal heart size"
        ),
        "report": (
            "## CLINICAL REPORT\n\n"
            "**FINDINGS:**\n"
            "- **Lungs:** Right-sided pleural effusion with blunting of the right costophrenic angle. "
            "Left lung field clear.\n"
            "- **Heart:** Normal cardiac silhouette.\n\n"
            "**IMPRESSION:**\n"
            "1. Moderate right pleural effusion.\n"
            "2. No consolidation or pneumothorax.\n\n"
            "**RECOMMENDATIONS:** Thoracentesis if symptomatic; thoracic ultrasound for guidance."
        ),
        "metadata": {"diagnosis": "pleural_effusion", "source": "fallback"},
    },
    {
        "id": "case_004",
        "findings": (
            "clear lung fields, normal cardiac silhouette, no pleural effusion, "
            "no consolidation, no pneumothorax, normal mediastinum"
        ),
        "report": (
            "## CLINICAL REPORT\n\n"
            "**FINDINGS:**\n"
            "- **Lungs:** Clear bilaterally. No consolidation or nodules.\n"
            "- **Heart:** Normal size. CTR < 0.5.\n"
            "- **Pleura:** No effusion or pneumothorax.\n"
            "- **Mediastinum:** Midline, not widened.\n\n"
            "**IMPRESSION:**\n"
            "1. No acute cardiopulmonary abnormality.\n"
            "2. Normal chest radiograph.\n\n"
            "**RECOMMENDATIONS:** Routine follow-up as clinically indicated."
        ),
        "metadata": {"diagnosis": "normal", "source": "fallback"},
    },
    {
        "id": "case_005",
        "findings": (
            "right upper lobe mass 3cm, spiculated margins, no mediastinal widening, "
            "no pleural effusion, right hilar lymphadenopathy"
        ),
        "report": (
            "## CLINICAL REPORT\n\n"
            "**FINDINGS:**\n"
            "- **Lungs:** 3 cm spiculated mass in the right upper lobe. "
            "Right hilar lymphadenopathy.\n"
            "- **Heart:** Normal.\n"
            "- **Mediastinum:** No widening.\n"
            "- **Pleura:** No effusion.\n\n"
            "**IMPRESSION:**\n"
            "1. Right upper lobe spiculated mass — highly suspicious for primary lung malignancy.\n"
            "2. Right hilar lymphadenopathy — possible nodal metastasis.\n\n"
            "**RECOMMENDATIONS:** Urgent CT chest with contrast; PET scan; pulmonology/oncology referral."
        ),
        "metadata": {"diagnosis": "lung_mass", "source": "fallback"},
    },
    {
        "id": "case_006",
        "findings": (
            "left pneumothorax, trachea deviated to right, hyperinflated left hemithorax, "
            "absent lung markings left side, tension pneumothorax"
        ),
        "report": (
            "## CLINICAL REPORT\n\n"
            "**FINDINGS:**\n"
            "- **Lungs:** ⚠️ CRITICAL — Absent lung markings on the left side. "
            "Hyperinflated left hemithorax. Tracheal deviation to the right.\n"
            "- **Pleura:** Large left pneumothorax.\n\n"
            "**IMPRESSION:**\n"
            "1. ⚠️ TENSION PNEUMOTHORAX — MEDICAL EMERGENCY.\n\n"
            "**RECOMMENDATIONS:** Immediate needle decompression; chest tube insertion; "
            "emergency surgical consult."
        ),
        "metadata": {"diagnosis": "tension_pneumothorax", "source": "fallback"},
    },
    {
        "id": "case_007",
        "findings": (
            "diffuse bilateral ground glass opacities, interstitial infiltrates, "
            "bilateral peripheral consolidation, no pleural effusion, COVID pattern"
        ),
        "report": (
            "## CLINICAL REPORT\n\n"
            "**FINDINGS:**\n"
            "- **Lungs:** Diffuse bilateral ground-glass opacities with peripheral predominance. "
            "Bilateral interstitial infiltrates.\n"
            "- **Pleura:** No significant effusion.\n\n"
            "**IMPRESSION:**\n"
            "1. Bilateral ground-glass opacities with peripheral distribution — "
            "pattern consistent with viral pneumonitis (COVID-19 or other atypical pneumonia).\n\n"
            "**RECOMMENDATIONS:** RT-PCR testing; oxygen saturation monitoring; "
            "chest CT for better characterization."
        ),
        "metadata": {"diagnosis": "viral_pneumonitis", "source": "fallback"},
    },
    {
        "id": "case_008",
        "findings": (
            "hyperinflated lungs, flattened hemidiaphragms, increased AP diameter, "
            "barrel chest, no consolidation, no effusion, emphysema"
        ),
        "report": (
            "## CLINICAL REPORT\n\n"
            "**FINDINGS:**\n"
            "- **Lungs:** Hyperinflated lung fields bilaterally. Flattened hemidiaphragms. "
            "Increased AP diameter consistent with barrel chest.\n"
            "- **Heart:** Relatively small appearing due to hyperinflation.\n"
            "- **Pleura:** No effusion or pneumothorax.\n\n"
            "**IMPRESSION:**\n"
            "1. Radiographic features of emphysema / COPD.\n\n"
            "**RECOMMENDATIONS:** PFTs; pulmonology follow-up; smoking cessation counseling."
        ),
        "metadata": {"diagnosis": "COPD_emphysema", "source": "fallback"},
    },
]
