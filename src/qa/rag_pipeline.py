"""
Mode B – RAG-based Clinical QA Pipeline

Steps:
1. Describe the uploaded X-ray with Llama 4 Scout (image → text)
2. Embed that description with sentence-transformers
3. Retrieve top-k similar cases from ChromaDB
4. Build a grounded prompt and call Llama 3.3 70B for the final answer
"""

from PIL import Image
from src.models.groq_client import chat_text
from src.retrieval.vector_store import VectorStore
from src.report_generation.generator import ReportGenerator

# ── Prompts ──────────────────────────────────────────────────────────────────

QA_SYSTEM = """You are a senior radiologist and clinical AI assistant.
You answer clinical questions about chest X-rays based on:
  1. The current X-ray's visual description
  2. Retrieved similar cases from a knowledge base

Always ground your answer in the provided evidence.
Cite which retrieved case(s) support your answer.
Be concise, precise, and use clinical terminology."""

QA_PROMPT_TEMPLATE = """## Current X-Ray Description
{description}

## Retrieved Similar Cases
{context}

## Clinical Question
{question}

## Instructions
Answer the clinical question based on the X-ray description and retrieved cases.
- Start with a direct answer (YES/NO/UNCERTAIN when applicable)
- Explain your reasoning using findings from the description
- Reference relevant retrieved cases by number (Case 1, Case 2, …)
- Note any limitations or uncertainty
- End with a clinical recommendation if appropriate"""


class RAGPipeline:
    """Full RAG pipeline for chest X-ray QA."""

    def __init__(self):
        self._store      = VectorStore()
        self._report_gen = ReportGenerator()

    # ── Index management ─────────────────────────────────────────────────────

    def build_index(self) -> str:
        """Load sample cases and index them."""
        cases = self._store.load_sample_cases()
        self._store.reset()
        n = self._store.add_cases(cases)
        return f"✅ Knowledge base built: {n} cases indexed."

    def index_status(self) -> str:
        n = self._store.count()
        return f"{n} cases in knowledge base."

    # ── QA ───────────────────────────────────────────────────────────────────

    def answer(
        self,
        image: Image.Image,
        question: str,
        n_results: int = 3,
    ) -> dict:
        """
        Full RAG pipeline.

        Returns:
            {
                "answer":                str,
                "retrieved_context_md":  str,   # Markdown for display
                "confidence":            str,
                "description":           str,   # image description used for retrieval
                "retrieved_cases":       list,
            }
        """
        # Step 1: auto-build index if empty
        if self._store.count() == 0:
            self.build_index()

        # Step 2: describe the uploaded X-ray
        description = self._report_gen.describe_image(image)

        # Step 3: retrieve similar cases
        retrieved = self._store.query(description, n_results=n_results)

        # Step 4: format context
        context_parts = []
        context_md_parts = ["### Retrieved Similar Cases\n"]

        for i, case in enumerate(retrieved, 1):
            score = case["score"]
            report = case["report"]
            diag   = case["metadata"].get("diagnosis", "unknown")
            context_parts.append(
                f"**Case {i}** (similarity={score:.2f}, diagnosis={diag}):\n{report}"
            )
            context_md_parts.append(
                f"**Case {i}** — *{diag}* (similarity score: {score:.2f})\n\n"
                f"{report}\n\n---\n"
            )

        context_str = "\n\n".join(context_parts) if context_parts else "No similar cases found."
        context_md  = "\n".join(context_md_parts) if retrieved else "_No cases retrieved._"

        # Step 5: build grounded prompt and call Llama 3.3 70B
        prompt = QA_PROMPT_TEMPLATE.format(
            description=description,
            context=context_str,
            question=question,
        )

        answer, latency = chat_text(
            prompt=prompt,
            system=QA_SYSTEM,
            max_tokens=900,
        )

        # Estimate confidence from top retrieval score
        top_score = retrieved[0]["score"] if retrieved else 0.0
        if top_score > 0.80:
            confidence = f"High ({top_score:.2f})"
        elif top_score > 0.60:
            confidence = f"Moderate ({top_score:.2f})"
        else:
            confidence = f"Low ({top_score:.2f}) — limited similar cases found"

        return {
            "answer":               answer,
            "retrieved_context_md": context_md,
            "confidence":           confidence,
            "description":          description,
            "retrieved_cases":      retrieved,
            "latency_s":            latency,
        }
