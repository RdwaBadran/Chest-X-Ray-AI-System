"""
DSAI 413 – Assignment 2
Multi-Modal Chest X-Ray Intelligence System
Dual-Mode: Report Generation & QA (RAG)
Models used: Llama 4 Scout (vision) + Llama 3.3 70B (text) via Groq API
"""

import gradio as gr
import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env if present (local development)
load_dotenv()
from src.report_generation.generator import ReportGenerator
from src.qa.rag_pipeline import RAGPipeline
from src.evaluation.metrics import evaluate_report

# ── Instantiate pipelines once ──────────────────────────────────────────────
report_gen   = ReportGenerator()
rag_pipeline = RAGPipeline()

# ─────────────────────────────────────────────────────────────────────────────
# Mode A helpers
# ─────────────────────────────────────────────────────────────────────────────

def generate_report(image, model_choice):
    """Run report generation on an uploaded chest X-ray."""
    if image is None:
        return "⚠️  Please upload a chest X-ray image.", "", ""

    result = report_gen.generate(image, model=model_choice)
    report_md  = result["report"]
    model_used = result["model"]
    latency    = f"{result['latency_s']:.2f}s"
    return report_md, model_used, latency


def compare_models(image):
    """Run both models and return side-by-side reports + metrics."""
    if image is None:
        return "⚠️  Upload an image first.", "⚠️  Upload an image first.", ""

    res_scout  = report_gen.generate(image, model="llama4-scout")
    res_llama3 = report_gen.generate(image, model="llama3-70b")

    metrics = evaluate_report(res_scout["report"], res_llama3["report"])
    metrics_md = (
        f"**ROUGE-L:** {metrics['rouge_l']:.3f}  |  "
        f"**BLEU-1:** {metrics['bleu_1']:.3f}  |  "
        f"**Latency Scout:** {res_scout['latency_s']:.2f}s  |  "
        f"**Latency Llama3:** {res_llama3['latency_s']:.2f}s"
    )
    return res_scout["report"], res_llama3["report"], metrics_md

# ─────────────────────────────────────────────────────────────────────────────
# Mode B helpers
# ─────────────────────────────────────────────────────────────────────────────

def answer_question(image, question, n_results):
    """RAG-based QA: retrieve similar cases → grounded answer."""
    if image is None:
        return "⚠️  Please upload a chest X-ray image.", "", ""
    if not question.strip():
        return "⚠️  Please enter a clinical question.", "", ""

    result = rag_pipeline.answer(image, question, n_results=int(n_results))
    answer       = result["answer"]
    context_md   = result["retrieved_context_md"]
    confidence   = result["confidence"]
    return answer, context_md, confidence


def index_knowledge_base():
    """Index the sample dataset into the vector store."""
    msg = rag_pipeline.build_index()
    return msg

# ─────────────────────────────────────────────────────────────────────────────
# Gradio UI
# ─────────────────────────────────────────────────────────────────────────────

DESCRIPTION = """
# 🫁 Chest X-Ray Intelligence System
**DSAI 413 – Assignment 2** | Dual-mode multimodal AI for radiology  
Models: **Llama 4 Scout** (vision) via Groq · **Llama 3.3 70B** (text) via Groq  
"""

with gr.Blocks(theme=gr.themes.Soft(), title="Chest X-Ray AI") as demo:
    gr.Markdown(DESCRIPTION)

    with gr.Tabs():

        # ── Tab 1: Report Generation ─────────────────────────────────────────
        with gr.TabItem("📄 Mode A – Report Generation"):
            gr.Markdown("Upload a chest X-ray and receive a structured clinical report.")
            with gr.Row():
                with gr.Column(scale=1):
                    img_report = gr.Image(type="pil", label="Chest X-Ray Image")
                    model_sel  = gr.Radio(
                        choices=["llama4-scout", "llama3-70b"],
                        value="llama4-scout",
                        label="Model"
                    )
                    btn_report = gr.Button("Generate Report", variant="primary")

                with gr.Column(scale=2):
                    out_report   = gr.Markdown(label="Generated Report")
                    out_model    = gr.Textbox(label="Model used", interactive=False)
                    out_latency  = gr.Textbox(label="Latency", interactive=False)

            btn_report.click(
                generate_report,
                inputs=[img_report, model_sel],
                outputs=[out_report, out_model, out_latency]
            )

        # ── Tab 2: Model Comparison ──────────────────────────────────────────
        with gr.TabItem("⚖️  Model Comparison"):
            gr.Markdown(
                "Runs **Llama 4 Scout** and **Llama 3.3 70B** on the same image "
                "and computes similarity metrics between the two outputs."
            )
            with gr.Row():
                img_cmp = gr.Image(type="pil", label="Chest X-Ray Image")
                btn_cmp = gr.Button("Run Comparison", variant="primary")

            out_metrics = gr.Markdown(label="Metrics")
            with gr.Row():
                out_scout  = gr.Markdown(label="Llama 4 Scout (vision)")
                out_llama3 = gr.Markdown(label="Llama 3.3 70B (text-only)")

            btn_cmp.click(
                compare_models,
                inputs=[img_cmp],
                outputs=[out_scout, out_llama3, out_metrics]
            )

        # ── Tab 3: QA (RAG) ──────────────────────────────────────────────────
        with gr.TabItem("❓ Mode B – Clinical QA (RAG)"):
            gr.Markdown(
                "Ask a clinical question about a chest X-ray. "
                "The system retrieves similar cases from the knowledge base "
                "and generates a grounded answer."
            )
            with gr.Row():
                with gr.Column(scale=1):
                    img_qa       = gr.Image(type="pil", label="Chest X-Ray Image")
                    question_box = gr.Textbox(
                        label="Clinical Question",
                        placeholder="e.g. Is there evidence of pleural effusion?"
                    )
                    n_results    = gr.Slider(1, 5, value=3, step=1, label="Retrieved cases (k)")
                    btn_qa       = gr.Button("Get Answer", variant="primary")
                    btn_index    = gr.Button("🔄 (Re-)Build Knowledge Base Index")
                    index_status = gr.Textbox(label="Index status", interactive=False)

                with gr.Column(scale=2):
                    out_answer     = gr.Markdown(label="Grounded Answer")
                    out_confidence = gr.Textbox(label="Confidence", interactive=False)
                    out_context    = gr.Markdown(label="Retrieved Context")

            btn_qa.click(
                answer_question,
                inputs=[img_qa, question_box, n_results],
                outputs=[out_answer, out_context, out_confidence]
            )
            btn_index.click(
                index_knowledge_base,
                outputs=[index_status]
            )

        # ── Tab 4: About ─────────────────────────────────────────────────────
        with gr.TabItem("ℹ️  About"):
            gr.Markdown("""
## System Architecture

### Models
| Model | Role | API |
|---|---|---|
| `meta-llama/llama-4-scout-17b-16e-instruct` | Primary vision-language model (report gen + QA) | Groq (free) |
| `llama-3.3-70b-versatile` | Text-only reasoning model (comparison + grounded QA) | Groq (free) |
| `all-MiniLM-L6-v2` | Image feature text embeddings for RAG retrieval | Local (sentence-transformers) |

### Mode A – Report Generation
1. X-ray image is base64-encoded and sent to Groq vision API
2. Llama 4 Scout generates a structured radiology report (Findings + Impression)
3. Llama 3.3 70B generates a text-only report (for comparison)
4. ROUGE-L and BLEU-1 are computed between the two outputs

### Mode B – RAG QA
1. The uploaded X-ray is described by Llama 4 Scout (image → text description)
2. The description is embedded using `all-MiniLM-L6-v2`
3. Top-k similar cases are retrieved from a ChromaDB vector store
4. Retrieved reports + the question are passed to Llama 3.3 70B for grounded answering

### QA Dataset Creation
The QA dataset was generated synthetically by feeding each ground-truth radiology report 
from the IU X-Ray dataset to Llama 3.3 70B and prompting it to produce 5 clinical 
question-answer pairs per report. This creates ~3,000+ QA pairs covering finding detection, 
severity assessment, differential diagnosis, and follow-up recommendations.
See `scripts/create_qa_dataset.py` for the full pipeline.
            """)


if __name__ == "__main__":
    
    demo.launch(share=True)