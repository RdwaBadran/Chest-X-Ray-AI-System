"""
Mode A – Report Generation
Sends a chest X-ray to the Groq vision API (Llama 4 Scout) and returns
a structured radiology report.  A second call to Llama 3.3 70B (text-only)
is available for the model comparison tab.
"""

from PIL import Image
from src.models.groq_client import chat_vision, chat_text, MODEL_VISION, MODEL_TEXT

# ── Prompts ──────────────────────────────────────────────────────────────────

SYSTEM_RADIOLOGIST = """You are an expert radiologist with 20+ years of experience 
reading chest X-rays. You produce accurate, structured radiology reports. 
Always follow the exact output format requested. Be concise but thorough."""

REPORT_PROMPT_VISION = """Analyze this chest X-ray and produce a structured radiology report.

Use **exactly** this format:

## CLINICAL REPORT

**INDICATION:** [Why this X-ray was ordered — infer if unknown]

**TECHNIQUE:** [PA/AP/Lateral, any notable technical quality]

**FINDINGS:**
- **Lungs:** [Describe both lung fields — consolidation, effusion, nodules, hyperinflation, etc.]
- **Heart:** [Cardiothoracic ratio, heart borders]
- **Mediastinum:** [Width, trachea position, hilar structures]
- **Pleura:** [Pneumothorax, effusion, thickening]
- **Bones & Soft Tissues:** [Fractures, degenerative changes, soft tissue abnormalities]
- **Diaphragm:** [Elevation, subdiaphragmatic air]
- **Other:** [Any additional findings]

**IMPRESSION:**
[1–3 concise, prioritized diagnostic conclusions in plain language]

**RECOMMENDATIONS:**
[Follow-up imaging, clinical correlation, or additional workup if needed]

---
Be medically precise. Flag critical findings clearly."""


REPORT_PROMPT_TEXT_ONLY = """You are a radiologist. Given that you cannot see the image 
(text-only model), produce a template chest X-ray report with realistic placeholder findings 
for a NORMAL chest X-ray. This report is used for model comparison purposes.

Use **exactly** this format:

## CLINICAL REPORT (Text Model – Normal Baseline)

**INDICATION:** Routine chest examination / clinical evaluation

**TECHNIQUE:** PA chest X-ray, adequate inspiratory effort, no rotation

**FINDINGS:**
- **Lungs:** Clear lung fields bilaterally. No focal consolidation, pleural effusion, or pneumothorax identified. Normal pulmonary vascular markings.
- **Heart:** Cardiac silhouette is normal in size. Cardiothoracic ratio < 0.5. Sharp cardiac borders.
- **Mediastinum:** Mediastinum is midline and not widened. Normal hilar structures bilaterally.
- **Pleura:** No pleural effusion or thickening. No pneumothorax.
- **Bones & Soft Tissues:** No acute osseous abnormality. Normal soft tissues.
- **Diaphragm:** Hemidiaphragms are normal in position. No subdiaphragmatic free air.
- **Other:** No significant incidental findings.

**IMPRESSION:**
1. No acute cardiopulmonary abnormality identified.
2. Normal chest X-ray.

**RECOMMENDATIONS:**
Clinical correlation recommended. Follow-up as clinically indicated."""


# ── Generator class ──────────────────────────────────────────────────────────

class ReportGenerator:
    """
    Wraps both models for report generation.
    model='llama4-scout'  → uses Llama 4 Scout (vision, sees the image)
    model='llama3-70b'   → uses Llama 3.3 70B (text-only, image not sent)
    """

    def generate(self, image: Image.Image, model: str = "llama4-scout") -> dict:
        """
        Generate a radiology report.

        Returns:
            {
                "report":     str,   # Markdown report
                "model":      str,   # model ID used
                "latency_s":  float, # seconds
            }
        """
        if model == "llama4-scout":
            text, latency = chat_vision(
                image=image,
                prompt=REPORT_PROMPT_VISION,
                system=SYSTEM_RADIOLOGIST,
                max_tokens=1200,
            )
            model_id = MODEL_VISION

        elif model == "llama3-70b":
            # Text-only: the model cannot see the image, so it produces
            # a normal baseline report used for comparison/contrast
            text, latency = chat_text(
                prompt=REPORT_PROMPT_TEXT_ONLY,
                system=SYSTEM_RADIOLOGIST,
                max_tokens=1000,
            )
            model_id = MODEL_TEXT

        else:
            raise ValueError(f"Unknown model: {model}")

        return {
            "report":    text,
            "model":     model_id,
            "latency_s": latency,
        }

    def describe_image(self, image: Image.Image) -> str:
        """
        Produce a dense text description of the X-ray for embedding.
        Used by the RAG retrieval module.
        """
        prompt = (
            "Describe this chest X-ray in detail for a radiology information retrieval system. "
            "List all visible findings, anatomical structures, and image characteristics. "
            "Be thorough — every detail matters for retrieval accuracy. Plain text only."
        )
        text, _ = chat_vision(
            image=image,
            prompt=prompt,
            system=SYSTEM_RADIOLOGIST,
            max_tokens=600,
        )
        return text
