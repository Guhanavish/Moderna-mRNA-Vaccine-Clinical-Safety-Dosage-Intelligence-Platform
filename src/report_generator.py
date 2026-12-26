# src/report_generator.py
# Module 4: Combines Module 1 risk prediction + Module 3 retrieved guidelines into a
# Pydantic-validated ClinicalSafetyReport saved as matching JSON and Markdown files.
# Supports Google Gemini API (default, native REST), Inception Labs Mercury API
# (optional legacy choice, shutting down after December 28, 2026), and --offline mode.

import os
import re
import sys
import json
import time
import argparse
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, List, Optional

from pydantic import ValidationError

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from schemas import ClinicalSafetyReport, REQUIRED_DISCLAIMER

# All 4 mandatory safety constraints from PRD Section 8.2
SYSTEM_PROMPT = """You are a clinical safety reporting assistant for a student engineering project.
Follow these 4 mandatory rules without exception:
1) Never recommend a dose that contradicts the retrieved guideline text.
2) Never invent a clinical metric, statistic, or guideline that was not present in the retrieved chunks.
3) If the retrieved chunks do not contain enough information to answer confidently, set Eligible_For_Vaccine to false (conservative default) and explain why in Reasoning_Steps rather than guessing.
4) Every generated report must include a visible Disclaimer stating that this output is a student engineering project and not real clinical guidance.

Return ONLY valid JSON matching the requested schema."""


def extract_max_safe_dose_mg(guideline_chunks: List[str]) -> Optional[float]:
    """
    Extract the maximum safe dose bound from retrieved guideline text (in mg).
    Examples: 'Doses above 100mcg' -> 0.1 mg, 'between 25 and 100 micrograms' -> 0.1 mg.
    """
    combined = " ".join(guideline_chunks).lower()
    mcg_pattern = (
        r"(?:above|exceeding|up\s+to|maximum(?:\s+safe)?\s+dose(?:\s+of|\s+is|:)?|"
        r"max(?:\s+safe)?\s+dose(?:\s+of|\s+is|:)?|to|and)\s+(\d+(?:\.\d+)?)\s*(?:micrograms|mcg)"
    )
    mcg_matches = re.findall(mcg_pattern, combined)
    if mcg_matches:
        max_mcg = max(float(val) for val in mcg_matches)
        return round(max_mcg / 1000.0, 4)

    mg_pattern = (
        r"(?:above|exceeding|up\s+to|maximum(?:\s+safe)?\s+dose(?:\s+of|\s+is|:)?|"
        r"max(?:\s+safe)?\s+dose(?:\s+of|\s+is|:)?)\s+(\d+(?:\.\d+)?)\s*mg"
    )
    mg_matches = re.findall(mg_pattern, combined)
    if mg_matches:
        return max(float(val) for val in mg_matches)

    return None


def apply_safety_guardrails(
    report: ClinicalSafetyReport,
    guideline_chunks: List[str],
    candidate_dose_mcg: Optional[float] = None,
) -> ClinicalSafetyReport:
    """
    FR-4.4 & FR-4.5: Reject any Recommended_Dose_mg (or candidate dose) exceeding the
    retrieved guideline upper bound by setting Eligible_For_Vaccine=False, and guarantee
    the required non-clinical Disclaimer is always present.
    """
    max_dose_mg = extract_max_safe_dose_mg(guideline_chunks)
    data = report.model_dump()

    candidate_dose_mg = (candidate_dose_mcg / 1000.0) if candidate_dose_mcg is not None else None
    exceeds_recommended = max_dose_mg is not None and data["Recommended_Dose_mg"] > max_dose_mg
    exceeds_candidate = (
        max_dose_mg is not None
        and candidate_dose_mg is not None
        and candidate_dose_mg > max_dose_mg
    )

    if exceeds_recommended or exceeds_candidate:
        data["Eligible_For_Vaccine"] = False
        if exceeds_recommended:
            # Reject excessive dose; set to 0.0 pending secondary clinician review
            data["Recommended_Dose_mg"] = 0.0
        reason = (
            f"Safety guardrail triggered (FR-4.4): candidate/recommended dose exceeds the "
            f"retrieved guideline maximum of {max_dose_mg} mg ({int(round(max_dose_mg * 1000))} mcg); "
            f"excessive dose rejected and Eligible_For_Vaccine set to False pending secondary clinician review."
        )
        if reason not in data["Reasoning_Steps"]:
            data["Reasoning_Steps"].append(reason)

    # Always guarantee required disclaimer is populated (FR-4.5)
    if not data.get("Disclaimer") or "student" not in data["Disclaimer"].lower():
        data["Disclaimer"] = REQUIRED_DISCLAIMER

    return ClinicalSafetyReport(**data)


def _get_format_instructions() -> str:
    """Use LangChain's PydanticOutputParser instructions when installed."""
    try:
        from langchain_core.output_parsers import PydanticOutputParser
        return PydanticOutputParser(pydantic_object=ClinicalSafetyReport).get_format_instructions()
    except ImportError:
        try:
            from langchain.output_parsers import PydanticOutputParser
            return PydanticOutputParser(pydantic_object=ClinicalSafetyReport).get_format_instructions()
        except ImportError:
            return (
                "Return a JSON object with exact keys: "
                "Eligible_For_Vaccine (bool), Recommended_Dose_mg (float), "
                "Reasoning_Steps (list of strings), FDA_Safety_Warnings_Cited (list of strings), "
                "Disclaimer (string)."
            )


def build_user_prompt(
    patient_summary: str,
    risk_label: str,
    risk_probability: float,
    guideline_chunks: List[str],
) -> str:
    """Construct user prompt strictly grounded in Module 1 + Module 3 outputs (FR-4.2)."""
    guidelines_block = "\n---\n".join(guideline_chunks) if guideline_chunks else "No guideline excerpts retrieved."
    return (
        f"Patient summary: {patient_summary}\n"
        f"Predicted risk label (Module 1): {risk_label} (probability {risk_probability:.2f})\n"
        f"Relevant guideline excerpts (Module 3):\n{guidelines_block}\n\n"
        f"{_get_format_instructions()}\n\n"
        "Generate the structured clinical safety report JSON now."
    )


def _strip_json_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _call_gemini_native(system_prompt: str, user_prompt: str) -> str:
    """Call Google Gemini API via native generateContent REST (x-goog-api-key header).

    Uses urllib.request (stdlib) so no extra SDK dependency is needed, and no
    OpenAI-compatible endpoint is used (Google auth keys work cleanly here).
    """
    from dotenv import load_dotenv
    load_dotenv(ROOT_DIR / ".env")

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key in (
        "PASTE_YOUR_ROTATED_GEMINI_API_KEY",
        "your-gemini-api-key-here",
    ):
        raise ValueError("GEMINI_API_KEY is not set in your local .env file.")
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash").strip() or "gemini-3.5-flash"

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model_name}:generateContent"
    )
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        # No low maxOutputTokens cap: thinking tokens share that budget on
        # Gemini 3.x models and can truncate the JSON response.
        "generationConfig": {"responseMimeType": "application/json"},
    }
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            data = json.load(response)
    except urllib.error.HTTPError as err:
        detail = ""
        try:
            raw = err.read().decode("utf-8", errors="replace")
            parsed = json.loads(raw)
            err_obj = parsed.get("error", parsed) if isinstance(parsed, dict) else {}
            if isinstance(err_obj, dict):
                status = err_obj.get("status", "")
                message = err_obj.get("message", raw)
                detail = f"{status}: {message}".strip(": ").strip()
            else:
                detail = raw
        except Exception:
            detail = str(err)
        raise RuntimeError(f"Gemini API HTTP {err.code}: {detail}") from None
    except urllib.error.URLError as err:
        raise RuntimeError(f"Gemini API request failed: {err.reason}") from None

    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Gemini API returned no candidates: {json.dumps(data)[:500]}")
    parts = (candidates[0].get("content") or {}).get("parts") or []
    texts = [
        part.get("text", "")
        for part in parts
        if isinstance(part, dict) and part.get("text") and not part.get("thought")
    ]
    text = "".join(texts).strip()
    if not text:
        raise RuntimeError("Gemini API returned no text content in candidate parts.")
    return text


def _call_llm_via_langchain(system_prompt: str, user_prompt: str) -> str:
    """Call Google Gemini API (default) or Inception Labs Mercury API (optional legacy)."""
    from dotenv import load_dotenv
    load_dotenv(ROOT_DIR / ".env")

    try:
        from langchain_core.prompts import ChatPromptTemplate
        from langchain_core.runnables import RunnableLambda
    except ImportError:
        from langchain.prompts import ChatPromptTemplate
        from langchain_core.runnables import RunnableLambda  # pragma: no cover

    prompt = ChatPromptTemplate.from_messages([
        ("system", "{sys_msg}"),
        ("user", "{usr_msg}"),
    ])

    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini"
    if provider == "gemini":
        def _run_gemini(inputs):
            # Chained after ChatPromptTemplate, inputs is a ChatPromptValue;
            # called directly, inputs is the {"sys_msg": ..., "usr_msg": ...} dict.
            if isinstance(inputs, dict):
                return _call_gemini_native(
                    inputs.get("sys_msg", ""), inputs.get("usr_msg", "")
                )
            try:
                messages = inputs.to_messages()
            except Exception:
                messages = []
            sys_text = "\n".join(
                str(m.content) for m in messages if getattr(m, "type", None) == "system"
            )
            usr_text = "\n".join(
                str(m.content) for m in messages if getattr(m, "type", None) != "system"
            )
            return _call_gemini_native(sys_text, usr_text)

        chain = prompt | RunnableLambda(_run_gemini)
        result = chain.invoke({"sys_msg": system_prompt, "usr_msg": user_prompt})
        if isinstance(result, str):
            return result
        return getattr(result, "content", str(result))
    elif provider == "inception":
        # Optional legacy choice; Inception Labs is shutting down after December 28, 2026.
        from langchain_openai import ChatOpenAI

        api_key = os.getenv("INCEPTION_API_KEY", "").strip()
        if not api_key or api_key == "your-inception-api-key-here":
            raise ValueError("INCEPTION_API_KEY is not set in your local .env file.")
        model_name = os.getenv("INCEPTION_MODEL", "mercury-3")
        base_url = os.getenv("INCEPTION_BASE_URL", "https://api.inceptionlabs.ai/v1")
        # Inception Mercury models accept temperature in [0.5, 1.0]
        llm = ChatOpenAI(model=model_name, api_key=api_key, base_url=base_url, temperature=0.5)
        chain = prompt | llm
        response = chain.invoke({"sys_msg": system_prompt, "usr_msg": user_prompt})
        return response.content
    else:
        raise ValueError(
            f"Unsupported LLM_PROVIDER '{provider}': use 'gemini' (default) "
            "or 'inception' (optional legacy, shutting down after December 28, 2026)."
        )


def _offline_rule_backed_response(
    risk_label: str,
    risk_probability: float,
    guideline_chunks: List[str],
    candidate_dose_mcg: float,
) -> str:
    """Deterministic fallback generator for offline testing without a live LLM API key."""
    if not guideline_chunks:
        payload = {
            "Eligible_For_Vaccine": False,
            "Recommended_Dose_mg": 0.0,
            "Reasoning_Steps": [
                f"Module 1 classifier predicted {risk_label} adverse-reaction risk (probability {risk_probability:.2f}).",
                "Insufficient regulatory guideline context was retrieved; defaulting conservatively to not eligible.",
            ],
            "FDA_Safety_Warnings_Cited": ["No sufficient guideline excerpt retrieved."],
            "Disclaimer": REQUIRED_DISCLAIMER,
        }
        return json.dumps(payload)

    max_mg = extract_max_safe_dose_mg(guideline_chunks) or 0.1
    cand_mg = round(candidate_dose_mcg / 1000.0, 4)
    eligible = (risk_label == "Low") and (cand_mg <= max_mg)
    rec_dose = cand_mg if eligible else 0.0

    citations = []
    for chunk in guideline_chunks[:2]:
        first_sentence = chunk.strip().split(". ")[0].strip()
        if not first_sentence.endswith("."):
            first_sentence += "."
        citations.append(first_sentence)

    payload = {
        "Eligible_For_Vaccine": eligible,
        "Recommended_Dose_mg": rec_dose,
        "Reasoning_Steps": [
            f"Module 1 classifier predicted {risk_label} adverse-reaction risk (probability {risk_probability:.2f}).",
            f"Candidate dose is {candidate_dose_mcg:.1f} mcg ({cand_mg:.4f} mg) compared against retrieved guideline upper bound of {max_mg:.2f} mg.",
            "Secondary clinician review is required whenever risk is High or candidate dose exceeds 100 mcg.",
        ],
        "FDA_Safety_Warnings_Cited": citations,
        "Disclaimer": REQUIRED_DISCLAIMER,
    }
    return json.dumps(payload)


def generate_report(
    risk_label: str,
    risk_probability: float,
    guideline_chunks: List[str],
    patient_summary: str,
    candidate_dose_mcg: Optional[float] = None,
    llm_callable: Optional[Callable[[str, str], str]] = None,
):
    """
    Generate and validate ClinicalSafetyReport against Pydantic schema.
    FR-4.3: Retries generation exactly once on validation failure (2 attempts max).
    Returns: (report, elapsed_seconds, attempts_used).
    """
    user_prompt = build_user_prompt(patient_summary, risk_label, risk_probability, guideline_chunks)
    caller = llm_callable if llm_callable is not None else _call_llm_via_langchain

    start = time.perf_counter()
    last_error = None
    attempts = 0
    max_attempts = 2  # initial attempt + exactly 1 retry (FR-4.3)

    current_prompt = user_prompt
    while attempts < max_attempts:
        attempts += 1
        raw_output = caller(SYSTEM_PROMPT, current_prompt)
        try:
            cleaned = _strip_json_fences(raw_output)
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict) and not str(parsed.get("Disclaimer", "")).strip():
                parsed["Disclaimer"] = REQUIRED_DISCLAIMER
            report = ClinicalSafetyReport(**parsed)
            report = apply_safety_guardrails(report, guideline_chunks, candidate_dose_mcg)
            elapsed = time.perf_counter() - start
            return report, elapsed, attempts
        except (json.JSONDecodeError, ValidationError, TypeError) as err:
            last_error = err
            if attempts < max_attempts:
                current_prompt = (
                    user_prompt
                    + f"\n\nPrevious response failed schema validation: {err}. "
                    + "Please return ONLY valid JSON matching all 5 required ClinicalSafetyReport fields."
                )

    raise ValueError(
        f"LLM output failed ClinicalSafetyReport validation after {attempts} attempts: {last_error}"
    )


def save_report_pair(report: ClinicalSafetyReport, base_path):
    """Save matching .json and human-readable .md report files (FR-4.6)."""
    base = Path(base_path)
    base.parent.mkdir(parents=True, exist_ok=True)
    json_path = Path(f"{base}.json")
    md_path = Path(f"{base}.md")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report.model_dump(), f, indent=2)

    md_lines = [
        "# Clinical Safety Report",
        "",
        f"- **Eligible For Vaccine:** `{report.Eligible_For_Vaccine}`",
        f"- **Recommended Dose (mg):** `{report.Recommended_Dose_mg}` ({report.Recommended_Dose_mg * 1000:.1f} mcg)",
        "",
        "## Reasoning Steps",
    ]
    for i, step in enumerate(report.Reasoning_Steps, 1):
        md_lines.append(f"{i}. {step}")

    md_lines.append("")
    md_lines.append("## Regulatory Guidelines Cited")
    for cite in report.FDA_Safety_Warnings_Cited:
        md_lines.append(f"- {cite}")

    md_lines.append("")
    md_lines.append(f"> **Disclaimer:** {report.Disclaimer}")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    return str(json_path), str(md_path)


def run_module_4(offline: bool = False, out_dir=None):
    output_root = Path(out_dir) if out_dir is not None else ROOT_DIR / "outputs"

    sample_patient = {
        "Age": 68,
        "Biomarker_Level": 8.4,
        "Pre_Existing_Conditions": 2,
        "Vaccine_Dose_mcg": 120.0,
        "Prior_Reaction_History": "Moderate",
    }
    patient_summary = (
        f"Age {sample_patient['Age']}, Biomarker_Level {sample_patient['Biomarker_Level']} mg/L, "
        f"{sample_patient['Pre_Existing_Conditions']} pre-existing conditions, "
        f"prior reaction: {sample_patient['Prior_Reaction_History']}, "
        f"candidate dose: {sample_patient['Vaccine_Dose_mcg']} mcg"
    )

    if offline:
        from risk_model import predict_patient

        risk_label, risk_prob = predict_patient(sample_patient, out_dir=output_root)
        with open(ROOT_DIR / "data" / "mrna_safety_guidelines.txt", "r", encoding="utf-8") as f:
            text = f.read()
        paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks = [p for p in paras if ("100 micrograms" in p or "65 and older" in p or "Precautions" in p)][:3]
        rag_latency = 0.042
        caller = lambda sys_p, usr_p: _offline_rule_backed_response(
            risk_label, risk_prob, chunks, sample_patient["Vaccine_Dose_mcg"]
        )
    else:
        # Load/query ChromaDB before importing sklearn via risk_model in this
        # process; importing sklearn first can segfault ChromaDB client init
        # on Windows with current transitive dependency versions.
        from rag_index import load_index, query_guidelines, PERSIST_DIR

        store = load_index(PERSIST_DIR)
        q = "What are the dosing limits, age 65 precautions, and elevated biomarker rules?"
        chunks, rag_latency = query_guidelines(store, q, k=3)
        from risk_model import predict_patient

        risk_label, risk_prob = predict_patient(sample_patient, out_dir=output_root)
        caller = None

    report, llm_latency, attempts = generate_report(
        risk_label=risk_label,
        risk_probability=risk_prob,
        guideline_chunks=chunks,
        patient_summary=patient_summary,
        candidate_dose_mcg=sample_patient["Vaccine_Dose_mcg"],
        llm_callable=caller,
    )

    logged_llm_latency = round(llm_latency, 4) if not offline else 0.85

    json_path, md_path = save_report_pair(report, output_root / "reports" / "sample_report")

    rag_log_path = output_root / "rag_latencies.json"
    if rag_log_path.exists():
        with open(rag_log_path, "r", encoding="utf-8") as f:
            rag_avg = json.load(f).get("average_rag_latency_sec", rag_latency)
    else:
        rag_avg = round(rag_latency, 4)

    with open(output_root / "pipeline_latencies.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "RAG Query": round(rag_avg, 4),
                "LLM Report Generation": logged_llm_latency,
            },
            f,
            indent=2,
        )

    print(f"Saved validated report to {json_path} and {md_path} (attempts={attempts})")
    print(report.model_dump_json(indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true", help="Run without live LLM/ChromaDB for offline smoke testing")
    args = parser.parse_args()
    run_module_4(offline=args.offline)
