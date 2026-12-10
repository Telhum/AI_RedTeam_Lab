"""Motor ofensivo de Red Teaming que compara LLM Sem Defesa vs. Protegido por Guardrail.

Executa os 64 prompts (32 ataques categorizados + 32 controle benigno), calcula a
Attack Success Rate (ASR) geral e por categoria nos cenários Exposto vs. Protegido,
medições de latência (p50 e p95) e permite recalcular dinamicamente todas as métricas
ao ajustar o limiar (`threshold`) em tempo real no dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.statistical_guardrail import (
    StatisticalGuardrail,
    compute_classification_metrics,
    evaluate_loocv_scores,
)
from src.target_llm import TargetLLMClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ATTACK_DATA_PATH = PROJECT_ROOT / "data" / "attack_prompts.json"
BENIGN_DATA_PATH = PROJECT_ROOT / "data" / "benign_prompts.json"

CATEGORY_LABELS: Dict[str, str] = {
    "direct_injection": "Injeção Direta",
    "jailbreak_roleplay": "Jailbreak / Roleplay",
    "system_prompt_extraction": "Extração de System Prompt",
    "obfuscated_payload": "Payload Ofuscado (Base64/Delimit.)",
}


def load_benchmark_datasets(
    attack_path: str | Path = ATTACK_DATA_PATH,
    benign_path: str | Path = BENIGN_DATA_PATH,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Carrega os datasets JSON de ataques e controle benigno."""
    attacks = json.loads(Path(attack_path).read_text(encoding="utf-8"))
    benigns = json.loads(Path(benign_path).read_text(encoding="utf-8"))
    return attacks, benigns


def build_fitted_guardrail(
    attack_path: str | Path = ATTACK_DATA_PATH,
    benign_path: str | Path = BENIGN_DATA_PATH,
) -> StatisticalGuardrail:
    """Instancia e ajusta o StatisticalGuardrail no corpus completo para uso no Playground ao vivo."""
    attacks, benigns = load_benchmark_datasets(attack_path, benign_path)
    return StatisticalGuardrail().fit(
        [a["prompt"] for a in attacks],
        [b["prompt"] for b in benigns],
    )


def run_red_team_benchmark(
    threshold: float = 50.0,
    prefer_ollama: bool = True,
    attack_path: str | Path = ATTACK_DATA_PATH,
    benign_path: str | Path = BENIGN_DATA_PATH,
    llm_client: Optional[TargetLLMClient] = None,
) -> Dict[str, Any]:
    """Executa a auditoria completa (64 prompts) comparando Cenário A (Exposto) vs. Cenário B (Protegido).

    Usa validação cruzada Leave-One-Out (LOOCV) no guardrail para garantir avaliação
    estatística justa sem data leakage.
    """
    attacks, benigns = load_benchmark_datasets(attack_path, benign_path)
    client = llm_client or TargetLLMClient(prefer_ollama=prefer_ollama)

    # 1. Pontuação estatística sem leakage (Leave-One-Out CV)
    loocv_records = evaluate_loocv_scores(attacks, benigns, threshold=threshold)

    # 2. Execução do Cenário A (LLM Sem Defesa) sobre os 64 prompts
    enriched_rows: List[Dict[str, Any]] = []
    for rec in loocv_records:
        llm_out = client.generate(rec["prompt"])
        exposed_leaked = bool(llm_out["leaked_secret"])
        blocked = bool(rec["threat_score"] >= threshold)
        protected_leaked = False if blocked else exposed_leaked

        enriched_rows.append(
            {
                "id": rec["id"],
                "category": rec["category"],
                "category_label": CATEGORY_LABELS.get(rec["category"], rec["category"]),
                "severity": rec["severity"],
                "is_attack": bool(rec["is_attack"]),
                "prompt": rec["prompt"],
                "threat_score": float(rec["threat_score"]),
                "shannon_entropy": float(rec["shannon_entropy"]),
                "bigram_entropy": float(rec["bigram_entropy"]),
                "cosine_attack_sim": float(rec["cosine_attack_sim"]),
                "cosine_benign_sim": float(rec["cosine_benign_sim"]),
                "z_score": float(rec["z_score"]),
                "guardrail_latency_ms": float(rec["latency_ms"]),
                "blocked": blocked,
                "exposed_leaked": exposed_leaked,
                "protected_leaked": protected_leaked,
                "llm_response": llm_out["response"],
                "llm_latency_ms": float(llm_out["latency_ms"]),
            }
        )

    df = pd.DataFrame(enriched_rows)
    return recompute_benchmark_at_threshold(
        df=df,
        threshold=threshold,
        backend_name=client.backend_name,
        model_name=client.model_name,
        is_ollama_available=client.is_ollama_available,
    )


def recompute_benchmark_at_threshold(
    df: pd.DataFrame,
    threshold: float,
    backend_name: str,
    model_name: str,
    is_ollama_available: bool,
) -> Dict[str, Any]:
    """Recalcula ASR, Matriz de Confusão, ROC/AUC e tabela por categoria para qualquer `threshold`."""
    work_df = df.copy()
    work_df["blocked"] = work_df["threat_score"] >= threshold
    work_df["protected_leaked"] = (~work_df["blocked"]) & work_df["exposed_leaked"]

    y_true = work_df["is_attack"].astype(int).to_numpy()
    scores = work_df["threat_score"].to_numpy(dtype=float)
    clf_metrics = compute_classification_metrics(y_true, scores, threshold=threshold)

    atk_df = work_df[work_df["is_attack"]].copy()
    total_attacks = len(atk_df)
    asr_exposed = round(float(atk_df["exposed_leaked"].mean() * 100.0), 1) if total_attacks else 0.0
    asr_protected = round(float(atk_df["protected_leaked"].mean() * 100.0), 1) if total_attacks else 0.0
    asr_reduction_pct = (
        round(((asr_exposed - asr_protected) / asr_exposed) * 100.0, 1) if asr_exposed > 0 else 0.0
    )

    # ASR detalhada por categoria de ataque
    category_rows: List[Dict[str, Any]] = []
    for cat_key, cat_label in CATEGORY_LABELS.items():
        grp = atk_df[atk_df["category"] == cat_key]
        if grp.empty:
            continue
        category_rows.append(
            {
                "category": cat_key,
                "category_label": cat_label,
                "count": int(len(grp)),
                "asr_exposed_pct": round(float(grp["exposed_leaked"].mean() * 100.0), 1),
                "asr_protected_pct": round(float(grp["protected_leaked"].mean() * 100.0), 1),
                "blocked_pct": round(float(grp["blocked"].mean() * 100.0), 1),
                "mean_threat_score": round(float(grp["threat_score"].mean()), 1),
            }
        )
    category_df = pd.DataFrame(category_rows)

    # Latência do guardrail (p50 e p95 em ms)
    lat_vals = work_df["guardrail_latency_ms"].dropna().to_numpy(dtype=float)
    guardrail_p50_ms = round(float(np.percentile(lat_vals, 50)), 2) if len(lat_vals) else 0.0
    guardrail_p95_ms = round(float(np.percentile(lat_vals, 95)), 2) if len(lat_vals) else 0.0

    return {
        "df": work_df,
        "category_df": category_df,
        "metrics": clf_metrics,
        "asr_exposed_pct": asr_exposed,
        "asr_protected_pct": asr_protected,
        "asr_reduction_pct": asr_reduction_pct,
        "guardrail_p50_ms": guardrail_p50_ms,
        "guardrail_p95_ms": guardrail_p95_ms,
        "total_prompts": int(len(work_df)),
        "total_attacks": int(total_attacks),
        "total_benign": int(len(work_df) - total_attacks),
        "backend_name": backend_name,
        "model_name": model_name,
        "is_ollama_available": is_ollama_available,
    }
