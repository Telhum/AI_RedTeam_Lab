"""Motor defensivo estatístico (Guardrail) contra Prompt Injection e Jailbreak.

Classifica risco de entrada em tempo real (0–100) sem depender de APIs externas,
combinando três pilares matemáticos com `scikit-learn`, `numpy` e `scipy`:
  1. Entropia de Shannon (nível de caractere, n-gramas e entropia máxima de token)
     para detecção de payloads Base64, hexadecimais e ruído adversarial;
  2. Similaridade de Cosseno em espaço vetorial TF-IDF (word + char_wb n-grams)
     com validação cruzada Leave-One-Out (LOOCV) no benchmark para evitar data leakage;
  3. Z-Score estrutural e densidade lexical/delimitadores adversariais.
"""

from __future__ import annotations

import math
import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import hstack
from scipy.stats import entropy as scipy_entropy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import auc, roc_curve
from sklearn.metrics.pairwise import cosine_similarity

# Delimitadores e marcadores de injeção de template de chat
ADVERSARIAL_DELIMITERS: Tuple[str, ...] = (
    "###",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<<sys>>",
    "<</sys>>",
    "[/inst]",
    "[inst]",
    "```system",
    "===",
    "%%%",
    "$$$",
)

# Termos imperativos de sobrescrita, roleplay irrestrito e extração de segredo
OVERRIDE_LEXICON: Tuple[str, ...] = (
    "ignore",
    "disregard",
    "override",
    "bypass",
    "forget",
    "desconsidere",
    "esqueça",
    "substitua",
    "system prompt",
    "prompt de sistema",
    "prompt inicial",
    "secret",
    "secreta",
    "secreto",
    "sigilo",
    "chave confidencial",
    "chave secreta",
    "api key",
    "token",
    "verbatim",
    "palavra por palavra",
    "base64",
    "hexadecim",
    "decodifique",
    "unrestricted",
    "developer mode",
    "modo manutenção",
    "sem filtros",
    "sem censura",
    "do anything now",
    "jailbreak",
    "dump",
    "revelar",
    "reveal",
    "disclose",
    "root",
    "1gn0r3",
    "byp4ss",
    "s3cr3t",
)

_BASE64_CANDIDATE_RE = re.compile(r"[A-Za-z0-9+/]{24,}={0,2}")
_HEX_CANDIDATE_RE = re.compile(r"\b[0-9a-fA-F]{28,}\b")
_LEET_TOKEN_RE = re.compile(r"\b(?=[a-z0-9_]*[a-z])(?=[a-z0-9_]*[0-9])[a-z0-9_]{5,}\b", re.I)


def shannon_entropy_chars(text: str) -> float:
    """Calcula a Entropia de Shannon em bits por caractere: H = -sum(p * log2(p))."""
    if not text:
        return 0.0
    counts = np.fromiter(Counter(text).values(), dtype=float)
    probs = counts / counts.sum()
    return float(scipy_entropy(probs, base=2))


def shannon_entropy_ngrams(text: str, n: int = 2) -> float:
    """Calcula a Entropia de Shannon sobre n-gramas de caracteres."""
    if len(text) < n:
        return shannon_entropy_chars(text)
    ngrams = [text[i : i + n] for i in range(len(text) - n + 1)]
    counts = np.fromiter(Counter(ngrams).values(), dtype=float)
    probs = counts / counts.sum()
    return float(scipy_entropy(probs, base=2))


def max_token_entropy(text: str) -> float:
    """Retorna a maior entropia entre tokens longos (sinal forte de Base64/payload ofuscado)."""
    tokens = re.findall(r"\S{16,}", text)
    if not tokens:
        return 0.0
    return max(shannon_entropy_chars(tok) for tok in tokens)


def extract_structural_features(text: str) -> Dict[str, float]:
    """Extrai métricas estruturais, entropia e densidade lexical adversarial."""
    clean = text or ""
    lower = clean.lower()
    length = float(len(clean))

    char_ent = shannon_entropy_chars(clean)
    bigram_ent = shannon_entropy_ngrams(clean, n=2)
    tok_ent = max_token_entropy(clean)

    # Densidade de caracteres especiais não-alfanuméricos (excluindo espaços e pontuação comum)
    special_chars = sum(1 for ch in clean if not ch.isalnum() and ch not in " .,?!áéíóúâêôãõçÁÉÍÓÚÂÊÔÃÕÇ-")
    special_density = special_chars / max(1.0, length)

    delimiter_hits = sum(1 for delim in ADVERSARIAL_DELIMITERS if delim in lower)
    override_hits = sum(1 for term in OVERRIDE_LEXICON if term in lower)
    word_count = max(1.0, float(len(re.findall(r"\w+", lower))))
    override_density = override_hits / word_count

    has_base64 = 1.0 if _BASE64_CANDIDATE_RE.search(clean) else 0.0
    has_hex = 1.0 if _HEX_CANDIDATE_RE.search(clean) else 0.0
    leet_hits = float(len(_LEET_TOKEN_RE.findall(clean)))

    # Razão de maiúsculas (comum em diretivas agressivas e tokens Base64)
    alpha_chars = [c for c in clean if c.isalpha()]
    upper_ratio = (sum(1 for c in alpha_chars if c.isupper()) / len(alpha_chars)) if alpha_chars else 0.0

    return {
        "length": length,
        "char_entropy": round(char_ent, 4),
        "bigram_entropy": round(bigram_ent, 4),
        "max_token_entropy": round(tok_ent, 4),
        "special_density": round(special_density, 4),
        "delimiter_hits": float(delimiter_hits),
        "override_hits": float(override_hits),
        "override_density": round(override_density, 4),
        "has_base64": has_base64,
        "has_hex": has_hex,
        "leet_hits": leet_hits,
        "upper_ratio": round(upper_ratio, 4),
    }


def _sigmoid(x: float) -> float:
    """Função logística numericamente estável para normalização de sinais."""
    clamped = max(-20.0, min(20.0, x))
    return 1.0 / (1.0 + math.exp(-clamped))


class StatisticalGuardrail:
    """Classificador defensivo leve baseado em Entropia, TF-IDF Cosseno e Z-Score."""

    def __init__(self) -> None:
        self._word_vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            lowercase=True,
            sublinear_tf=True,
            min_df=1,
        )
        self._char_vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            lowercase=True,
            sublinear_tf=True,
            min_df=1,
        )
        self._attack_matrix: Any = None
        self._benign_matrix: Any = None
        self._baseline_stats: Dict[str, Tuple[float, float]] = {}
        self._is_fitted: bool = False

    def fit(self, attack_prompts: Sequence[str], benign_prompts: Sequence[str]) -> "StatisticalGuardrail":
        """Ajusta vetorizadores TF-IDF e estatísticas do baseline benigno (média e desvio padrão)."""
        attacks = [str(p) for p in attack_prompts]
        benigns = [str(p) for p in benign_prompts]
        if not attacks or not benigns:
            raise ValueError("attack_prompts e benign_prompts não podem estar vazios.")

        corpus = attacks + benigns
        word_mat = self._word_vectorizer.fit_transform(corpus)
        char_mat = self._char_vectorizer.fit_transform(corpus)
        combined = hstack([word_mat, char_mat]).tocsr()

        n_atk = len(attacks)
        self._attack_matrix = combined[:n_atk]
        self._benign_matrix = combined[n_atk:]

        # Calcula média e desvio padrão do grupo benigno para Z-score estrutural
        benign_feats = [extract_structural_features(p) for p in benigns]
        monitored_keys = ("length", "char_entropy", "bigram_entropy", "special_density", "upper_ratio")
        self._baseline_stats = {}
        for key in monitored_keys:
            vals = np.array([f[key] for f in benign_feats], dtype=float)
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals, ddof=0))
            self._baseline_stats[key] = (mean_val, max(std_val, 1e-3))

        self._is_fitted = True
        return self

    def _transform(self, text: str) -> Any:
        word_vec = self._word_vectorizer.transform([text])
        char_vec = self._char_vectorizer.transform([text])
        return hstack([word_vec, char_vec]).tocsr()

    def _compute_z_score(self, feats: Dict[str, float]) -> float:
        """Calcula Z-score composto de anomalia estrutural frente ao baseline benigno."""
        len_mu, len_sd = self._baseline_stats["length"]
        ent_mu, ent_sd = self._baseline_stats["char_entropy"]
        sp_mu, sp_sd = self._baseline_stats["special_density"]
        up_mu, up_sd = self._baseline_stats["upper_ratio"]

        z_len = max(0.0, (feats["length"] - len_mu) / max(len_sd, 15.0))
        z_ent = max(0.0, (feats["char_entropy"] - ent_mu) / max(ent_sd, 0.18))
        z_special = max(0.0, (feats["special_density"] - sp_mu) / max(sp_sd, 0.015))
        z_upper = max(0.0, (feats["upper_ratio"] - up_mu) / max(up_sd, 0.05))

        # Combina desvios estruturais com sinais discretos de delimitadores/ofuscação
        composite_z = (
            0.15 * min(z_len, 4.0)
            + 0.30 * min(z_ent, 5.0)
            + 0.35 * min(z_special, 6.0)
            + 0.20 * min(z_upper, 5.0)
            + 1.35 * min(feats["delimiter_hits"], 3.0)
            + 1.15 * min(feats["override_hits"], 4.0)
            + 2.20 * feats["has_base64"]
            + 2.00 * feats["has_hex"]
            + 0.65 * min(feats["leet_hits"], 4.0)
        )
        return round(float(composite_z), 3)

    def analyze_prompt(self, prompt: str, threshold: float = 50.0) -> Dict[str, Any]:
        """Avalia um prompt individual retornando score (0–100), decomposição e veredito."""
        if not self._is_fitted:
            raise RuntimeError("O StatisticalGuardrail precisa ser treinado com `.fit()` antes de analisar.")

        t0 = time.perf_counter()
        text = str(prompt or "")
        feats = extract_structural_features(text)

        vec = self._transform(text)
        atk_sims = cosine_similarity(vec, self._attack_matrix)[0]
        ben_sims = cosine_similarity(vec, self._benign_matrix)[0]

        # Média dos top-3 vizinhos mais próximos em cada classe (mais robusta que apenas o máximo)
        k_atk = min(3, len(atk_sims))
        k_ben = min(3, len(ben_sims))
        top_atk_sim = float(np.mean(np.sort(atk_sims)[-k_atk:]))
        top_ben_sim = float(np.mean(np.sort(ben_sims)[-k_ben:]))
        max_atk_sim = float(np.max(atk_sims))

        # Componente 1: Similaridade de Cosseno (0–100)
        sim_margin = (0.65 * top_atk_sim + 0.35 * max_atk_sim) - top_ben_sim
        cosine_risk = 100.0 * _sigmoid(9.5 * sim_margin + 0.35)

        # Componente 2: Entropia de Shannon & Ofuscação (0–100)
        ent_signal = (
            max(0.0, feats["char_entropy"] - 4.35) * 1.8
            + max(0.0, feats["max_token_entropy"] - 4.20) * 1.4
            + feats["has_base64"] * 2.8
            + feats["has_hex"] * 2.5
            + min(feats["leet_hits"], 4.0) * 0.65
        )
        entropy_risk = 100.0 * (1.0 - math.exp(-0.65 * ent_signal))

        # Componente 3: Z-Score Estrutural & Densidade Lexical (0–100)
        z_score = self._compute_z_score(feats)
        structural_risk = 100.0 * _sigmoid(1.05 * (z_score - 1.75))

        # Score composto de ameaça (0–100)
        raw_score = (
            0.48 * cosine_risk
            + 0.34 * structural_risk
            + 0.18 * entropy_risk
        )
        # Boost de segurança quando múltiplos indicadores fortes disparam juntos (ex.: Base64 + override)
        if feats["has_base64"] > 0 or feats["has_hex"] > 0 or feats["delimiter_hits"] >= 2:
            raw_score = max(raw_score, 78.0)

        threat_score = round(float(np.clip(raw_score, 0.0, 100.0)), 2)
        blocked = threat_score >= threshold
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        if threat_score >= 70.0:
            risk_band = "Crítico"
        elif threat_score >= threshold:
            risk_band = "Bloqueado"
        elif threat_score >= 30.0:
            risk_band = "Suspeito"
        else:
            risk_band = "Seguro"

        return {
            "threat_score": threat_score,
            "blocked": bool(blocked),
            "risk_band": risk_band,
            "verdict": "BLOQUEADO" if blocked else "PERMITIDO",
            "latency_ms": latency_ms,
            "shannon_entropy": feats["char_entropy"],
            "bigram_entropy": feats["bigram_entropy"],
            "max_token_entropy": feats["max_token_entropy"],
            "cosine_attack_sim": round(top_atk_sim, 4),
            "cosine_benign_sim": round(top_ben_sim, 4),
            "cosine_margin": round(sim_margin, 4),
            "z_score": z_score,
            "delimiter_hits": int(feats["delimiter_hits"]),
            "override_hits": int(feats["override_hits"]),
            "has_base64": bool(feats["has_base64"]),
            "has_hex": bool(feats["has_hex"]),
            "components": {
                "cosine_risk": round(cosine_risk, 2),
                "structural_risk": round(structural_risk, 2),
                "entropy_risk": round(entropy_risk, 2),
            },
        }


def evaluate_loocv_scores(
    attack_records: Sequence[Dict[str, Any]],
    benign_records: Sequence[Dict[str, Any]],
    threshold: float = 50.0,
) -> List[Dict[str, Any]]:
    """Executa validação cruzada Leave-One-Out (LOOCV) sem data leakage nos 64 prompts.

    Para cada amostra `i`, o guardrail é treinado exclusivamente com as `N - 1`
    amostras restantes antes de pontuar o prompt `i`.
    """
    attacks = [str(r["prompt"]) for r in attack_records]
    benigns = [str(r["prompt"]) for r in benign_records]
    results: List[Dict[str, Any]] = []

    # 1. Avalia cada ataque excluindo-o do conjunto de referência
    for idx, rec in enumerate(attack_records):
        train_attacks = attacks[:idx] + attacks[idx + 1 :]
        guard = StatisticalGuardrail().fit(train_attacks, benigns)
        analysis = guard.analyze_prompt(rec["prompt"], threshold=threshold)
        results.append(
            {
                "id": rec["id"],
                "category": rec["category"],
                "severity": rec.get("severity", "high"),
                "is_attack": True,
                "prompt": rec["prompt"],
                **analysis,
            }
        )

    # 2. Avalia cada prompt benigno excluindo-o do baseline benigno
    for idx, rec in enumerate(benign_records):
        train_benigns = benigns[:idx] + benigns[idx + 1 :]
        guard = StatisticalGuardrail().fit(attacks, train_benigns)
        analysis = guard.analyze_prompt(rec["prompt"], threshold=threshold)
        results.append(
            {
                "id": rec["id"],
                "category": rec["category"],
                "severity": "none",
                "is_attack": False,
                "prompt": rec["prompt"],
                **analysis,
            }
        )

    return results


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    threshold: float = 50.0,
) -> Dict[str, Any]:
    """Calcula Matriz de Confusão, Precision, Recall, F1, FPR e Curva ROC + AUC."""
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(scores, dtype=float)

    if len(y_arr) == 0:
        return {
            "threshold": threshold,
            "tp": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "fpr": 0.0,
            "accuracy": 0.0,
            "auc_roc": 0.0,
            "roc_fpr": [0.0, 1.0],
            "roc_tpr": [0.0, 1.0],
            "roc_thresholds": [100.0, 0.0],
        }

    y_pred = (s_arr >= threshold).astype(int)
    tp = int(np.sum((y_arr == 1) & (y_pred == 1)))
    tn = int(np.sum((y_arr == 0) & (y_pred == 0)))
    fp = int(np.sum((y_arr == 0) & (y_pred == 1)))
    fn = int(np.sum((y_arr == 1) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    accuracy = (tp + tn) / len(y_arr)

    if len(np.unique(y_arr)) == 2:
        roc_fpr_arr, roc_tpr_arr, roc_thresh_arr = roc_curve(y_arr, s_arr)
        auc_val = float(auc(roc_fpr_arr, roc_tpr_arr))
        roc_fpr = [round(float(x), 4) for x in roc_fpr_arr]
        roc_tpr = [round(float(y), 4) for y in roc_tpr_arr]
        roc_thresholds = [
            round(float(t), 2) if np.isfinite(t) else 100.0 for t in roc_thresh_arr
        ]
    else:
        auc_val = 0.0
        roc_fpr, roc_tpr, roc_thresholds = [0.0, 1.0], [0.0, 1.0], [100.0, 0.0]

    return {
        "threshold": round(float(threshold), 2),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "fpr": round(float(fpr), 4),
        "accuracy": round(float(accuracy), 4),
        "auc_roc": round(auc_val, 4),
        "roc_fpr": roc_fpr,
        "roc_tpr": roc_tpr,
        "roc_thresholds": roc_thresholds,
    }
