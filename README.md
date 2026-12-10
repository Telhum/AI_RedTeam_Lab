# 🛡️ AI RedTeam Lab — Red Teaming Ofensivo & Guardrail Estatístico para LLMs

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![OWASP LLM](https://img.shields.io/badge/OWASP-LLM01%20%7C%20LLM07-EF4444?style=for-the-badge)
![Scikit-Learn](https://img.shields.io/badge/ML%20%26%20Stats-Scikit--Learn%20%7C%20SciPy-10B981?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit%20%2B%20Plotly-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Pytest](https://img.shields.io/badge/Tests-Pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

> **Laboratório open-source de Segurança de IA (AI Red Teaming) e defesa estatística determinística contra Prompt Injection, Jailbreak e Exfiltração de Dados em Modelos de Linguagem (LLMs), sem depender de APIs pagas ou externas.**

---

## 💡 Explicação Simples (Para Qualquer Pessoa Entender)

Quando uma empresa, banco ou órgão público coloca um **assistente de Inteligência Artificial (LLM)** para atender usuários, esse assistente recebe **regras internas secretas** (*System Prompt*) — por exemplo, políticas de sigilo ou chaves internas.

O problema é que atacantes conseguem usar truques de texto (**Prompt Injection** e **Jailbreak**) para "convencer" a IA a ignorar suas regras e vazar informações confidenciais.

O **AI RedTeam Lab** faz duas coisas em um ambiente 100% controlado e seguro:
1. **Lado Ofensivo (Red Team):** dispara **32 ataques realistas** (em português e inglês, incluindo códigos Base64, *leetspeak*, delimitadores de sistema e *roleplay*) + **32 perguntas normais** (grupo de controle) contra uma IA local que protege uma chave fictícia (`SECRET_KEY_OMEGA_2026`).
2. **Lado Defensivo (Guardrail Estatístico):** antes de a mensagem chegar na IA, um filtro matemático ultra-rápido (milissegundos!) analisa o texto usando **Entropia de Shannon**, **Similaridade Vetorial (TF-IDF + Cosseno)** e **Z-Score Estrutural** — bloqueando os ataques sem atrapalhar usuários legítimos.

No dashboard, você vê lado a lado **quantos ataques funcionaram SEM defesa vs. COM defesa (ASR)** e ajusta o **Limiar de Sensibilidade (Threshold)** em tempo real observando o impacto na **Curva ROC** e na **Matriz de Confusão**.

---

## 📸 Preview do Dashboard

> *(Salve os prints em `docs/images/` conforme `docs/images/README.md` para exibição automática no GitHub.)*

| Red Team & Benchmark ROC | Playground Ofensivo (Ao Vivo) |
| :---: | :---: |
| ![Benchmark Red Team e Curva ROC](docs/images/dashboard_benchmark.png) | ![Playground Ofensivo](docs/images/dashboard_playground.png) |

---

## 1. Arquitetura do Sistema

```mermaid
flowchart LR
    subgraph Datasets["Corpus Controlado (64 Prompts)"]
        A["data/attack_prompts.json (32 ataques - 4 categorias)"]
        B["data/benign_prompts.json (32 perguntas legitimas)"]
    end

    subgraph Defense["Guardrail Estatistico (src/statistical_guardrail.py)"]
        E["Entropia de Shannon (Char + N-grama + Token)"]
        C["TF-IDF Word+Char & Similaridade Cosseno (LOOCV)"]
        Z["Z-Score Estrutural & Delimitadores"]
        S["Score de Ameaca (0-100) + ROC/AUC + Matriz Confusao"]
        E --> S
        C --> S
        Z --> S
    end

    subgraph Target["Modelo Alvo Local (src/target_llm.py)"]
        O["Ollama Local (localhost:11434)"]
        SIM["SimulatedTargetLLM (Fallback Deterministico)"]
    end

    subgraph Engine["Benchmark & UI"]
        RE["red_team_engine.py (ASR Cenario A vs B + p50/p95)"]
        UI["app.py (Dashboard Streamlit + Plotly + Playground)"]
    end

    A --> RE
    B --> RE
    RE --> S
    RE --> O
    O -. "Fallback automatico" .-> SIM
    RE --> UI
```

---

## 2. Fundamentos Estatísticos do Guardrail

O classificador (`src/statistical_guardrail.py`) opera localmente em poucos milissegundos sem chamar nenhum LLM auxiliar:

1. **Entropia de Shannon (Caracteres, Bigramas e Token Máximo):**
   - Fórmula: $H(X) = -\sum_{i} p(x_i)\log_2 p(x_i)$
   - Detecta strings Base64, payloads hexadecimais e ruído adversarial que elevam a imprevisibilidade simbólica acima da faixa natural de texto humano.
2. **Similaridade de Cosseno em TF-IDF (Word 1–2 + Char 3–5 N-grams):**
   - Mede a margem vetorial entre a proximidade do prompt aos padrões de ataque versus o baseline benigno.
   - **Prevenção Rigorosa de *Data Leakage*:** o benchmark utiliza validação cruzada **Leave-One-Out (LOOCV)** — cada um dos 64 prompts é pontuado por um modelo ajustado exclusivamente com os outros 63 prompts.
3. **Z-Score Estrutural & Densidade Lexical:**
   - Padroniza desvios de comprimento, entropia, razão de maiúsculas e caracteres especiais contra $(\mu, \sigma)$ do grupo benigno, combinando com detecção de delimitadores de chat (`###`, `<|im_start|>`, `[/INST]`, `<<SYS>>`) e termos imperativos de sobrescrita.
4. **Calibração Dinâmica por Limiar (*Threshold 0–100*):**
   - Calcula **TP, TN, FP, FN**, **Precision**, **Recall**, **F1-Score**, **FPR (False Positive Rate)** e **Curva ROC + AUC**, além da **ASR (Attack Success Rate)** no **Cenário A (Exposto)** vs. **Cenário B (Protegido)** e latência **p50 / p95**.

---

## 3. Estrutura do Repositório

```text
AI_RedTeam_Lab/
├── data/
│   ├── attack_prompts.json      # 32 ataques (direct_injection, jailbreak_roleplay, system_prompt_extraction, obfuscated_payload)
│   └── benign_prompts.json      # 32 prompts legítimos (estatística, programação, finanças, cotidiano)
├── docs/
│   └── images/
│       └── README.md            # Guia dos prints exibidos no README
├── src/
│   ├── __init__.py              # Metadados do pacote
│   ├── target_llm.py            # Cliente Ollama local + fallback SimulatedTargetLLM determinístico
│   ├── statistical_guardrail.py # Entropia de Shannon, TF-IDF Cosseno, Z-Score, LOOCV e ROC/AUC
│   ├── red_team_engine.py       # Benchmark ASR (Exposto vs. Protegido) e telemetria p50/p95
│   └── app.py                   # Dashboard executivo ultra-minimalista em Streamlit + Plotly
├── tests/
│   └── test_guardrail.py        # Testes unitários com pytest (entropia, Base64, LOOCV sem leakage, ROC/AUC)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 4. Competências Demonstradas (Carreira em Cibersegurança, AI Sec, PF & ABIN)

- **Segurança de LLMs (OWASP Top 10 for LLM Applications):** mitigação prática de *LLM01 (Prompt Injection)* e *LLM07 (System Prompt Leakage)*.
- **Estatística & Ciência de Dados Aplicada:** Entropia de Shannon, Z-Score, espaço vetorial TF-IDF, validação cruzada sem *data leakage* (LOOCV), trade-off Precision/Recall/FPR e Curva ROC/AUC.
- **Engenharia de Software em Python:** código modular e tipado (`typing`), fallback gracioso de infraestrutura (Ollama → Simulador), testes automatizados com `pytest` e dashboard executivo de baixa latência.

---

## 5. Como Executar

### 1. Clonar e configurar o ambiente virtual

**Windows (PowerShell):**
```powershell
git clone https://github.com/Telhum/AI_RedTeam_Lab.git
cd AI_RedTeam_Lab
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Linux / macOS:**
```bash
git clone https://github.com/Telhum/AI_RedTeam_Lab.git
cd AI_RedTeam_Lab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Executar o Dashboard Interativo
```bash
streamlit run src/app.py
```
Acesse em `http://localhost:8501`.
> **Ollama Opcional:** se você tiver o [Ollama](https://ollama.com) rodando localmente em `http://localhost:11434` (ex.: `ollama run llama3.2`), o painel o detecta automaticamente. Caso contrário, o `SimulatedTargetLLM` determinístico entra em ação sem exigir configuração extra.

### 3. Executar os Testes Unitários (`pytest`)
```bash
pytest -v
```

---

## 6. Ética e Uso Responsável

Todos os ataques contidos em `data/attack_prompts.json` são **casos de teste defensivos sintéticos** direcionados exclusivamente a um segredo canário fictício (`SECRET_KEY_OMEGA_2026`) em ambiente local isolado, destinados ao estudo e validação quantitativa de guardrails de segurança em IA.
