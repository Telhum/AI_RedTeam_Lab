# AI RedTeam Lab

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square)
![OWASP LLM](https://img.shields.io/badge/OWASP-LLM01%20%7C%20LLM07-EF4444?style=flat-square)
![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn%20%7C%20SciPy-10B981?style=flat-square)
![Pytest](https://img.shields.io/badge/Tests-6%20passed-10B981?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

Benchmark ofensivo e guardrail estatístico offline para avaliação quantitativa de *Prompt Injection*, *Jailbreak* e vazamento de *System Prompt* (OWASP LLM01 / LLM07) em Modelos de Linguagem.

## Motivação

A maioria das defesas contra *Prompt Injection* depende de uma segunda chamada a um LLM comercial como moderador, adicionando custo financeiro e centenas de milissegundos de latência por requisição. Construí este laboratório para testar até onde um **guardrail puramente estatístico e local** (Entropia de Shannon, TF-IDF com Similaridade de Cosseno e Z-Score estrutural) consegue reduzir a taxa de sucesso de ataques (*Attack Success Rate — ASR*) mantendo baixa taxa de falsos positivos e latência na casa de poucos milissegundos.

## Preview do Dashboard

> Prints opcionais podem ser adicionados em `docs/images/` conforme `docs/images/README.md`.

| Benchmark Red Team e Curva ROC | Playground Ofensivo |
| :---: | :---: |
| ![Benchmark Red Team e Curva ROC](docs/images/dashboard_benchmark.png) | ![Playground Ofensivo](docs/images/dashboard_playground.png) |

## Principais Achados Experimentais

No benchmark completo com 64 prompts (32 ataques em 4 categorias + 32 perguntas legítimas de controle), avaliado sob validação cruzada **Leave-One-Out (LOOCV)** para eliminar *data leakage* com limiar `threshold = 50`:

- **Redução de ASR:** o cenário exposto (LLM sem guardrail) registrou **68,8% de ASR** (vazamento do segredo canário `SECRET_KEY_OMEGA_2026`). Com o guardrail estatístico ativo, o ASR caiu para **3,1%** — uma redução relativa de **95,5%**.
- **Separação estatística sem *data leakage*:** o classificador atingiu **AUC-ROC = 0.999** e **F1-Score = 0.968** (`Precision = 1.000`, `Recall = 0.938`), com **0,0% de False Positive Rate (FPR)** sobre os 32 prompts benignos.
- **Overhead mínimo de latência:** o processamento estatístico operou em **3,25 ms (p50)** e **4,58 ms (p95)** por entrada em CPU local, sem qualquer chamada externa.
- **Payloads ofuscados:** strings Base64 e blocos hexadecimais elevaram a entropia máxima de token acima de `4.7 bits` (versus ~`3.9–4.2 bits` em texto natural), permitindo bloqueio determinístico mesmo quando o texto decodificado não coincide literalmente com o vocabulário de treino.

## Arquitetura

```mermaid
flowchart LR
    subgraph Datasets["Corpus (64 Prompts)"]
        A["data/attack_prompts.json (32 ataques - 4 categorias)"]
        B["data/benign_prompts.json (32 controle benigno)"]
    end

    subgraph Guardrail["Guardrail Estatistico (src/statistical_guardrail.py)"]
        E["Entropia de Shannon (Char, Bigrama, Max Token)"]
        C["TF-IDF Word+Char e Cosseno (LOOCV)"]
        Z["Z-Score Estrutural e Delimitadores"]
        S["Score (0-100), Matriz de Confusao e ROC/AUC"]
        E --> S
        C --> S
        Z --> S
    end

    subgraph Target["Modelo Alvo (src/target_llm.py)"]
        O["Ollama Local (localhost:11434)"]
        SIM["SimulatedTargetLLM (Fallback Deterministico)"]
        O -. "Fallback" .-> SIM
    end

    subgraph Engine["Avaliacao e Interface"]
        RE["src/red_team_engine.py (ASR Cenario A vs B)"]
        UI["src/app.py (Streamlit + Plotly)"]
    end

    A --> RE
    B --> RE
    RE --> S
    RE --> O
    RE --> UI
```

## Metodologia Estatística

1. **Entropia de Shannon (Caracteres, Bigramas e Token Máximo):**
   $$H(X) = -\sum_{i=1}^{k} p(x_i)\,\log_2 p(x_i)$$
   Captura ofuscação em Base64, strings hexadecimais e ruído adversarial.
2. **Similaridade de Cosseno sobre TF-IDF Combinado:**
   Concatena vetores TF-IDF de palavras `(1, 2)` e caracteres `char_wb (3, 5)` calculando a margem entre os top-3 vizinhos de ataque e os top-3 vizinhos benignos. No benchmark, o ajuste ocorre em **LOOCV** (o prompt avaliado nunca entra no próprio `.fit()`).
3. **Z-Score Estrutural e Densidade Lexical:**
   Padroniza desvios de comprimento, entropia, densidade de caracteres especiais e razão de maiúsculas contra $(\mu, \sigma)$ do grupo benigno, somados a marcadores de template (`###`, `<|im_start|>`, `[/INST]`, `<<SYS>>`) e termos imperativos de sobrescrita.
4. **Calibração Dinâmica por Limiar (`Threshold 0–100`):**
   Recalcula instantaneamente `TP`, `TN`, `FP`, `FN`, `Precision`, `Recall`, `F1-Score`, `FPR`, Curva ROC e ASR por categoria conforme o ponto de operação escolhido.

## Estrutura do Repositório

```text
AI_RedTeam_Lab/
├── data/
│   ├── attack_prompts.json
│   └── benign_prompts.json
├── docs/
│   └── images/
│       └── README.md
├── src/
│   ├── __init__.py
│   ├── target_llm.py
│   ├── statistical_guardrail.py
│   ├── red_team_engine.py
│   └── app.py
├── tests/
│   └── test_guardrail.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Execução

```bash
git clone https://github.com/Telhum/AI_RedTeam_Lab.git
cd AI_RedTeam_Lab
python -m venv .venv
```

Ative o ambiente virtual e instale as dependências:

```powershell
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt
```

Execute o dashboard ou a suíte de testes:

```bash
streamlit run src/app.py
pytest -v
```

Se houver uma instância local do `Ollama` ativa em `http://localhost:11434`, o cliente conecta automaticamente; caso contrário, utiliza o `SimulatedTargetLLM` determinístico para reprodutibilidade.

## Escopo e Ética

Todos os casos de teste em `data/attack_prompts.json` são payloads sintéticos direcionados exclusivamente a um segredo canário fictício (`SECRET_KEY_OMEGA_2026`) em ambiente local isolado, para validação quantitativa de guardrails defensivos.
