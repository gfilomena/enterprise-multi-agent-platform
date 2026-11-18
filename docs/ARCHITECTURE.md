# Architettura — Enterprise Multi-Agent Platform (proposta, v0.1)

Stato: **in attesa di approvazione**. Nessun codice applicativo fino al via libera.
Stack: Python 3.12, LangGraph, Pydantic v2, pytest. Dopo: FastAPI, PostgreSQL.

---

## 1. Visione d'insieme

Pattern: **Supervisor (hub-and-spoke)** implementato come un grafo LangGraph.
Un solo agente ha visione globale (Supervisor); gli specialisti sono "lavoratori" con un contratto stretto: ricevono un task tipizzato, restituiscono un risultato tipizzato.

```
                    ┌─────────────────────────────────────────┐
 richiesta utente → │  plan  →  dispatch ──┬─► research ─┐    │
                    │   ▲         (Send)   ├─► research ─┤    │
                    │   │                  └─► analysis ─┘    │
                    │   │                         │ (barrier) │
                    │   │                      collect        │
                    │   │                         │           │
                    │   │                      review         │
                    │   │                         │           │
                    │   └────── evaluate ◄────────┘           │
                    │              │ ok / budget esaurito     │
                    │           finalize → ReportFinale       │
                    └─────────────────────────────────────────┘
```

Livelli (le dipendenze vanno solo verso il basso):

| Livello | Contenuto | Dipende da |
|---|---|---|
| **API** (futuro) | FastAPI: avvia run, stream eventi, leggi report | application |
| **Application** | `RunService`: crea run, invoca il grafo, gestisce thread_id/cancellazione | orchestration |
| **Orchestration** | Grafo supervisor, routing, fan-out, cicli di revisione | agents, domain |
| **Agents** | Research / Analysis / Reviewer: prompt + tool + output schema | tools, llm, domain |
| **Tools & LLM adapters** | Web search, fetch, client LLM dietro interfaccia | domain |
| **Infrastructure** | Checkpointer Postgres, tracing, config, secret | — |
| **Domain** | Modelli Pydantic: `Plan`, `TaskSpec`, `AgentResult`, `Finding`, `Report` | nessuno |

Regola chiave: **il dominio non importa LangGraph**. Il framework è un dettaglio di orchestrazione, così i modelli e gli agenti restano testabili e sostituibili.

## 2. Ruolo di ogni componente

- **Supervisor** (3 nodi, non uno solo):
  - `plan`: interpreta la richiesta e produce un `Plan` strutturato (lista di `TaskSpec` con `id`, `agent`, `goal`, `depends_on`, `acceptance_criteria`). Un LLM con output strutturato.
  - `dispatch`: logica **deterministica** (niente LLM): calcola i task "pronti" (dipendenze soddisfatte) e li lancia in parallelo.
  - `evaluate`: decide se serve altro lavoro (nuovi task, correzioni richieste dal reviewer) o se chiudere. Combina un giudizio LLM con **regole dure** (budget, max iterazioni).
  - `finalize`: assembla il `Report` finale.
  - Perché separarli: la parte che decide con l'LLM è piccola e verificabile; il resto è codice normale, testabile senza LLM.
- **Research Agent**: riceve un `TaskSpec`, usa tool esterni (search, fetch), restituisce `ResearchResult` con **fonti citate**. Mai conclusioni, solo evidenze.
- **Analysis Agent**: riceve evidenze (non il web), cerca pattern, confronti, sintesi; nessun accesso a tool esterni. Restituisce `AnalysisResult` con claim collegati alle evidenze.
- **Reviewer Agent**: verifica claim vs evidenze, rileva contraddizioni e lacune, restituisce `ReviewResult` con `verdict` e `Finding[]` azionabili (`severity`, `task_id` da rifare, `suggestion`).
- **Tool layer**: funzioni tipizzate con allowlist per agente (Research ha search/fetch, gli altri no).
- **LLM adapter**: interfaccia unica `ChatModel` creata da una factory configurabile; permette fake deterministici nei test e cambio provider.
- **Checkpointer**: salva lo stato a ogni superstep (in-memory all'inizio, Postgres poi).
- **Observability**: tracing per run/nodo/chiamata LLM (LangSmith o OpenTelemetry), log strutturati con `run_id` e `task_id`.

## 3. Come comunicano gli agenti

**Mai direttamente tra loro.** Tutta la comunicazione passa dal Supervisor tramite lo stato condiviso e messaggi tipizzati:

- Supervisor → agente: `TaskSpec` (obiettivo, input necessari, criteri di accettazione, vincoli).
- Agente → Supervisor: `AgentResult` (output strutturato + metadati: token, durata, errori).
- Il Reviewer non "parla" all'Analysis: produce `Finding` che il Supervisor trasforma in nuovi `TaskSpec` (correzione).

Perché non chat libera tra agenti: costi e latenza esplosivi, comportamento non deterministico, impossibile validare e tracciare. I contratti Pydantic rendono ogni scambio verificabile (e testabile con fixture).

## 4. Gestione dello stato condiviso

Due livelli, volutamente distinti:

1. **Stato globale del grafo** (`SupervisorState`, Pydantic o TypedDict con reducer): `request`, `plan`, `results: dict[task_id, AgentResult]`, `findings`, `iteration`, `budget` (token/costo/tempo residui), `errors`, `report`.
2. **Input privato del worker**: ogni worker riceve **solo** il suo `TaskSpec` + gli input dichiarati, non l'intero stato. Vantaggi: contesto piccolo (meno costo, meno distrazione), isolamento di sicurezza (un tool output ostile non vede la richiesta completa), testabilità.

Punti chiave:
- **Reducer**: quando più nodi scrivono la stessa chiave in parallelo serve una regola di fusione (es. merge per `task_id`). Senza reducer LangGraph solleva errore o sovrascrive: è il cuore della correttezza del parallelismo.
- **Stato esplicito e minimo**: niente lista di messaggi come "stato universale"; i messaggi LLM restano locali al worker.
- **Immutabilità per convenzione**: i nodi restituiscono *update parziali*, non mutano lo stato.
- **Checkpointing**: `thread_id = run_id`; abilita resume dopo crash, time-travel per debug, e (futuro) human-in-the-loop con `interrupt`.

## 5. Esecuzione parallela

Meccanismo: **Send API** (map-reduce dinamico) + modello a *superstep* di LangGraph.

1. `dispatch` calcola i task pronti dal DAG di `depends_on`.
2. Ritorna una lista di `Send("research_worker", task_i)`: LangGraph esegue i worker **nello stesso superstep**, in concorrenza (async).
3. Ogni worker scrive il suo `AgentResult` → i reducer li fondono nello stato.
4. **Barrier**: il superstep termina quando tutti hanno finito; solo allora si passa a `collect`/`evaluate`.
5. Il ciclo si ripete finché non ci sono più task pronti: i task dipendenti partono nell'onda successiva.

Controlli di produzione: limite di concorrenza (`max_concurrency`), timeout per task, **fallimento parziale** (un task fallito non butta giù gli altri: viene marcato `failed` e `evaluate` decide se rifare/ignorare), budget globale.

Nota: il parallelismo è di I/O (chiamate LLM/HTTP), quindi `asyncio` basta; nessun multiprocessing.

## 6. Trade-off e alternative

| Decisione | Scelta | Alternativa | Perché |
|---|---|---|---|
| Topologia | Supervisor hub-and-spoke | Swarm/peer handoff; gerarchia multilivello | Controllo, tracciabilità, budget centralizzati; swarm più flessibile ma meno prevedibile. Gerarchia solo se i worker diventano troppi |
| Decisioni del supervisor | Ibrido LLM + regole | Tutto LLM | Il LLM giudica la qualità, il codice garantisce terminazione e costi |
| Stato | Pydantic (validazione) | TypedDict (più leggero, nativo) | Validazione ai confini + contratti; costo minimo. Possibile TypedDict per lo stato interno e Pydantic per i payload |
| Orchestrazione | LangGraph | asyncio puro; CrewAI; AutoGen; Agents SDK | LangGraph dà checkpoint, cicli, fan-out, interrupt, streaming. Il costo: dipendenza e curva di apprendimento |
| Output | Structured output + validazione + retry | Parsing testo libero | Fallimenti rilevabili e riparabili |
| Loop reviewer | Max N iterazioni | Fino a "soddisfatto" | Evita cicli infiniti e costi illimitati |
| Worker | Funzioni/subgraph per agente | Un nodo gigante per agente | Subgraph se l'agente ha cicli ReAct interni; funzione semplice se one-shot |
| Persistenza | Checkpointer + tabelle di dominio separate | Solo checkpoint | Il checkpoint è per il runtime, i report/audit vanno in tabelle interrogabili |

**Errori e retry**: retry con backoff solo su errori transitori (rate limit, timeout) a livello di nodo (`RetryPolicy`); errori di validazione dell'output → 1-2 tentativi con feedback all'LLM; errori permanenti → task `failed`, mai eccezione che uccide il run.

**Sicurezza by design**: tool output = dato non fidato (prompt injection) → mai trattato come istruzione, delimitato e validato; allowlist tool per agente; fetch con protezione SSRF e limite dimensione; segreti solo da env/secret manager; budget hard (token, costo, tempo, iterazioni); redazione PII nei log; nessuna esecuzione di codice dagli output LLM.

## 7. Struttura cartelle proposta

```
enterprise-multi-agent-platform/
├── pyproject.toml            # uv/hatch, ruff, mypy strict, pytest
├── .env.example
├── docs/                     # SPEC, ARCHITECTURE, ADR/
├── src/emap/
│   ├── domain/               # modelli Pydantic puri (Plan, TaskSpec, AgentResult, Finding, Report)
│   ├── config/               # settings tipizzati (pydantic-settings)
│   ├── llm/                  # interfaccia ChatModel, factory, fake per test
│   ├── tools/                # web_search, fetch_url, registry + allowlist
│   ├── agents/
│   │   ├── research/         # prompt.py, agent.py, schemas.py
│   │   ├── analysis/
│   │   └── reviewer/
│   ├── orchestration/
│   │   ├── state.py          # SupervisorState + reducer
│   │   ├── supervisor/       # plan, dispatch, evaluate, finalize
│   │   ├── graph.py          # costruzione e compilazione del grafo
│   │   └── policies.py       # retry, timeout, budget
│   ├── application/          # RunService (futuro entry per FastAPI)
│   ├── persistence/          # checkpointer factory, repository (poi Postgres)
│   ├── observability/        # logging strutturato, tracing
│   └── api/                  # FastAPI (milestone successiva)
└── tests/
    ├── unit/                 # dominio, dispatch, reducer, policy (senza LLM)
    ├── integration/          # grafo con LLM fake
    └── evals/                # dataset e metriche qualitative (opzionale, marcati)
```

## 8. Prime cinque milestone

1. **Fondamenta e dominio**: tooling (uv, ruff, mypy, pytest, CI), config, modelli Pydantic, interfaccia LLM con fake. *Done = test del dominio verdi, type-check strict.*
2. **Un agente + grafo minimo**: Research Agent con tool finto, grafo `plan → research → finalize` su LLM fake. Introduce stato, nodi, edge. *Done = run end-to-end deterministico in test.*
3. **Supervisor completo e parallelismo**: DAG di task, `dispatch` con `Send`, reducer, barrier, fallimento parziale, budget. *Done = test che dimostrano esecuzione concorrente e ordine delle dipendenze.*
4. **Analysis + Reviewer e ciclo di revisione**: ciclo `evaluate` con max iterazioni, Finding → nuovi task, report strutturato finale. *Done = scenario con contraddizione che innesca una revisione.*
5. **Robustezza e osservabilità**: retry/timeout, checkpointer (SQLite poi Postgres), resume dopo crash, tracing, hardening di sicurezza (injection, SSRF). *Done = test di resume e di fallimenti iniettati.*

Dopo: API FastAPI con streaming, persistenza dei report, auth, evals.

## 9. LangGraph vs chiamate LLM sequenziali

Una sequenza di chiamate è una funzione che chiama `llm()` dopo `llm()`: il flusso è nel tuo codice, lo stato nelle variabili locali, se crasha riparti da zero.

LangGraph rende il flusso un **dato**: grafo con stato esplicito.
- **Cicli e routing condizionale** dichiarati (il loop reviewer è un edge, non un `while` nascosto).
- **Fan-out/fan-in** dinamico con reducer sicuri.
- **Checkpoint** a ogni passo: resume, replay, time-travel, human-in-the-loop.
- **Streaming** di eventi per nodo/token.
- **Osservabilità**: ogni nodo è un'unità tracciabile.
- **Testabilità**: puoi testare un nodo o l'instradamento isolatamente.

Costo: più concetti e un framework. Se il processo fosse lineare e a 3 passi fissi, le chiamate sequenziali sarebbero la scelta giusta; il grafo si ripaga con cicli, parallelismo, durabilità e controllo.

---

## Decisioni aperte (da confermare)
1. Provider LLM (es. Claude via `langchain-anthropic`) e modello.
2. Tool di ricerca per il Research Agent (es. Tavily, Brave, SerpAPI) o solo fetch di URL.
3. Gestore pacchetti (consiglio `uv`) e versione Python (3.12).
4. Stato come Pydantic o TypedDict.
5. Tracing: LangSmith o OpenTelemetry.
