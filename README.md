# Enterprise Multi-Agent Platform

Piattaforma enterprise per orchestrare agenti AI multipli (Claude) con governance, osservabilità e controllo degli accessi.

## Stato
🚧 Fase DEFINE — vedi [docs/SPEC.md](docs/SPEC.md).

## Sviluppo
```bash
uv sync
uv run pytest -q && uv run ruff check . && uv run mypy src tests
```
Architettura: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

## Modalità demo (predefinita, costo zero)
Senza configurazione il sistema usa un modello e una ricerca finti: nessuna chiamata di rete,
nessun costo, risposte di esempio. Serve per sviluppare e mostrare il flusso completo.
Per usare il modello vero: `EMAP_LLM_PROVIDER=anthropic`.

## Esecuzione con Claude
```bash
uv run python -m emap "la tua domanda"        # nuova esecuzione, stampa il report
uv run python -m emap --resume <RUN_ID>       # riprende un'esecuzione interrotta
uv run python -m emap --verbose "..."         # log JSON su stderr
```
Credenziali: `ant auth login` (accesso dal browser con un account Claude Console) oppure la
variabile `ANTHROPIC_API_KEY`. Ogni esecuzione chiama l'API e **costa**: i limiti sono in
`EMAP_TOKEN_BUDGET`, `EMAP_MAX_ITERATIONS`, `EMAP_MAX_CONCURRENCY`. Il modello si cambia con
`EMAP_LLM_MODEL` (default `claude-opus-5-5`). Per la persistenza su disco:
`EMAP_CHECKPOINT_URL=sqlite:///runs.db`.

## Licenza
MIT, vedi [LICENSE](LICENSE). Chi riusa il codice deve mantenere la nota di copyright e il testo della licenza.
