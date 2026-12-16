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

## Licenza
MIT, vedi [LICENSE](LICENSE). Chi riusa il codice deve mantenere la nota di copyright e il testo della licenza.
