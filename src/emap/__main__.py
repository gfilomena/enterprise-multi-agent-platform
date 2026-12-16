"""Command line entry point: `uv run python -m emap "your question"`."""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from collections.abc import Sequence

from emap.application import RunResult, build_run_service
from emap.config import Settings
from emap.observability import JsonFormatter


def format_report(result: RunResult) -> str:
    r = result.report
    lines = [f"run: {result.run_id}", "", r.summary, ""]
    if r.claims:
        lines.append("Claims:")
        lines += [f"  - {c.statement}  [{', '.join(c.evidence_ids)}]" for c in r.claims]
    verdict = {True: "approved", False: "NOT approved", None: "no review"}[r.approved]
    lines.append(f"Review: {verdict} after {r.iterations} revision(s)")
    if r.open_issues:
        lines.append("Open issues:")
        lines += [f"  - [{f.severity.value}] {f.description}" for f in r.open_issues]
    if r.failed_tasks:
        lines.append(f"Failed tasks: {', '.join(r.failed_tasks)}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="emap", description="Run the multi-agent platform.")
    parser.add_argument("request", nargs="?", help="the question or task")
    parser.add_argument("--resume", metavar="RUN_ID", help="resume an interrupted run")
    parser.add_argument("--run-id", help="id for a new run (default: random)")
    parser.add_argument("--verbose", action="store_true", help="JSON logs on stderr")
    args = parser.parse_args(argv)
    if not args.request and not args.resume:
        parser.error("give a request, or --resume RUN_ID")

    if args.verbose:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonFormatter())
        logging.getLogger("emap").addHandler(handler)
        logging.getLogger("emap").setLevel(logging.INFO)

    settings = Settings()
    if settings.llm_provider == "demo":
        print(
            "[DEMO MODE] canned answers, no API calls, no cost. "
            "Use EMAP_LLM_PROVIDER=anthropic for the real model.\n",
            file=sys.stderr,
        )
    service = build_run_service(settings)
    if args.resume:
        result = asyncio.run(service.resume(args.resume))
    else:
        result = asyncio.run(service.run(args.request, args.run_id))
    print(format_report(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
