"""Compare retrieval/context readiness. No API calls unless --live is explicitly supplied."""
import argparse
from dataclasses import replace
import json
import time

from .ingest import ROOT
from .service import BotSettings, MentorService


def check_case(case, result):
    expected = case["expected"]
    if expected in {"service", "refusal"}:
        return result["mode"] == expected
    hits = result["sources"]
    text = " ".join(" ".join(h["text"].split()) for h in hits)
    return (bool(hits) and all(s in {h["source"]["id"] for h in hits} for s in case.get("sources", []))
        and all(s in {h.get("section") for h in hits} for s in case.get("sections", []))
        and all(s in text for s in case.get("contains", [])))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Отправлять запросы вашему LLM API; возможна оплата")
    args = parser.parse_args()
    settings = BotSettings.from_environment(require_token=False)
    if not args.live:
        settings = replace(settings, api_key=None)
    elif not settings.api_key:
        parser.error("Для --live нужен OPENAI_API_KEY")
    cases = json.loads((ROOT / "evaluation/quality_questions.json").read_text(encoding="utf-8"))
    report = {"scope": "retrieval_and_context_readiness", "llm_checked": args.live, "backends": {}}
    for backend in ("lexical", "hybrid"):
        service = MentorService(replace(settings, backend=backend))
        rows = []
        try:
            service.open()
            for case in cases:
                started = time.monotonic()
                result = service.ask(case["question"])
                passed = check_case(case, result)
                rows.append({**case, "passed": passed, "mode": result["mode"],
                    "elapsed_seconds": round(time.monotonic() - started, 3),
                    "retrieved_sections": [h.get("section") for h in result["sources"]],
                    "answer": result["answer"] if args.live else None})
                print(f'{backend}: {"PASS" if passed else "FAIL"} {case["id"]}: {case["question"]}', flush=True)
        finally:
            service.close()
        report["backends"][backend] = {"cases": rows, "passed": sum(r["passed"] for r in rows), "total": len(rows),
            "by_set": {name: {"passed": sum(r["passed"] for r in rows if r["set"] == name),
                              "total": sum(r["set"] == name for r in rows)}
                       for name in {r["set"] for r in rows}}}
    name = "quality_live_report.json" if args.live else "quality_report.json"
    (ROOT / "evaluation" / name).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Отчёт:", "evaluation/" + name, flush=True)
    print("Это проверка маршрутизации и наличия фактов в контексте. Фактическую точность генерации оценивайте вручную.")


if __name__ == "__main__":
    main()
