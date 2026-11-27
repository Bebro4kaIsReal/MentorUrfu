"""Small retrieval smoke set; this does not measure LLM correctness."""
import json
from .ingest import ROOT
from .index import KnowledgeIndex


def main():
    index = KnowledgeIndex()
    try:
        index.validate()
        report = []
        for case in json.loads((ROOT / "evaluation/questions.json").read_text(encoding="utf-8")):
            hits = index.search(case["question"])
            actual = [h["source"]["id"] for h in hits]
            passed = case["source"] in actual if case["source"] else not actual
            if case.get("contains"):
                passed = passed and any(case["contains"] in h["text"] for h in hits)
            report.append({**case, "retrieved": actual, "passed": passed})
            print(f'{"PASS" if passed else "FAIL"} {case["question"]}')
        output = {"passed": sum(r["passed"] for r in report), "total": len(report), "cases": report}
        (ROOT / "evaluation/report.json").write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f'{output["passed"]}/{output["total"]}. Подробности: evaluation/report.json')
    finally:
        index.client.close()


if __name__ == "__main__":
    main()
