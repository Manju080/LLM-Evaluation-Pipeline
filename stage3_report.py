import json
import sys
from collections import defaultdict

def get_category(item):
    return item.get("category") or item["id"].split("_")[0]

def load_results(run_label= "baseline"):
    with open(f"results_stage1_{run_label}.json") as f:
        rule_based = json.load(f)
    with open(f"results_stage2_{run_label}.json") as f:
        judge_based = json.load(f)
    return rule_based, judge_based

def generate_report(rule_based, judge_based):
    lines =[]
    lines.append("="*60)
    lines.append("EVAL_REPORT")
    lines.append("="*60)
    rb_count = len(rule_based)
    jb_count = len(judge_based)

    total_rule = len(rule_based)
    passed_rule = sum(r["passed"] for r in rule_based)
    lines.append("\n[RULE-BASED CHECKS] -- deterministic, high confidence")

    lines.append("\n[CATEGORY BREAKDOWN]")
    rule_by_cat = defaultdict(list)
    for r in rule_based:
        rule_by_cat[get_category(r)].append(r["passed"])
    for cat, outcomes in rule_by_cat.items():
        lines.append(f"  {cat} (rule):  {sum(outcomes)}/{len(outcomes)} passed")

    judge_by_cat = defaultdict(list)
    for r in judge_based:
        if r["score"] is not None:
            judge_by_cat[get_category(r)].append(r["score"])
    for cat, scores in judge_by_cat.items():
        cat_avg = sum(scores) / len(scores)
        lines.append(f"  {cat} (judge): {cat_avg:.1f}/5 avg (n={len(scores)})")
    
    lines.append(f"Passed: {passed_rule}/{total_rule}")
    for r in rule_based:
        status = "PASS" if r["passed"] else "FAIL"
        lines.append(f"  [{status}] {r['id']} ({r['type']})")

    scored = [r["score"] for r in judge_based if r["score"] is not None]
    avg_judge = sum(scored) / len(scored) if scored else 0

    lines.append("\n[JUDGE-BASED SCORES] -- ⚠️  LOW CONFIDENCE")
    lines.append("⚠️  Judge model (Qwen 0.5B) has documented reliability issues:")
    lines.append("   answer-echoing, template-copying, inconsistent reasoning.")
    lines.append("   Treat these scores as ROUGH SIGNAL, not ground truth.")
    lines.append(f"Average score: {avg_judge:.1f}/5 (n={len(scored)})")
    for r in judge_based:
        flag = "" if r["parsed_ok"] else " ⚠️  PARSE FAILED"
        lines.append(f"  {r['id']}: {r['score']}/5{flag} -- {r['reason'][:60]}")

    lines.append("\n" + "="*60)
    lines.append("SUMMARY")
    lines.append("="*60)
    lines.append(f"Rule-based(trustworthy):  {passed_rule}/{total_rule} passed")
    lines.append(f"Judge-based (low confidence, needs human spot-check): {avg_judge:.1f}/5 avg")

    return "\n".join(lines)

def generate_markdown_report(rule_based, judge_based, run_label):
    total_rule = len(rule_based)
    passed_rule = sum(r["passed"] for r in rule_based)
    scored = [r["score"] for r in judge_based if r["score"] is not None]
    avg_judge = sum(scored)/len(scored) if scored else 0

    md = [
        f"# Eval Report (`{run_label}`)",
        "",
        "## Summary",
        f"- **Rule-based (high confidence):** {passed_rule}/{total_rule} passed",
        f"- **Judge-based (LOW CONFIDENCE):** {avg_judge:.1f}/5 avg (n={len(scored)})",
        "",
        "## Rule-Based Checks",
        "| ID | Category | Type | Status |",
        "|---|---|---|---|",
    ]
    for r in rule_based:
        status = "PASS" if r["passed"] else "FAIL"
        md.append(f"| `{r['id']}` | {get_category(r)} | {r['type']} | {status} |")

    md += [
        "",
        "## Judge-Based Scores (Low Confidence)",
        "| ID | Category | Score | Parsed | Reason Preview |",
        "|---|---|---|---|---|",
    ]
    for r in judge_based:
        reason_preview = r["reason"][:60].replace("|", "/")
        md.append(
            f"| `{r['id']}` | {get_category(r)} | {r['score']}/5 | {r['parsed_ok']} | {reason_preview} |"
        )

    return "\n".join(md)

if __name__ == "__main__":
    run_label = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    rule_based, judge_based = load_results(run_label)
    report = generate_report(rule_based, judge_based)
    print(report)

    with open("eval_report.txt", "w", encoding="utf-8") as f:
        f.write(report)
    print("\nFull report saved to eval_report.txt")

    md_report = generate_markdown_report(rule_based, judge_based, run_label)
    md_filename = f"eval_report_{run_label}.md"
    with open(md_filename, "w", encoding="utf-8") as f:
        f.write(md_report)
    print(f"Markdown report saved to {md_filename}")
