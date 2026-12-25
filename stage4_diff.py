import json
import sys

def load_run(stage, label):
    with open(f"results_stage{stage}_{label}.json") as f:
        return json.load(f)

def diff_rule_based(baseline,current):
    baseline_by_id = {r["id"]: r for r in baseline}
    current_by_id = {r["id"]: r for r in current}

    changes = []
    has_regression = False
    for id_, base_r in baseline_by_id.items():
        cur_r = current_by_id.get(id_)
        if cur_r is None:
            changes.append(f"  ⚠️  {id_}: missing from current run")
            has_regression = True
            continue
        if base_r["passed"] != cur_r["passed"]:
            if base_r["passed"]:
                direction = "REGRESSION (was passing, now failing)"
                has_regression = True
            else:
                direction = "IMPROVEMENT (was failing, now passing)"
            
            changes.append(f"  {id_}: {direction}")
    return changes,has_regression

def diff_judge_based(baseline, current, threshold=1):
    baseline_by_id = {r["id"]: r for r in baseline}
    current_by_id = {r["id"]: r for r in current}

    changes = []
    has_regression = False
    for id_, base_r in baseline_by_id.items():
        cur_r = current_by_id.get(id_)
        if cur_r is None or base_r["score"] is None or cur_r["score"] is None:
            continue
        diff = cur_r["score"] - base_r["score"]
        if abs(diff) >= threshold:
            if diff>0:
                direction = "IMPROVED"
            else:
                direction = "REGRESSED"
                has_regression = True
            changes.append(f"  {id_}: {direction} ({base_r['score']} -> {cur_r['score']})")
    return changes, has_regression


if __name__ == "__main__":
    baseline_label = sys.argv[1] if len(sys.argv) > 1 else "baseline"
    current_label = sys.argv[2] if len(sys.argv) > 2 else "current"

    rule_baseline = load_run(1, baseline_label)
    rule_current = load_run(1, current_label)
    judge_baseline = load_run(2, baseline_label)
    judge_current = load_run(2, current_label)

    print(f"Comparing '{baseline_label}' -> '{current_label}'\n")

    print("[RULE-BASED CHANGES]")
    rule_changes, rule_regressed = diff_rule_based(rule_baseline, rule_current)
    if rule_changes:
        for c in rule_changes:
            print(c)
    else:
        print("  No changes -- all rule-based results identical.")

    print("\n[JUDGE-BASED CHANGES] (score shift >= 1 point)")
    judge_changes, judge_regressed = diff_judge_based(judge_baseline, judge_current)
    if judge_changes:
        for c in judge_changes:
            print(c)
    else:
        print("  No changes >= 1 point -- treat with caution given judge noise/unreliability.")
    strict_judge = "--strick-judge" in sys.argv
    if rule_regressed or (strict_judge and judge_regressed):
        print("\n[CI GATE] FAILED: Regression detected.")
        sys.exit(1)
    print("\n[CI GATE] PASSED: No blocking regressions.")
    sys.exit(0)