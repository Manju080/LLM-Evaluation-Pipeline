import argparse
import subprocess
import sys

def run_step(name,cmd):
    print(f"\n{'='*60}")
    print(f"RUNNING: {name}")
    print(f"CMD: {''.join(cmd)}")
    print("="*60)

    result = subprocess.run(cmd)
    if result.returncode != 0:
        print(f"\n[PIPELINE FAILED] '{name}' exited with code {result.returncode}")
        sys.exit(result.returncode)

def main():
    parser = argparse.ArgumentParser(description="Run full LLM evaluation pipeline.")
    parser.add_argument("--label", default="current", help="Label for this evaluation run")
    parser.add_argument("--baseline", default=None, help="Baseline label to diff against (runs Stage 4)")
    parser.add_argument("--max-tokens", type=int, default=60, help="Max answer tokens for Stage 2")
    parser.add_argument("--strict-judge", action="store_true", help="Fail CI gate on judge regressions too")
    parser.add_argument("--skip-inference", action="store_true", help="Skip Stages 1 & 2 (use existing JSONs)")
    args = parser.parse_args()

    py = sys.executable

    if not args.skip_inference:
        run_step("Stage 1: Rule-Based Eval", [py, "stage1_rule_based.py", args.label])
        run_step("Stage 2: LLM-as-Judge Eval", [py, "stage2_llm_judge.py", args.label, str(args.max_tokens)])

    run_step("Stage 3: Report Generation", [py, "stage3_report.py", args.label])

    if args.baseline:
        diff_cmd = [py, "stage4_diff.py", args.baseline, args.label]
        if args.strict_judge:
            diff_cmd.append("--strict-judge")
        run_step("Stage 4: Regression Diff & CI Gate", diff_cmd)

    print("\n[PIPELINE COMPLETE] All requested stages succeeded.")


if __name__ == "__main__":
    main()
