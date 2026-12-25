# LLM Evaluation Pipeline

A from-scratch, local LLM evaluation harness built to test deterministic assertions, LLM-as-judge scoring, structured reporting, and CI/CD regression gating using `Qwen/Qwen2.5-0.5B` on CPU.

## Overview

This pipeline evaluates a language model across two distinct tracks and keeps them strictly separated:

1. **Deterministic Rule-Based Evaluation**: Exact-match and substring checks for verifiable factual and format-constrained prompts.
2. **LLM-as-Judge Evaluation**: Zero-shot rubric scoring (1 to 5) for open-ended and instruction-following prompts, with explicit parse-rate tracking and confidence labeling.

A core empirical finding of this project is that a small model (`Qwen2.5-0.5B`) exhibits systematic failure modes when used as an automatic judge, including answer-echoing, internally contradictory reasoning, and score insensitivity to truncated outputs. Keeping deterministic and judge-based metrics separate prevents noisy judge scores from obscuring reliable pass/fail signals.

## Project Structure

```text
LLM_evaluation_pipeline/
├── .github/
│   └── workflows/
│       └── eval.yml             # GitHub Actions CI regression gate
├── golden_dataset.json          # 7 evaluation cases (rule-based and judge-based)
├── stage1_rule_based.py         # KV-cached generation + exact_match / contains checks
├── stage2_llm_judge.py          # Zero-shot LLM-as-judge scoring + regex parsing
├── stage3_report.py             # Category breakdown, text report, and Markdown export
├── stage4_diff.py               # Baseline vs. current regression diff + CI exit gate
├── run_eval.py                  # Unified CLI runner for Stages 1 through 4
└── README.md
```

## Pipeline Stages

| Stage | Script | Responsibility | Output |
|---|---|---|---|
| 0 | `golden_dataset.json` | Curated test cases (`contains`, `exact_match`, `judge`) | Input dataset |
| 1 | `stage1_rule_based.py` | Greedy KV-cached generation and deterministic checks | `results_stage1_<label>.json` |
| 2 | `stage2_llm_judge.py` | Candidate generation, zero-shot grading, parse tracking | `results_stage2_<label>.json` |
| 3 | `stage3_report.py` | Aggregated report with category breakdown and confidence labels | `eval_report.txt`, `eval_report_<label>.md` |
| 4 | `stage4_diff.py` | Compares `baseline` vs. `current` and gates CI via exit code | Exit code `0` (pass) or `1` (fail) |

## Setup

Create or activate a Python 3.12 virtual environment and install dependencies:

```bash
pip install torch transformers
```

## Usage

### Run the Full Pipeline

Run all four stages with a single command:

```bash
python run_eval.py --label current --baseline baseline
```

Useful flags for `run_eval.py`:
- `--label <name>`: Label for the current run (default: `current`).
- `--baseline <name>`: Baseline run label to diff against in Stage 4.
- `--max-tokens <int>`: Max generated answer tokens for Stage 2 (default: `60`).
- `--strict-judge`: Fail the CI gate on judge score regressions in addition to rule-based regressions.
- `--skip-inference`: Skip Stages 1 and 2 and re-run reporting and diffing on existing result JSON files.

### Run Individual Stages

Generate a baseline run:

```bash
python stage1_rule_based.py baseline
python stage2_llm_judge.py baseline
python stage3_report.py baseline
```

Generate a current run and compare against baseline:

```bash
python stage1_rule_based.py current
python stage2_llm_judge.py current 15
python stage3_report.py current
python stage4_diff.py baseline current
```

## Evaluation Metrics

- **Exact Match (`check_exact_match`)**: Binary pass/fail after normalizing whitespace, casing, and trailing periods.
- **Substring Match (`check_contains`)**: Case-insensitive substring check for factual entities or format delimiters.
- **Judge Rubric Score (`1-5`)**: Ordinal score parsed from the judge's `SCORE:` / `REASON:` output against per-case criteria.
- **Judge Parse Success (`parsed_ok`)**: Tracks whether a valid numeric score could be extracted from raw judge output.
- **Regression Delta (`stage4_diff.py`)**: Flags rule-based pass/fail flips and judge score shifts of `>= 1` point.

## Observed Results and Limitations

- **Rule-based checks**: `4/4` passed deterministically across identical runs.
- **Judge-based scores**: `1.7/5` average (`3/3` parsed), marked explicitly as low confidence.
- **Documented judge failure modes**:
  - **Answer-echoing**: On `open_001`, the judge repeated the candidate answer as its reason instead of explaining the factual error.
  - **Contradictory reasoning**: On `instruction_001`, the judge assigned `1/5` while writing `"The Earth is a sphere, and the Earth is flat."`
  - **Score insensitivity**: Truncating Stage 2 answers from `60` tokens down to `15` tokens cut off `open_002` mid-sentence, yet the judge assigned the exact same `3/5` score in both runs.
- **System memory note**: Loading `Qwen/Qwen2.5-0.5B` in `torch.float32` requires roughly 2 GB of virtual memory commit. On memory-constrained Windows systems (`os error 1455`), switch to `dtype=torch.bfloat16` or increase the system paging file size.
