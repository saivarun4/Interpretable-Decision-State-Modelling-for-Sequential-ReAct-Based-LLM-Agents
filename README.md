# Interpretable Decision-State Modelling for Sequential ReAct Agents

A preliminary mock-tool study of whether structured, source-tagged decision states help Qwen3 tool-using agents detect and avoid evidence/action inconsistencies.

## What is in this repository

```text
.
├── README.md
├── pyproject.toml
├── requirements.txt
├── .github/workflows/tests.yml       # CI for the local unit suite
├── src/
│   └── decision_state_pilot/
│       ├── __init__.py
│       ├── run_pilot.py             # Pydantic schemas, tasks, policy benchmark
│       ├── run_qwen_pilot.py        # scripted-trace Qwen3 comparison
│       └── run_langgraph_react.py   # LangGraph tool-calling Qwen3 agent
├── results/
│   ├── deterministic/               # non-LLM policy harness
│   ├── scripted_trace/              # one-shot Qwen3 runs over supplied tool traces
│   └── langgraph/
│       ├── full/                    # full 28-task-per-condition runs
│       └── exploratory/             # earlier seven-task subsets
├── reports/
│   ├── pilot_report.md
│   └── technical_audit_report.md
└── tests/
    └── test_decision_state_pilot.py
```

The LangGraph runner is the iterative tool-calling ReAct implementation. The scripted-trace runner is a separate one-shot action-selection comparison and should not be described as ReAct. The deterministic runner is a policy/harness check, not an LLM experiment.

## Study at a glance

- **Tasks:** 28 hand-authored mock logistics tasks: four clean controls and four examples in each of six seeded-fault categories.
- **Conditions:** baseline, state-observation, and validator-guided.
- **Models in saved experiments:** Qwen3-0.6B, 1.7B, and 4B through local Ollama. Qwen3-8B was not run.
- **LangGraph experiment:** 252 task-condition-model records (28 tasks × 3 conditions × 3 model sizes), one seed schedule.
- **Decision state:** Pydantic objective, source-tagged evidence, constraints, and rule-generated uncertainty flags.
- **Important qualification:** the guided validator reads authoritative mock task values. Its outcomes are evidence about an external gate in this mock harness, not proof that the decision state intrinsically controls model actions.

Read [the pilot report](reports/pilot_report.md) for the study summaries and [the technical audit](reports/technical_audit_report.md) for detailed implementation, quantitative analysis, limitations, and reproducibility notes.

## Setup

Requirements: Python 3.12 or newer and, for model runs, a local [Ollama](https://ollama.com/) service with a supported Qwen3 model pulled.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

The dependency pins are declared in `pyproject.toml`; `requirements.txt` installs this project in editable mode.

## Run the deterministic benchmark

```powershell
python -m decision_state_pilot.run_pilot --seed 20261206
```

Outputs are written to `results/deterministic/`. Running the benchmark replaces those result files.

## Run the scripted-trace Qwen3 comparison

Start Ollama and pull the chosen model, for example:

```powershell
ollama pull qwen3:1.7b
python -m decision_state_pilot.run_qwen_pilot --model qwen3:1.7b --host http://127.0.0.1:11434 --seed 20261206
```

Outputs are written to `results/scripted_trace/`. This runner presents the complete mock-tool trace in one prompt; the model does not select or call tools.

## Run the LangGraph ReAct tool-calling experiment

```powershell
ollama pull qwen3:0.6b
python -m decision_state_pilot.run_langgraph_react --model qwen3:0.6b --seed 20261206

ollama pull qwen3:1.7b
python -m decision_state_pilot.run_langgraph_react --model qwen3:1.7b --seed 20261206 --output-tag full28-seed20261206

ollama pull qwen3:4b
python -m decision_state_pilot.run_langgraph_react --model qwen3:4b --seed 20261206 --output-tag full28-seed20261206
```

Outputs are written to `results/langgraph/full/`. The `--output-tag` option preserves separate runs; `--resume` can continue a partial run when model, seed, task count, and tag match. Do not overwrite the retained results unless that is intended.

## Run tests

```powershell
python -m unittest discover -s tests -v
```

Tests cover task construction, state flags, ground-truth action rules, and the guided validator's handling of an unsafe cascading proposal. They do not rerun model inference.

## Result organization

- `results/deterministic/`: the fixed-code baseline/observation/guided policy comparison.
- `results/scripted_trace/`: one-shot Qwen outputs with all mock observations supplied in the prompt.
- `results/langgraph/full/`: full 28-task LangGraph results for all three model sizes.
- `results/langgraph/exploratory/`: earlier seven-task LangGraph subsets for Qwen3-1.7B and Qwen3-4B; do not combine them with full-run metrics.

JSON files retain detailed run records; CSVs provide tabular traces. The report documents metric definitions and important caveats, including output validity, oracle access, premature dispatches, and a minimum-quantity validation gap.

## Scope and limitations

This is a small, single-seed pilot using deterministic mock tools. It has no real external tool side effects, model training, Qwen3-8B experiment, Hugging Face/PyTorch integration, standard benchmark evaluation, or statistical significance analysis. The external guided validator has privileged access to mock ground truth. See the [technical audit](reports/technical_audit_report.md) before interpreting the safety metrics.
