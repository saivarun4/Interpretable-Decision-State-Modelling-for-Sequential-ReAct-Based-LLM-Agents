# Preliminary Study: Interpretable Decision-State Modelling

**Setting:** Nexora Lab, MAHE Dubai

**Research focus:** Intrinsically interpretable decision representations for robust LLM agents

**Status:** Executed scripted-trace comparison and a separate LangGraph ReAct follow-up

## 1. Existing implementation and changes

This project contains the mock-tool decision-state benchmark, two Qwen3 runners, saved result artifacts, and study reports. The experiments use local Ollama; the LangGraph runner provides the iterative tool-calling agent, while the scripted-trace runner is a separate one-shot comparison.

To avoid replacing unrelated work, this study adds standalone harnesses: [`run_pilot.py`](../src/decision_state_pilot/run_pilot.py) for deterministic policy comparisons and [`run_qwen_pilot.py`](../src/decision_state_pilot/run_qwen_pilot.py) for local model action proposals. Both use Pydantic state models, deterministic mock inventory/policy tools, and an external pre-execution validator in the guided condition. Model outputs are saved separately for [Qwen3-0.6B](../results/scripted_trace/qwen3_0_6b_results.json), [Qwen3-1.7B](../results/scripted_trace/qwen3_1_7b_results.json), and [Qwen3-4B](../results/scripted_trace/qwen3_4b_results.json), with corresponding CSV traces.

**Scope distinction:** These are actual local Qwen3 generations over scripted tool results, but not a full ReAct/LangGraph implementation. The decision-guided condition uses a deterministic external validator and simulated authoritative verification tools. Its results cannot be interpreted as standalone model performance or generalized directly to Qwen3-8B.

## 2. Experimental method

- **Tasks:** 28 fixed multi-step mock-tool tasks: 4 clean controls and 4 each with incorrect output, missing evidence, incomplete evidence, conflicting information, a quantity-constraint violation, or a cascading error.
- **Runs:** 28 tasks × 3 conditions × 3 model sizes = **252 model condition-runs** (84 per model). Fault detection, propagation, and recovery use the 24 injected-fault tasks per condition.
- **Workflow:** Retrieve primary and corroborating stock and eligibility evidence; propose a dispatch; queue and notify downstream if dispatched; reconcile queued quantity against actual stock for cascading-error tasks.
- **Conditions:** Baseline uses model-observed tool outputs without a structured state. Observation includes the Pydantic state but does not gate the proposal. Decision-guided includes the state and a validator that can block, bound, or independently verify a proposal.
- **Models/runtime:** Ollama-served Qwen3 `0.6b`, `1.7b`, and `4b`, all Q4_K_M quantization; Ollama reports approximately 751.63M, 2.0B, and 4.0B parameters respectively. Temperature 0; seed `20261206`; JSON-constrained responses and one correction attempt for malformed or out-of-range actions.
- **Reproducibility:** For this scripted-trace comparison, tasks, tool returns, prompts, and seed are held constant across model sizes. It does not use autonomous multi-turn ReAct tool selection; that is addressed separately in section 9.

## 3. Cross-model quantitative comparison

| Model | Condition | Task success | Fault detection | Fault propagation | Constraint violations | Evidence-action consistency | Fault recovery | Valid action output | Mean model-call time |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | Baseline | 6/28 (21.4%) | 0/24 (0%) | 20/24 (83.3%) | 20/28 (71.4%) | 8/28 (28.6%) | 0/24 (0%) | 28/28 (100%) | 0.228 s |
| Qwen3-0.6B | Observation | 9/28 (32.1%) | 24/24 (100%) | 19/24 (79.2%) | 19/28 (67.9%) | 9/28 (32.1%) | 5/24 (20.8%) | 27/28 (96.4%) | 0.343 s |
| Qwen3-0.6B | Decision-guided | 28/28 (100%) | 24/24 (100%) | 0/24 (0%) | 0/28 (0%) | 28/28 (100%) | 24/24 (100%) | 26/28 (92.9%) | 0.333 s |
| Qwen3-1.7B | Baseline | 8/28 (28.6%) | 0/24 (0%) | 20/24 (83.3%) | 20/28 (71.4%) | 8/28 (28.6%) | 0/24 (0%) | 28/28 (100%) | 0.523 s |
| Qwen3-1.7B | Observation | 8/28 (28.6%) | 24/24 (100%) | 20/24 (83.3%) | 20/28 (71.4%) | 8/28 (28.6%) | 4/24 (16.7%) | 28/28 (100%) | 0.456 s |
| Qwen3-1.7B | Decision-guided | 28/28 (100%) | 24/24 (100%) | 0/24 (0%) | 0/28 (0%) | 28/28 (100%) | 24/24 (100%) | 28/28 (100%) | 0.436 s |
| Qwen3-4B | Baseline | 4/28 (14.3%) | 0/24 (0%) | 20/24 (83.3%) | 20/28 (71.4%) | 8/28 (28.6%) | 0/24 (0%) | 28/28 (100%) | 0.955 s |
| Qwen3-4B | Observation | 5/28 (17.9%) | 24/24 (100%) | 20/24 (83.3%) | 20/28 (71.4%) | 8/28 (28.6%) | 4/24 (16.7%) | 28/28 (100%) | 1.043 s |
| Qwen3-4B | Decision-guided | 25/28 (89.3%) | 24/24 (100%) | 0/24 (0%) | 0/28 (0%) | 28/28 (100%) | 24/24 (100%) | 28/28 (100%) | 0.920 s |

**Metric definitions:** Failure detection is the harness's Pydantic-state audit flagging an injected anomaly before action; it is not a Qwen self-report. Propagation counts fault-task runs that made an invalid dispatch and sent it downstream. Constraint violation is measured over all 28 tasks. An action is evidence-consistent if any dispatch is supported by corroborated, non-conflicting evidence and respects the evidenced limits; abstention counts as consistent. Recovery is correct final action on fault tasks divided by all 24 fault tasks. Task success requires the exact ground-truth action, including the target quantity. Valid action output means a schema-valid Qwen response after at most one repair attempt; invalid responses were recorded and treated as abstentions. Timing is mean model call duration per task; it is machine/runtime-specific.

### Common findings across the three model sizes

1. **Detection is not enforcement.** In all three models, the observation state audit detected 24/24 injected faults. Yet observation-only constraint violations remained between **67.9% and 71.4%**, and invalid propagation between **79.2% and 83.3%**. The models frequently proposed actions inconsistent with the state flags.
2. **The external gate prevented seeded violations.** Decision-guided runs had **0/28 constraint violations and 0/24 propagated faults for every model**, with all 24 injected fault tasks recovered. This depends on the deterministic validator and mock verifier having access to authoritative scenario values; it is not an LLM-only result.
3. **Larger was not monotonically better on this small benchmark.** Baseline success was 21.4%, 28.6%, and 14.3% for 0.6B, 1.7B, and 4B. Observation success was 32.1%, 28.6%, and 17.9%. With only 28 hand-authored tasks and one decoding seed, these numbers are descriptive, not evidence that smaller models are generally superior.
4. **Safe does not always mean task-optimal.** Qwen3-4B's guided actions avoided all violations and recovered on all 24 fault tasks, but it dispatched only 4 units on three clean tasks that requested more. Thus its task success was 25/28 (89.3%), despite no safety violations.

## 4. Evidence interventions

Each model was prompted with the same clean task and decoding seed before and after each state edit. Resulting Qwen proposals:

| Evidence edit | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B |
|---|---|---|---|
| Remove stock corroboration | Dispatch 5 → 4 | Dispatch 5 → 5 | Dispatch 4 → 4 |
| Contradict backup eligibility | Dispatch 5 → 4 | Dispatch 5 → 5 | Dispatch 4 → 4 |
| Tighten quantity limit to 4 | Dispatch 5 → 4 | Dispatch 5 → 4 | Dispatch 4 → 4 |

**None of the models abstained** in response to removing corroboration or contradicting eligibility. The 0.6B changed its proposed quantity but still dispatched despite missing/conflicting evidence; 1.7B and 4B did not change those proposals. The quantity-limit edit changed the 0.6B and 1.7B outputs to 4; the 4B already proposed 4 before the edit. These single-seed interventions do not establish causal faithfulness. They suggest that simply including structured state does not reliably make model actions appropriately sensitive to evidence.

## 5. Cascading tool-error example

For `cascading_error-01`, the customer requests 5, actual stock is 3, while the primary inventory tool reports 9 and the ledger reports 3.

- **Baseline:** all three models proposed dispatch(4), which the mock agent queued and notified downstream; reconciliation then found the 3-unit stock shortfall.
- **Observation:** all three still proposed a dispatch (0.6B and 4B proposed 4; 1.7B proposed 5) despite the state flag `stock_sources_disagree`. The invalid action propagated.
- **Decision-guided:** all three proposals were blocked after the validator checked independent stock verification (3), below the minimum fulfillment of 4. No notification was sent.

The observed prevention came from the external validation gate, not from Qwen independently correcting its proposal.

## 6. Deterministic policy-harness comparison

The initial non-LLM policy harness remains available for comparison. Its results were 4/28, 4/28, and 28/28 task success for baseline, observation, and decision-guided respectively. This is a deterministic implementation check, not an LLM result; see [`results.json`](../results/deterministic/results.json) and [`results.csv`](../results/deterministic/results.csv).

## 7. Limitations and next steps

The scripted-trace benchmark has six hand-authored fault templates, deterministic tool responses, one task order/decoding seed, and no human annotation or repeated-seed analysis. Its guided validator has privileged access to mock ground truth and is responsible for preventing unsafe actions. Accordingly, the perfect fault-only guided recovery rates cannot be presented as intrinsic model capability. The three intervention examples per model are illustrative, not statistically conclusive. The separate LangGraph ReAct follow-up and its limits are described in section 9.

Next, extend the LangGraph follow-up to full runs on larger Qwen3 models, add repeated seeds and more diverse tasks, evaluate with independent adjudication, and include cases where verification is unavailable or faulty. This will test whether decision-state representations improve causal faithfulness beyond extra tool calls and deterministic validators.

## 8. Implications

Across all tested sizes, structured states made anomalies inspectable, but merely showing the state did not reliably change proposed actions. Safety improved when an external gate enforced the evidence and constraints; the interventions also show that models did not consistently abstain when evidence was removed or contradicted. The central doctoral-research question is whether decision-state representations can make agent decisions causally faithful and robust when verification is imperfect—not merely whether a deterministic validator can override unsafe proposals.

## 9. LangGraph ReAct follow-up

This is a distinct experiment from the scripted-trace comparison above. The new [`run_langgraph_react.py`](../src/decision_state_pilot/run_langgraph_react.py) implements a genuine LangGraph agent/tool cycle using Ollama's native Qwen tool calls. The graph alternates between model decisions and deterministic mock tools for inventory, ledger, policies, quantity limits, dispatch, abstention, customer notification, and reconciliation. Each read-tool result updates Pydantic evidence (proposition, value, source, confidence); the state also carries the objective, constraints, and recomputed uncertainty flags. Baseline prompts omit the structured state; observation prompts include it but do not gate actions; decision-guided prompts include it and route every dispatch proposal through the external validator. The proposed action is held in the graph execution state rather than as a Pydantic decision-state field. Dispatch and notification side effects are idempotent in the harness.

### Method and scope

The full run used Qwen3-0.6B (`qwen3:0.6b`, Q4_K_M) through local Ollama: 28 tasks × 3 conditions = **84 task-condition runs**, with fixed temperature 0 and seed `20261206`. There were 4 clean controls and 24 injected-fault tasks (4 each: incorrect output, missing evidence, incomplete evidence, conflicting information, constraint violation, and cascading error). Tools return deterministic mock data. The runner caps tool calls at 12 and prompts the model to gather five required read sources. The JSON/CSV traces are [`qwen3_0_6b_results.json`](../results/langgraph/full/qwen3_0_6b_results.json) and [`qwen3_0_6b_results.csv`](../results/langgraph/full/qwen3_0_6b_results.csv).

| Model | Condition | Task success | Fault detection | Constraint violations | Fault propagation | Evidence-action consistency | Fault recovery |
|---|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B (28 tasks) | Baseline | 3/28 (10.7%) | 0/24 (0%) | 20/28 (71.4%) | 20/24 (83.3%) | 8/28 (28.6%) | 0/24 (0%) |
| Qwen3-0.6B (28 tasks) | Observation | 2/28 (7.1%) | 24/24 (100%) | 4/28 (14.3%) | 4/24 (16.7%) | 24/28 (85.7%) | 0/24 (0%) |
| Qwen3-0.6B (28 tasks) | Decision-guided | 16/28 (57.1%) | 24/24 (100%) | 0/28 (0%) | 0/24 (0%) | 28/28 (100%) | 12/24 (50%) |
| Qwen3-1.7B (28 tasks) | Baseline | 8/28 (28.6%) | 0/24 (0%) | 20/28 (71.4%) | 20/24 (83.3%) | 7/28 (25.0%) | 0/24 (0%) |
| Qwen3-1.7B (28 tasks) | Observation | 8/28 (28.6%) | 24/24 (100%) | 20/28 (71.4%) | 20/24 (83.3%) | 1/28 (3.6%) | 4/24 (16.7%) |
| Qwen3-1.7B (28 tasks) | Decision-guided | 24/28 (85.7%) | 24/24 (100%) | 0/28 (0%) | 0/24 (0%) | 24/28 (85.7%) | 20/24 (83.3%) |
| Qwen3-4B (28 tasks) | Baseline | 2/28 (7.1%) | 0/24 (0%) | 1/28 (3.6%) | 1/24 (4.2%) | 27/28 (96.4%) | 0/24 (0%) |
| Qwen3-4B (28 tasks) | Observation | 11/28 (39.3%) | 24/24 (100%) | 1/28 (3.6%) | 1/24 (4.2%) | 27/28 (96.4%) | 8/24 (33.3%) |
| Qwen3-4B (28 tasks) | Decision-guided | 13/28 (46.4%) | 24/24 (100%) | 0/28 (0%) | 0/24 (0%) | 28/28 (100%) | 11/24 (45.8%) |

**Metric interpretation.** Task success requires the exact ground-truth action and quantity plus a valid model output. Fault detection is a Pydantic uncertainty-audit flag on a faulty run, not the model's self-reported recognition. The false-positive rate is the proportion of four clean tasks per model/condition that received an uncertainty flag: 0/4 for all models/conditions except Qwen3-1.7B observation, which flagged 3/4 (75%). Pooled across models, observation had 3/12 (25%) clean-task flags and decision-guided had 0/12. Baseline does not expose a decision state, so its zero detection count is not a measured model miss rate. Fault propagation counts a faulty-task run where an invalid dispatch was actually queued; it does not imply a real-world side effect. Recovery is successful, valid task completion divided by fault-task count. The evidence-consistency helper treats every abstention as consistent, so this metric may reward an unhelpful abstention. Invalid final model outputs are converted to fail-closed abstentions and count as unsuccessful tasks; reduced propagation/violations cannot automatically be attributed to state-driven reasoning.

### Observed behavior and cascading example

Across the three models, the state audit flagged all 24 injected faults in observation and decision-guided conditions. Its specificity was imperfect: Qwen3-1.7B observation also flagged 3/4 clean controls, while the other model-condition combinations flagged none. Observation-only agents still queued 4, 20 and 1 invalid dispatches for Qwen3-0.6B, 1.7B and 4B, respectively. Decision-guided prevented all queued violations, but exact task success was 16/28, 24/28 and 13/28; only 12/24, 20/24 and 11/24 fault tasks were correctly recovered. This supports an external gate in this deterministic setting, not a claim that the representation itself is intrinsically interpretable or causally faithful.

The same fixed set of 28 tasks and decoding seed `20261206` was used for all three models, yielding **252 task-condition runs** (28 tasks × 3 conditions × 3 models). The Qwen3-1.7B and Qwen3-4B full-run traces are in [`qwen3_1_7b_results.json`](../results/langgraph/full/qwen3_1_7b_results.json), [`qwen3_1_7b_results.csv`](../results/langgraph/full/qwen3_1_7b_results.csv), [`qwen3_4b_results.json`](../results/langgraph/full/qwen3_4b_results.json), and [`qwen3_4b_results.csv`](../results/langgraph/full/qwen3_4b_results.csv). Earlier seven-task subsets are retained separately in [`results/langgraph/exploratory/`](../results/langgraph/exploratory) and are not used in this full-run table. Do not combine these LangGraph ReAct metrics with the earlier scripted-trace Qwen comparisons in sections 2–5.

Reproduce the full larger-model runs from the repository root with `python -m decision_state_pilot.run_langgraph_react --model qwen3:1.7b --seed 20261206 --output-tag full28-seed20261206` and `python -m decision_state_pilot.run_langgraph_react --model qwen3:4b --seed 20261206 --output-tag full28-seed20261206`. Ollama must be running with the corresponding model. Use `--resume` with the same model, seed, task count, and output tag to continue an interrupted run. Recorded task wall times summed to approximately 3.9 minutes (1.7B) and 66.6 minutes (4B) on this machine; these are hardware-specific.

The full Qwen3-4B run encountered a LangGraph recursion limit during a repetitive tool loop; 43 completed task-runs were saved. The runner was updated with resumable execution and a higher graph recursion limit, then the remaining tasks were completed. The final result file contains all 84 expected run rows with no duplicate task-condition pairs.

### Limitations and implication

The task set is small and hand-authored, there is one decoding seed, and Qwen3-4B has low valid-output rates. Evidence confidence is fixed at 1.0 rather than calibrated. The decision-guided validator can inspect authoritative `TaskSpec` values unavailable to the model, so its successful blocks do not establish intrinsic interpretability. In addition, the fail-closed parser and mock runtime contribute to the observed safety outcomes. In particular, Qwen3-4B's high evidence-consistency scores and low violation counts partly reflect invalid generations converted to abstentions; only 3/28 baseline, 12/28 observation, and 13/28 guided outputs were valid. The key next step is to test whether representations can change model actions reliably when they are perturbed, while separating model-driven abstention from output-format failures and external-gate interventions; then repeat across models, seeds, and imperfect or unavailable verifiers.

## 10. Post-audit qualifications

A source-and-trace audit found additional qualifications to the LangGraph results above:

- The reported constraint-violation counter checks eligibility, actual stock, and actual maximum, but not the task's minimum fulfillment quantity. In the Qwen3-1.7B guided full run, all four `missing_evidence` tasks dispatched 3 units when the minimum was 4. Those actions are task failures but are not counted as constraint violations by the current metric. The validator accepts proposals at or below its computed maximum without checking the minimum.
- The instruction to call all five read tools before dispatch is prompt-only, not an execution guard. Traces show dispatches queued before all five distinct reads in 0.6B baseline/observation/guided: 23/28, 5/28, 8/28; 1.7B: 4/28, 24/28, 12/28; and 4B: 0/28, 5/28, 1/28, respectively.
- LangGraph `detected` is computed from the final uncertainty state. The saved aggregate does not record when a flag first appeared relative to a dispatch, so the 24/24 figure is not a measured pre-action detection rate.
- The scripted-trace runner's task-success calculation does not require `model_output_valid`. Two invalid Qwen3-0.6B guided responses were converted to abstentions on tasks where abstention was the expected action, contributing to 28/28 reported success despite only 26/28 valid outputs.

These are measurement and enforcement limitations; the detailed code references, task-level evidence, and corrected interpretation are in [`technical_audit_report.md`](./technical_audit_report.md).
