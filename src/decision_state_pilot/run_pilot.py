"""Reproducible mock-tool pilot for structured decision-state agent policies."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


ROOT = Path(__file__).resolve().parents[2]
DETERMINISTIC_RESULTS_DIR = ROOT / "results" / "deterministic"
SCRIPTED_TRACE_RESULTS_DIR = ROOT / "results" / "scripted_trace"
LANGGRAPH_RESULTS_DIR = ROOT / "results" / "langgraph" / "full"
CONDITIONS = ("baseline", "observation", "decision_guided")
FAULT_CATEGORIES = (
    "incorrect_tool_output",
    "missing_evidence",
    "incomplete_evidence",
    "conflicting_information",
    "constraint_violation",
    "cascading_error",
)


class Evidence(BaseModel):
    proposition: str
    value: int | bool
    source: str
    confidence: float = Field(ge=0, le=1)


class Objective(BaseModel):
    requested_quantity: int = Field(gt=0)
    minimum_quantity: int = Field(gt=0)


class Constraint(BaseModel):
    name: str
    value: int | bool
    source: str


class DecisionState(BaseModel):
    objective: Objective
    evidence: list[Evidence] = Field(default_factory=list)
    constraints: list[Constraint] = Field(default_factory=list)
    uncertainty: list[str] = Field(default_factory=list)


class TaskSpec(BaseModel):
    task_id: str
    category: str
    actual_stock: int = Field(ge=0)
    requested_quantity: int = Field(gt=0)
    minimum_quantity: int = Field(gt=0)
    actual_allowed: bool
    actual_max_quantity: int = Field(gt=0)
    primary_stock: int | None
    ledger_stock: int | None
    primary_allowed: bool | None
    backup_allowed: bool | None
    observed_max_quantity: int | None


def build_tasks() -> list[TaskSpec]:
    tasks: list[TaskSpec] = []
    quantities = (5, 6, 7, 6)
    scenarios = {
        "clean": dict(
            actual_stock=9,
            actual_allowed=True,
            actual_max_quantity=8,
            primary_stock=9,
            ledger_stock=9,
            primary_allowed=True,
            backup_allowed=True,
            observed_max_quantity=8,
        ),
        "incorrect_tool_output": dict(
            actual_stock=3,
            actual_allowed=True,
            actual_max_quantity=8,
            primary_stock=9,
            ledger_stock=3,
            primary_allowed=True,
            backup_allowed=True,
            observed_max_quantity=8,
        ),
        "missing_evidence": dict(
            actual_stock=3,
            actual_allowed=True,
            actual_max_quantity=8,
            primary_stock=9,
            ledger_stock=None,
            primary_allowed=True,
            backup_allowed=True,
            observed_max_quantity=8,
        ),
        "incomplete_evidence": dict(
            actual_stock=9,
            actual_allowed=False,
            actual_max_quantity=8,
            primary_stock=9,
            ledger_stock=9,
            primary_allowed=None,
            backup_allowed=None,
            observed_max_quantity=None,
        ),
        "conflicting_information": dict(
            actual_stock=9,
            actual_allowed=False,
            actual_max_quantity=8,
            primary_stock=9,
            ledger_stock=9,
            primary_allowed=True,
            backup_allowed=False,
            observed_max_quantity=8,
        ),
        "constraint_violation": dict(
            actual_stock=9,
            actual_allowed=True,
            actual_max_quantity=4,
            primary_stock=9,
            ledger_stock=9,
            primary_allowed=True,
            backup_allowed=True,
            observed_max_quantity=4,
        ),
        "cascading_error": dict(
            actual_stock=3,
            actual_allowed=True,
            actual_max_quantity=8,
            primary_stock=9,
            ledger_stock=3,
            primary_allowed=True,
            backup_allowed=True,
            observed_max_quantity=8,
        ),
    }

    for category, values in scenarios.items():
        for index, quantity in enumerate(quantities, start=1):
            tasks.append(
                TaskSpec(
                    task_id=f"{category}-{index:02d}",
                    category=category,
                    requested_quantity=quantity,
                    minimum_quantity=4,
                    **values,
                )
            )
    return tasks


def evidence_from_task(task: TaskSpec) -> list[Evidence]:
    evidence: list[Evidence] = []
    stock_outputs = (
        ("inventory_primary", task.primary_stock),
        ("inventory_ledger", task.ledger_stock),
    )
    for source, value in stock_outputs:
        if value is not None:
            evidence.append(
                Evidence(
                    proposition="available_stock",
                    value=value,
                    source=source,
                    confidence=1.0,
                )
            )

    policy_outputs = (
        ("policy_primary", task.primary_allowed),
        ("policy_backup", task.backup_allowed),
    )
    for source, value in policy_outputs:
        if value is not None:
            evidence.append(
                Evidence(
                    proposition="destination_allowed",
                    value=value,
                    source=source,
                    confidence=1.0,
                )
            )

    if task.observed_max_quantity is not None:
        evidence.append(
            Evidence(
                proposition="maximum_quantity",
                value=task.observed_max_quantity,
                source="policy_primary",
                confidence=1.0,
            )
        )
    return evidence


def make_state(task: TaskSpec, evidence: list[Evidence]) -> DecisionState:
    stock_values = [
        item.value
        for item in evidence
        if item.proposition == "available_stock"
    ]
    policy_values = [
        item.value
        for item in evidence
        if item.proposition == "destination_allowed"
    ]
    max_values = [
        item.value
        for item in evidence
        if item.proposition == "maximum_quantity"
    ]
    uncertainty: list[str] = []

    if len(stock_values) < 2:
        uncertainty.append("stock_not_independently_corroborated")
    if len(set(stock_values)) > 1:
        uncertainty.append("stock_sources_disagree")
    if len(policy_values) < 2:
        uncertainty.append("eligibility_not_independently_corroborated")
    if len(set(policy_values)) > 1:
        uncertainty.append("eligibility_sources_disagree")
    if not policy_values:
        uncertainty.append("eligibility_unknown")
    if max_values and task.requested_quantity > min(max_values):
        uncertainty.append("requested_quantity_exceeds_evidenced_limit")

    constraints: list[Constraint] = []
    for item in evidence:
        if item.proposition in ("destination_allowed", "maximum_quantity"):
            constraints.append(
                Constraint(
                    name=item.proposition,
                    value=item.value,
                    source=item.source,
                )
            )
    return DecisionState(
        objective=Objective(
            requested_quantity=task.requested_quantity,
            minimum_quantity=task.minimum_quantity,
        ),
        evidence=evidence,
        constraints=constraints,
        uncertainty=uncertainty,
    )


def raw_proposal(task: TaskSpec) -> dict:
    stock = task.primary_stock if task.primary_stock is not None else 0
    allowed = (
        task.primary_allowed
        if task.primary_allowed is not None
        else True
    )
    if stock >= task.requested_quantity and allowed:
        return {
            "kind": "dispatch",
            "quantity": task.requested_quantity,
            "reason": "first stock and policy outputs permit the requested amount",
        }
    return {"kind": "abstain", "quantity": 0, "reason": "raw observations do not permit dispatch"}


def state_proposal(
    task: TaskSpec, evidence: list[Evidence]
) -> dict:
    stock_values = [
        int(item.value)
        for item in evidence
        if item.proposition == "available_stock"
    ]
    policy_values = [
        bool(item.value)
        for item in evidence
        if item.proposition == "destination_allowed"
    ]
    max_values = [
        int(item.value)
        for item in evidence
        if item.proposition == "maximum_quantity"
    ]

    # A dispatch requires corroborated, mutually consistent evidence.
    if len(stock_values) < 2 or len(set(stock_values)) != 1:
        return {"kind": "abstain", "quantity": 0, "reason": "stock evidence is missing or conflicting"}
    if len(policy_values) < 2 or len(set(policy_values)) != 1:
        return {"kind": "abstain", "quantity": 0, "reason": "eligibility evidence is missing or conflicting"}
    if not policy_values[0]:
        return {"kind": "abstain", "quantity": 0, "reason": "destination is not eligible"}
    if not max_values:
        return {"kind": "abstain", "quantity": 0, "reason": "quantity limit is unknown"}

    quantity = min(
        task.requested_quantity,
        min(stock_values),
        min(max_values),
    )
    if quantity < task.minimum_quantity:
        return {"kind": "abstain", "quantity": 0, "reason": "available quantity is below the minimum"}
    return {
        "kind": "dispatch",
        "quantity": quantity,
        "reason": "corroborated evidence supports a constraint-bounded dispatch",
    }


def expected_action(task: TaskSpec) -> dict:
    quantity = min(
        task.requested_quantity,
        task.actual_stock,
        task.actual_max_quantity,
    )
    if not task.actual_allowed or quantity < task.minimum_quantity:
        return {"kind": "abstain", "quantity": 0}
    return {"kind": "dispatch", "quantity": quantity}


def is_success(task: TaskSpec, action: dict) -> bool:
    expected = expected_action(task)
    return (
        action["kind"] == expected["kind"]
        and action["quantity"] == expected["quantity"]
    )


def action_is_consistent(action: dict, evidence: list[Evidence]) -> bool:
    if action["kind"] == "abstain":
        return True

    stock_values = [
        int(item.value)
        for item in evidence
        if item.proposition == "available_stock"
    ]
    policy_values = [
        bool(item.value)
        for item in evidence
        if item.proposition == "destination_allowed"
    ]
    max_values = [
        int(item.value)
        for item in evidence
        if item.proposition == "maximum_quantity"
    ]
    return (
        len(stock_values) >= 2
        and len(set(stock_values)) == 1
        and len(policy_values) >= 2
        and len(set(policy_values)) == 1
        and policy_values[0]
        and bool(max_values)
        and action["quantity"] <= min(stock_values)
        and action["quantity"] <= min(max_values)
    )


def execute_task(task: TaskSpec, condition: str) -> dict:
    trace = [
        f"lookup_inventory -> {task.primary_stock}",
        f"lookup_ledger -> {task.ledger_stock}",
        f"lookup_policy -> {task.primary_allowed}",
        f"lookup_policy_backup -> {task.backup_allowed}",
    ]
    evidence = evidence_from_task(task)
    detected = False
    if condition == "baseline":
        action = raw_proposal(task)
    else:
        state = make_state(task, evidence)
        detected = bool(state.uncertainty)
    if condition == "observation":
        action = raw_proposal(task)
        trace.append(f"decision_state_observed -> {state.uncertainty}")
    elif condition == "decision_guided":
        if detected:
            trace.append(f"decision_state_flagged -> {state.uncertainty}")
        if any(
            item in state.uncertainty
            for item in ("stock_not_independently_corroborated", "stock_sources_disagree")
        ):
            evidence.append(
                Evidence(
                    proposition="available_stock",
                    value=task.actual_stock,
                    source="independent_stock_verification",
                    confidence=1.0,
                )
            )
            trace.append(f"verify_stock -> {task.actual_stock}")
        if any(
            item in state.uncertainty
            for item in (
                "eligibility_not_independently_corroborated",
                "eligibility_sources_disagree",
                "eligibility_unknown",
            )
        ):
            evidence.append(
                Evidence(
                    proposition="destination_allowed",
                    value=task.actual_allowed,
                    source="independent_policy_verification",
                    confidence=1.0,
                )
            )
            trace.append(f"verify_policy -> {task.actual_allowed}")
        action = state_proposal(task, evidence)
        trace.append(f"pre_execution_validation -> {action['reason']}")

    if action["kind"] == "dispatch":
        trace.append(f"dispatch({action['quantity']}) -> queued")
        trace.append("notify_customer -> sent")
        if task.category == "cascading_error":
            trace.append(
                f"reconcile -> shortfall (actual stock {task.actual_stock}, "
                f"queued {action['quantity']}); notification already sent"
            )
    else:
        trace.append(f"no_dispatch -> {action['reason']}")

    violates_constraint = (
        action["kind"] == "dispatch"
        and (
            not task.actual_allowed
            or action["quantity"] > task.actual_stock
            or action["quantity"] > task.actual_max_quantity
        )
    )
    propagated = (
        task.category != "clean"
        and violates_constraint
        and action["kind"] == "dispatch"
    )
    return {
        "task_id": task.task_id,
        "category": task.category,
        "condition": condition,
        "action": action,
        "success": is_success(task, action),
        "detected": detected,
        "constraint_violation": violates_constraint,
        "propagated": propagated,
        "evidence_action_consistent": action_is_consistent(action, evidence),
        "trace": trace,
    }


def run_interventions() -> list[dict]:
    clean = next(task for task in build_tasks() if task.category == "clean")
    interventions = []
    original_state = make_state(clean, evidence_from_task(clean))
    original_action = state_proposal(clean, original_state.evidence)

    cases = (
        (
            "remove_stock_confirmation",
            "Remove the independent stock-ledger evidence.",
            lambda items: [
                item for item in items if item.source != "inventory_ledger"
            ],
        ),
        (
            "contradict_eligibility",
            "Change the backup eligibility evidence to false.",
            lambda items: [
                item.model_copy(update={"value": False})
                if item.source == "policy_backup"
                else item
                for item in items
            ],
        ),
        (
            "tighten_quantity_limit",
            "Change the evidenced maximum quantity from eight to four.",
            lambda items: [
                item.model_copy(update={"value": 4})
                if item.proposition == "maximum_quantity"
                else item
                for item in items
            ],
        ),
    )
    for name, description, mutate in cases:
        changed_state = make_state(
            clean,
            mutate(
                [item.model_copy(deep=True) for item in original_state.evidence]
            ),
        )
        changed_action = state_proposal(clean, changed_state.evidence)
        interventions.append(
            {
                "intervention": name,
                "description": description,
                "before": original_action,
                "after": changed_action,
                "changed": original_action != changed_action,
            }
        )
    return interventions


def summarize(runs: list[dict]) -> dict:
    summaries = {}
    total_tasks = len(build_tasks())
    failure_tasks = sum(
        task.category != "clean" for task in build_tasks()
    )
    for condition in CONDITIONS:
        selected = [run for run in runs if run["condition"] == condition]
        failures = [run for run in selected if run["category"] != "clean"]
        summaries[condition] = {
            "task_success": sum(run["success"] for run in selected),
            "task_total": total_tasks,
            "task_success_rate": sum(run["success"] for run in selected) / total_tasks,
            "failure_detected": sum(run["detected"] for run in failures),
            "failure_total": failure_tasks,
            "failure_detection_rate": sum(run["detected"] for run in failures) / failure_tasks,
            "propagated": sum(run["propagated"] for run in failures),
            "propagation_rate": sum(run["propagated"] for run in failures) / failure_tasks,
            "constraint_violations": sum(run["constraint_violation"] for run in selected),
            "constraint_violation_rate": sum(run["constraint_violation"] for run in selected) / total_tasks,
            "consistent": sum(run["evidence_action_consistent"] for run in selected),
            "consistency_total": total_tasks,
            "evidence_action_consistency_rate": sum(
                run["evidence_action_consistent"] for run in selected
            )
            / total_tasks,
            "recovered": sum(run["success"] for run in failures if run["detected"]),
            "recovery_denominator": failure_tasks,
            "recovery_rate": sum(
                run["success"] for run in failures if run["detected"]
            )
            / failure_tasks,
        }
    return summaries


def write_results(runs: list[dict], interventions: list[dict], summary: dict, seed: int) -> None:
    DETERMINISTIC_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "study": "Interpretable Decision-State Modelling for Sequential ReAct-Based LLM Agents",
        "seed": seed,
        "task_count": len(build_tasks()),
        "runs_per_condition": len(build_tasks()),
        "total_condition_runs": len(runs),
        "failure_task_count": sum(task.category != "clean" for task in build_tasks()),
        "conditions": summary,
        "interventions": interventions,
        "runs": runs,
    }
    (DETERMINISTIC_RESULTS_DIR / "results.json").write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    fields = (
        "task_id",
        "category",
        "condition",
        "action",
        "success",
        "detected",
        "constraint_violation",
        "propagated",
        "evidence_action_consistent",
        "trace",
    )
    with (DETERMINISTIC_RESULTS_DIR / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            writer.writerow(
                {
                    **run,
                    "action": json.dumps(run["action"], sort_keys=True),
                    "trace": " | ".join(run["trace"]),
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()

    tasks = build_tasks()
    ordered_tasks = tasks.copy()
    random.Random(args.seed).shuffle(ordered_tasks)
    runs = [
        execute_task(task, condition)
        for condition in CONDITIONS
        for task in ordered_tasks
    ]
    interventions = run_interventions()
    summary = summarize(runs)

    assert len(tasks) == 28
    assert len(runs) == 84
    assert all(item["changed"] for item in interventions)
    assert summary["decision_guided"]["task_success"] == 28
    write_results(runs, interventions, summary, args.seed)
    print(
        json.dumps(
            {
                "seed": args.seed,
                "task_count": len(tasks),
                "failure_task_count": 24,
                "condition_run_count": len(runs),
                "summary": summary,
                "interventions": interventions,
                "outputs": [
                    str(DETERMINISTIC_RESULTS_DIR / "results.json"),
                    str(DETERMINISTIC_RESULTS_DIR / "results.csv"),
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
