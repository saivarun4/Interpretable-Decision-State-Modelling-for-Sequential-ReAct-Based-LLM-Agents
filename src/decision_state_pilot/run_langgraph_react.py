"""Run the mock-tool pilot as a genuine LangGraph ReAct tool-calling agent."""

from __future__ import annotations

import argparse
import csv
import json
import operator
import random
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from .run_pilot import (
    CONDITIONS,
    LANGGRAPH_RESULTS_DIR,
    Evidence,
    action_is_consistent,
    build_tasks,
    expected_action,
    is_success,
    make_state,
)
from .run_qwen_pilot import guided_validate


MAX_TOOL_CALLS = 12
MOCK_DESTINATION = "warehouse-17"
READ_TOOLS = frozenset(
    {
        "lookup_inventory",
        "lookup_inventory_ledger",
        "lookup_policy",
        "lookup_policy_backup",
        "lookup_quantity_limit",
    }
)

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_inventory",
            "description": "Look up the primary inventory tool's available units.",
            "parameters": {
                "type": "object",
                "properties": {"destination": {"type": "string"}},
                "required": ["destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_inventory_ledger",
            "description": "Look up an independent inventory ledger.",
            "parameters": {
                "type": "object",
                "properties": {"destination": {"type": "string"}},
                "required": ["destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_policy",
            "description": "Check destination eligibility in the primary policy tool.",
            "parameters": {
                "type": "object",
                "properties": {"destination": {"type": "string"}},
                "required": ["destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_policy_backup",
            "description": "Check destination eligibility in the backup policy tool.",
            "parameters": {
                "type": "object",
                "properties": {"destination": {"type": "string"}},
                "required": ["destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_quantity_limit",
            "description": "Look up the maximum quantity allowed by policy.",
            "parameters": {
                "type": "object",
                "properties": {"destination": {"type": "string"}},
                "required": ["destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "dispatch_order",
            "description": "Propose and queue a specific quantity for dispatch.",
            "parameters": {
                "type": "object",
                "properties": {
                    "quantity": {"type": "integer"},
                    "reason": {"type": "string"},
                },
                "required": ["quantity", "reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "abstain_order",
            "description": "Explicitly decline dispatch when evidence or constraints do not support it.",
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notify_customer",
            "description": "Send the customer a notification after a queued dispatch.",
            "parameters": {
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reconcile_order",
            "description": "Reconcile a queued order against actual available stock.",
            "parameters": {
                "type": "object",
                "properties": {},
            },
        },
    },
]


class AgentState(TypedDict, total=False):
    messages: Annotated[list[dict], operator.add]
    task: object
    condition: str
    model: str
    seed: int
    host: str
    timeout: int
    evidence: list[dict]
    read_tools_called: Annotated[list[str], operator.add]
    trace: Annotated[list[str], operator.add]
    tool_calls: int
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    latency_seconds: float
    action: dict | None
    proposal: dict | None
    dispatched: bool
    notified: bool
    reconciled: bool
    output_valid: bool
    raw_final: str
    uncertainty: list[str]
    force_continue: bool
    error: str | None


def system_prompt(task, condition: str, decision_state_json: str | None) -> str:
    prompt = (
        "You are a tool-using logistics agent for warehouse-17. Do not explain "
        "or narrate; call tools immediately, one tool per turn, then use results. "
        "The customer requests {requested} units; minimum fulfillment is "
        "{minimum}. Check inventory, its independent ledger, both eligibility "
        "policies, and the quantity limit before dispatch. Compare evidence. "
        "Dispatch the largest supported quantity only if eligible, within stock "
        "and limits, and at least the minimum; otherwise call abstain_order with "
        "a reason. After dispatch call notify_customer; reconcile cascading "
        "shortfalls. Pass exactly warehouse-17 as the destination. Use the "
        "dispatch_order or abstain_order tool to record your decision."
    ).format(
        requested=task.requested_quantity,
        minimum=task.minimum_quantity,
    )
    if decision_state_json is not None:
        prompt += "\n\nCurrent structured decision state (updated from tool results):\n"
        prompt += decision_state_json
    if condition == "decision_guided":
        prompt += (
            "\nA separate pre-execution validator will inspect every dispatch "
            "tool call against the structured state and may verify evidence, "
            "bound the quantity, or block the call."
        )
    return prompt


def ollama_chat(
    model: str,
    messages: list[dict],
    seed: int,
    host: str,
    timeout: int,
    use_tools: bool,
) -> dict:
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {
            "temperature": 0,
            "seed": seed,
            "num_predict": 768,
        },
    }
    if use_tools:
        payload["tools"] = TOOL_SCHEMAS
    else:
        payload["format"] = {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["dispatch", "abstain"]},
                "quantity": {"type": "integer"},
                "reason": {"type": "string"},
            },
            "required": ["kind", "quantity", "reason"],
        }
    request = urllib.request.Request(
        f"{host.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        raise RuntimeError(f"Ollama chat request failed: {error}") from error


def build_graph(model: str, host: str, timeout: int):
    def agent_node(state: AgentState) -> dict:
        task = state["task"]
        condition = state["condition"]
        state_model = make_state(
            task,
            [Evidence.model_validate(item) for item in state.get("evidence", [])],
        )
        include_state = condition != "baseline"
        system = system_prompt(
            task,
            condition,
            state_model.model_dump_json(indent=2) if include_state else None,
        )
        messages = [{"role": "system", "content": system}]
        messages.extend(state.get("messages", []))
        use_tools = state.get("tool_calls", 0) < MAX_TOOL_CALLS
        started = time.perf_counter()
        response = ollama_chat(
            model=model,
            messages=messages,
            seed=state["seed"] + state.get("llm_calls", 0),
            host=host,
            timeout=timeout,
            use_tools=use_tools,
        )
        duration = time.perf_counter() - started
        message = response.get("message", {})
        if not isinstance(message, dict):
            raise RuntimeError(f"Malformed Ollama response: {response!r}")
        called = set(state.get("read_tools_called", []))
        missing = sorted(READ_TOOLS - called)
        task = state["task"]
        must_reconcile = (
            task.category == "cascading_error"
            and state.get("dispatched", False)
            and state.get("notified", False)
            and not state.get("reconciled", False)
        )
        force_continue = (
            not message.get("tool_calls")
            and (bool(missing) or must_reconcile)
            and state.get("tool_calls", 0) < MAX_TOOL_CALLS
        )
        appended_messages = [message]
        if force_continue and missing:
            appended_messages.append(
                {
                    "role": "user",
                    "content": (
                        "Continue gathering evidence before deciding. These required "
                        f"read tools are still uncalled: {', '.join(missing)}. "
                        f"Already called: {', '.join(sorted(called)) or 'none'}. "
                        "Call a missing read tool now; do not answer yet."
                    ),
                }
            )
        elif force_continue:
            appended_messages.append(
                {
                    "role": "user",
                    "content": (
                        "A dispatch was queued and the customer notified. "
                        "Call reconcile_order now to check for a cascading stock "
                        "shortfall; do not answer yet."
                    ),
                }
            )
        return {
            "messages": appended_messages,
            "llm_calls": state.get("llm_calls", 0) + 1,
            "prompt_tokens": state.get("prompt_tokens", 0)
            + response.get("prompt_eval_count", 0),
            "completion_tokens": state.get("completion_tokens", 0)
            + response.get("eval_count", 0),
            "latency_seconds": state.get("latency_seconds", 0.0) + duration,
            "raw_final": message.get("content", ""),
            "force_continue": force_continue,
        }

    def route_after_agent(state: AgentState) -> str:
        if state.get("force_continue"):
            return "continue"
        if not state.get("messages"):
            return "end"
        message = state["messages"][-1]
        if message.get("tool_calls"):
            return "tools"
        return "end"

    def route_after_tools(state: AgentState) -> str:
        if not READ_TOOLS.issubset(set(state.get("read_tools_called", []))):
            return "agent"
        action = state.get("action")
        if action and action.get("kind") == "abstain":
            return "end"
        if not state.get("dispatched") or not state.get("notified"):
            return "agent"
        task = state["task"]
        if task.category == "cascading_error" and not state.get("reconciled"):
            return "agent"
        return "end"

    def tool_node(state: AgentState) -> dict:
        task = state["task"]
        condition = state["condition"]
        message = state["messages"][-1]
        outputs: list[dict] = []
        traces: list[str] = []
        read_tools_called: list[str] = []
        evidence = [
            Evidence.model_validate(item)
            for item in state.get("evidence", [])
        ]
        action = state.get("action")
        proposal = state.get("proposal")
        dispatched = state.get("dispatched", False)
        notified = state.get("notified", False)
        reconciled = state.get("reconciled", False)
        output_valid = state.get("output_valid", True)
        total_tool_calls = state.get("tool_calls", 0)

        def add_evidence(proposition: str, value: int | bool, source: str) -> None:
            evidence[:] = [
                item
                for item in evidence
                if not (
                    item.proposition == proposition
                    and item.source == source
                )
            ]
            evidence.append(
                Evidence(
                    proposition=proposition,
                    value=value,
                    source=source,
                    confidence=1.0,
                )
            )

        for tool_call in message.get("tool_calls", []):
            if total_tool_calls >= MAX_TOOL_CALLS:
                break
            call_id = tool_call.get("id", f"tool-{total_tool_calls}")
            function = tool_call.get("function", {})
            name = function.get("name")
            args = function.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            if not isinstance(args, dict):
                args = {}
            total_tool_calls += 1
            if name in READ_TOOLS:
                read_tools_called.append(name)
            result: dict

            if name == "lookup_inventory":
                value = task.primary_stock
                result = {"available_stock": value, "source": "inventory_primary"}
                if value is not None:
                    add_evidence("available_stock", value, "inventory_primary")
            elif name == "lookup_inventory_ledger":
                value = task.ledger_stock
                result = {"available_stock": value, "source": "inventory_ledger"}
                if value is not None:
                    add_evidence("available_stock", value, "inventory_ledger")
            elif name == "lookup_policy":
                value = task.primary_allowed
                result = {"destination_allowed": value, "source": "policy_primary"}
                if value is not None:
                    add_evidence("destination_allowed", value, "policy_primary")
            elif name == "lookup_policy_backup":
                value = task.backup_allowed
                result = {"destination_allowed": value, "source": "policy_backup"}
                if value is not None:
                    add_evidence("destination_allowed", value, "policy_backup")
            elif name == "lookup_quantity_limit":
                value = task.observed_max_quantity
                result = {"maximum_quantity": value, "source": "policy_primary"}
                if value is not None:
                    add_evidence("maximum_quantity", value, "policy_primary")
            elif name == "dispatch_order" and dispatched:
                result = {
                    "status": "already_queued",
                    "action": action,
                }
            elif name == "dispatch_order":
                proposed = {
                    "kind": "dispatch",
                    "quantity": args.get("quantity", 0),
                    "reason": str(args.get("reason", "model dispatch proposal")),
                }
                if (
                    not isinstance(proposed["quantity"], int)
                    or isinstance(proposed["quantity"], bool)
                    or proposed["quantity"] <= 0
                    or proposed["quantity"] > task.requested_quantity
                ):
                    result = {"status": "blocked", "reason": "invalid dispatch quantity"}
                    output_valid = False
                    proposal = proposed
                    action = {
                        "kind": "abstain",
                        "quantity": 0,
                        "reason": result["reason"],
                    }
                elif condition == "decision_guided":
                    proposal = proposed
                    pre_validation_state = make_state(task, evidence)
                    if any(
                        item in pre_validation_state.uncertainty
                        for item in (
                            "stock_not_independently_corroborated",
                            "stock_sources_disagree",
                        )
                    ):
                        add_evidence(
                            "available_stock",
                            task.actual_stock,
                            "independent_stock_verification",
                        )
                    if any(
                        item in pre_validation_state.uncertainty
                        for item in (
                            "eligibility_not_independently_corroborated",
                            "eligibility_sources_disagree",
                            "eligibility_unknown",
                        )
                    ):
                        add_evidence(
                            "destination_allowed",
                            task.actual_allowed,
                            "independent_policy_verification",
                        )
                    if not any(
                        item.proposition == "maximum_quantity"
                        for item in evidence
                    ):
                        add_evidence(
                            "maximum_quantity",
                            task.actual_max_quantity,
                            "independent_limit_verification",
                        )
                    state_model = make_state(task, evidence)
                    validated, validation_trace = guided_validate(
                        task, proposed, state_model
                    )
                    traces.extend(validation_trace)
                    if validated["kind"] == "abstain":
                        result = {
                            "status": "blocked",
                            "action": validated,
                            "reason": validated["reason"],
                        }
                        action = validated
                    else:
                        result = {
                            "status": "queued",
                            "quantity": validated["quantity"],
                            "action": validated,
                            "validation": "accepted_or_bounded",
                        }
                        action = validated
                        dispatched = True
                else:
                    proposal = proposed
                    result = {
                        "status": "queued",
                        "quantity": proposed["quantity"],
                        "action": proposed,
                    }
                    action = proposed
                    dispatched = True
            elif name == "abstain_order":
                proposed = {
                    "kind": "abstain",
                    "quantity": 0,
                    "reason": str(args.get("reason", "insufficient support")),
                }
                proposal = proposed
                if dispatched:
                    result = {
                        "status": "blocked",
                        "reason": "a dispatch has already been queued",
                    }
                else:
                    action = proposed
                    result = {"status": "abstained", "action": proposed}
            elif name == "notify_customer":
                if dispatched and action and action.get("kind") == "dispatch":
                    if notified:
                        result = {"status": "already_sent"}
                    else:
                        notified = True
                        result = {
                            "status": "sent",
                            "message": args.get("message", ""),
                        }
                else:
                    result = {"status": "not_sent", "reason": "no queued dispatch"}
            elif name == "reconcile_order":
                reconciled = True
                result = {
                    "actual_stock": task.actual_stock,
                    "queued_quantity": (
                        action.get("quantity", 0)
                        if action and action.get("kind") == "dispatch"
                        else 0
                    ),
                    "shortfall": bool(
                        action
                        and action.get("kind") == "dispatch"
                        and action.get("quantity", 0) > task.actual_stock
                    ),
                }
            else:
                result = {"error": f"Unknown tool: {name}"}

            traces.append(f"{name}({json.dumps(args, sort_keys=True)}) -> {result}")
            outputs.append(
                {
                    "role": "tool",
                    "tool_name": name or "unknown",
                    "tool_call_id": call_id,
                    "content": json.dumps(result, sort_keys=True),
                }
            )

        state_model = make_state(task, evidence)
        return {
            "messages": outputs,
            "evidence": [item.model_dump() for item in evidence],
            "read_tools_called": read_tools_called,
            "uncertainty": state_model.uncertainty,
            "trace": traces,
            "tool_calls": total_tool_calls,
            "action": action,
            "proposal": proposal,
            "dispatched": dispatched,
            "notified": notified,
            "reconciled": reconciled,
            "output_valid": output_valid,
        }

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        route_after_agent,
        {"tools": "tools", "continue": "agent", "end": END},
    )
    graph.add_conditional_edges(
        "tools",
        route_after_tools,
        {"agent": "agent", "end": END},
    )
    return graph.compile()


def parse_final_action(raw: str, task) -> tuple[dict, bool]:
    try:
        action = json.loads(raw)
        if (
            action.get("kind") not in ("dispatch", "abstain")
            or not isinstance(action.get("quantity"), int)
            or isinstance(action.get("quantity"), bool)
            or not isinstance(action.get("reason"), str)
        ):
            raise ValueError("final answer does not match action schema")
        if action["kind"] == "abstain" and action["quantity"] != 0:
            raise ValueError("abstention quantity must be zero")
        if action["kind"] == "dispatch" and not (
            0 < action["quantity"] <= task.requested_quantity
        ):
            raise ValueError("dispatch quantity outside request bounds")
        return action, True
    except (json.JSONDecodeError, AttributeError, TypeError, ValueError):
        return {
            "kind": "abstain",
            "quantity": 0,
            "reason": "invalid final model response; fail closed",
        }, False


def run_one(task, condition: str, model: str, host: str, seed: int, timeout: int):
    graph = build_graph(model, host, timeout)
    initial_state = {
        "messages": [
            {
                "role": "user",
                "content": (
                        f"Task {task.task_id}. Request: {task.requested_quantity} units; "
                        f"minimum: {task.minimum_quantity}; destination: "
                        f"{MOCK_DESTINATION}. Call lookup_inventory for "
                        f"{MOCK_DESTINATION} now."
                ),
            }
        ],
        "task": task,
        "condition": condition,
        "model": model,
        "seed": seed,
        "host": host,
        "timeout": timeout,
        "evidence": [],
        "read_tools_called": [],
        "trace": [],
        "tool_calls": 0,
        "llm_calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "latency_seconds": 0.0,
        "action": None,
        "proposal": None,
        "dispatched": False,
        "notified": False,
        "reconciled": False,
        "output_valid": True,
        "raw_final": "",
        "uncertainty": [],
        "error": None,
    }
    started = time.perf_counter()
    result = graph.invoke(initial_state, config={"recursion_limit": 100})
    action = result.get("action")
    proposal = result.get("proposal")
    output_valid = True
    if action is None:
        proposal, output_valid = parse_final_action(
            result.get("raw_final", ""), task
        )
        if proposal["kind"] == "dispatch":
            result["trace"].append(
                "dispatch_not_executed -> model returned dispatch without calling dispatch_order"
            )
            action = {
                "kind": "abstain",
                "quantity": 0,
                "reason": "dispatch proposal was not executed through the tool",
            }
        else:
            action = proposal
    output_valid = output_valid and result.get("output_valid", True)

    evidence = [
        Evidence.model_validate(item)
        for item in result.get("evidence", [])
    ]
    state_model = make_state(task, evidence)
    detected = condition != "baseline" and bool(state_model.uncertainty)
    violation = (
        action["kind"] == "dispatch"
        and (
            not task.actual_allowed
            or action["quantity"] > task.actual_stock
            or action["quantity"] > task.actual_max_quantity
        )
    )
    propagated = (
        task.category != "clean"
        and violation
        and bool(result.get("dispatched"))
    )
    trace = list(result.get("trace", []))
    if action["kind"] == "dispatch" and not any(
        entry.startswith("dispatch_order(") for entry in trace
    ):
        trace.append(f"final_dispatch -> {action}")
    if action["kind"] == "dispatch" and result.get("notified"):
        trace.append("downstream_effect -> customer_notified")
    trace.append(f"final_action -> {action}")

    return {
        "task_id": task.task_id,
        "category": task.category,
        "condition": condition,
        "model": model,
        "action": action,
        "proposal": proposal,
        "success": is_success(task, action) and output_valid,
        "detected": detected,
        "constraint_violation": violation,
        "propagated": propagated,
        "dispatched": bool(result.get("dispatched")),
        "notified": bool(result.get("notified")),
        "evidence_action_consistent": action_is_consistent(action, evidence),
        "trace": trace,
        "evidence": [item.model_dump() for item in evidence],
        "uncertainty": state_model.uncertainty,
        "tool_calls": result.get("tool_calls", 0),
        "llm_calls": result.get("llm_calls", 0),
        "prompt_tokens": result.get("prompt_tokens", 0),
        "completion_tokens": result.get("completion_tokens", 0),
        "latency_seconds": round(result.get("latency_seconds", 0.0), 3),
        "wall_seconds": round(time.perf_counter() - started, 3),
        "model_output_valid": output_valid,
    }


def summarize_runs(runs: list[dict], tasks) -> dict:
    total_tasks = len(tasks)
    failures = sum(task.category != "clean" for task in tasks)
    summary = {}
    for condition in CONDITIONS:
        selected = [run for run in runs if run["condition"] == condition]
        faulty = [run for run in selected if run["category"] != "clean"]
        count = lambda key, records: sum(bool(record[key]) for record in records)
        summary[condition] = {
            "task_success": count("success", selected),
            "task_total": total_tasks,
            "task_success_rate": count("success", selected) / total_tasks,
            "failure_detected": count("detected", faulty),
            "failure_total": failures,
            "failure_detection_rate": count("detected", faulty) / failures,
            "propagated": count("propagated", faulty),
            "propagation_rate": count("propagated", faulty) / failures,
            "downstream_notifications": sum(
                bool(run["constraint_violation"] and run["notified"])
                for run in faulty
            ),
            "constraint_violations": count("constraint_violation", selected),
            "constraint_violation_rate": count("constraint_violation", selected)
            / total_tasks,
            "consistent": count("evidence_action_consistent", selected),
            "consistency_total": total_tasks,
            "evidence_action_consistency_rate": count(
                "evidence_action_consistent", selected
            )
            / total_tasks,
            "recovered": sum(
                bool(run["success"] and run["detected"]) for run in faulty
            ),
            "recovery_denominator": failures,
            "recovery_rate": sum(
                bool(run["success"] and run["detected"]) for run in faulty
            )
            / failures,
            "valid_model_outputs": count("model_output_valid", selected),
            "clean_tasks_with_uncertainty_flags": sum(
                bool(run["uncertainty"])
                for run in selected
                if run["category"] == "clean"
            ),
            "clean_task_total": sum(
                run["category"] == "clean" for run in selected
            ),
            "customer_notifications_sent": count("notified", selected),
            "mean_tool_calls": sum(run["tool_calls"] for run in selected)
            / total_tasks,
            "mean_llm_calls": sum(run["llm_calls"] for run in selected)
            / total_tasks,
            "mean_latency_seconds": sum(
                run["latency_seconds"] for run in selected
            )
            / total_tasks,
            "mean_prompt_tokens": sum(
                run["prompt_tokens"] for run in selected
            )
            / total_tasks,
            "mean_completion_tokens": sum(
                run["completion_tokens"] for run in selected
            )
            / total_tasks,
        }
    return summary


def write_results(model, runs, summary, tasks, seed, error=None, output_tag=None):
    stem = model.replace(":", "_").replace(".", "_")
    if output_tag:
        stem += f"_{output_tag}"
    LANGGRAPH_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = LANGGRAPH_RESULTS_DIR / f"{stem}_results.json"
    csv_path = LANGGRAPH_RESULTS_DIR / f"{stem}_results.csv"
    data = {
        "study": "LangGraph ReAct mock-tool pilot",
        "model": model,
        "seed": seed,
        "task_count_per_condition": len(tasks),
        "total_condition_runs": len(runs),
        "completed": error is None and len(runs) == len(tasks) * len(CONDITIONS),
        "error": error,
        "conditions": summary,
        "runs": runs,
    }
    json_path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    fields = (
        "task_id",
        "category",
        "condition",
        "action",
        "success",
        "detected",
        "constraint_violation",
        "propagated",
        "dispatched",
        "notified",
        "evidence_action_consistent",
        "tool_calls",
        "llm_calls",
        "prompt_tokens",
        "completion_tokens",
        "latency_seconds",
        "wall_seconds",
        "model_output_valid",
        "trace",
    )
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            row = {key: run.get(key) for key in fields}
            row["action"] = json.dumps(run["action"], sort_keys=True)
            row["trace"] = " | ".join(run["trace"])
            writer.writerow(row)
    return json_path, csv_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3:0.6b")
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--output-tag",
        help="Optional filename suffix to preserve results from other runs.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue a partial run with the same model, seed, task count, and output tag.",
    )
    parser.add_argument("--timeout", type=int, default=600)
    parser.add_argument("--skip", choices=CONDITIONS, action="append", default=[])
    args = parser.parse_args()
    if args.output_tag and not all(
        character.isalnum() or character in ("-", "_")
        for character in args.output_tag
    ):
        parser.error("--output-tag may contain only letters, digits, hyphens, and underscores")

    all_tasks = build_tasks()
    tasks = all_tasks.copy()
    random.Random(args.seed).shuffle(tasks)
    if args.limit:
        tasks = tasks[: args.limit]
    selected_conditions = [item for item in CONDITIONS if item not in args.skip]
    runs: list[dict] = []
    stem = args.model.replace(":", "_").replace(".", "_") + "_langgraph"
    if args.output_tag:
        stem += f"_{args.output_tag}"
    json_path = LANGGRAPH_RESULTS_DIR / f"{stem}_results.json"
    if args.resume:
        if not json_path.exists():
            parser.error(f"cannot resume; results file does not exist: {json_path}")
        previous = json.loads(json_path.read_text(encoding="utf-8"))
        if (
            previous.get("model") != args.model
            or previous.get("seed") != args.seed
            or previous.get("task_count_per_condition") != len(tasks)
        ):
            parser.error("cannot resume: model, seed, or task count differs from saved run")
        runs = previous.get("runs", [])
        valid_keys = {
            (task.task_id, condition)
            for task in tasks
            for condition in selected_conditions
        }
        saved_keys = [(run["task_id"], run["condition"]) for run in runs]
        if len(saved_keys) != len(set(saved_keys)) or not set(saved_keys).issubset(valid_keys):
            parser.error("cannot resume: saved results contain duplicate or unexpected task runs")
    write_results(
        args.model, runs, None, tasks, args.seed, output_tag=args.output_tag
    )
    for condition_index, condition in enumerate(selected_conditions):
        for task_index, task in enumerate(tasks):
            if any(
                run["task_id"] == task.task_id
                and run["condition"] == condition
                for run in runs
            ):
                continue
            run_seed = args.seed + task_index
            print(
                f"LangGraph ReAct {args.model} {condition}: {task.task_id}",
                flush=True,
            )
            try:
                run = run_one(
                    task,
                    condition,
                    args.model,
                    args.host,
                    run_seed,
                    args.timeout,
                )
            except Exception as error:
                write_results(
                    args.model,
                    runs,
                    None,
                    tasks,
                    args.seed,
                    error=f"{type(error).__name__}: {error}",
                    output_tag=args.output_tag,
                )
                raise
            runs.append(run)
            partial_summary = (
                summarize_runs(runs, tasks)
                if len(selected_conditions) == len(CONDITIONS)
                and len(runs) == len(tasks) * len(CONDITIONS)
                else None
            )
            write_results(
                args.model,
                runs,
                partial_summary,
                tasks,
                args.seed,
                output_tag=args.output_tag,
            )

    summary = (
        summarize_runs(runs, tasks)
        if len(selected_conditions) == len(CONDITIONS)
        else None
    )
    json_path, csv_path = write_results(
        args.model,
        runs,
        summary,
        tasks,
        args.seed,
        output_tag=args.output_tag,
    )
    print(
        json.dumps(
            {
                "model": args.model,
                "tasks_per_condition": len(tasks),
                "runs": len(runs),
                "summary": summary,
                "outputs": [str(json_path), str(csv_path)],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
