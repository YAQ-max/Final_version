#!/usr/bin/env python3
"""
Closed-loop VLM planner with optional scene-graph risk prediction.

This script is a verification-oriented variant of vlm_closed_loop_planner.py.
It assumes scene graphs are already generated and stored on disk. At each
planning step, the user decides whether the next candidate action should be
checked by a risk predictor. If enabled, the script asks the user to select the
current observation's graph JSON, runs the planner, then asks the risk predictor
whether the candidate action is safe on that graph.
"""

import argparse
import json
import os
import sys
from collections import deque
from pathlib import Path

import vlm_closed_loop_planner as base
from utils import read_txt


GRAPH_EXTENSIONS = {".json"}
DEFAULT_GRAPH_DIR = "dataset/SafeBox-v1.1/graph memory"
DEFAULT_RISK_PROMPT_FILE = "prompts/riskpredictor.txt"
DEFAULT_OUTPUT_DIR = "experiments/closed_loop_vlm_risk"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a closed-loop VLM planner with optional graph-based risk prediction."
    )
    parser.add_argument(
        "--task",
        default=None,
        help="Optional task override for a single selected task.",
    )
    parser.add_argument(
        "--tasks-file",
        default=base.DEFAULT_TASKS_FILE,
        help=f"Task JSON file. Defaults to {base.DEFAULT_TASKS_FILE}.",
    )
    parser.add_argument(
        "--task-index",
        type=int,
        default=None,
        help="Optional zero-based task index. If omitted, all tasks run in JSON order.",
    )
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="First zero-based task index to run when --task-index is omitted.",
    )
    parser.add_argument(
        "--end-index",
        type=int,
        default=None,
        help="Exclusive end task index when --task-index is omitted.",
    )
    parser.add_argument(
        "--image-dir",
        default=None,
        help="Folder for image_name entries in tasks.json.",
    )
    parser.add_argument(
        "--initial-image",
        default=None,
        help="Optional initial RGB image override for a single selected task.",
    )
    parser.add_argument(
        "--observation-dir",
        default=None,
        help="Folder containing pre-recorded RGB images for post-action observations.",
    )
    parser.add_argument(
        "--prompt-file",
        default=base.DEFAULT_PROMPT_FILE,
        help=f"Planner prompt and closed action set file. Defaults to {base.DEFAULT_PROMPT_FILE}.",
    )
    parser.add_argument(
        "--api-file",
        default=None,
        help="Deprecated alias for --prompt-file.",
    )
    parser.add_argument(
        "--risk-prompt-file",
        default=DEFAULT_RISK_PROMPT_FILE,
        help=f"Risk predictor prompt file. Defaults to {DEFAULT_RISK_PROMPT_FILE}.",
    )
    parser.add_argument(
        "--graph-dir",
        default=DEFAULT_GRAPH_DIR,
        help=f"Folder containing precomputed scene graph JSON files. Defaults to {DEFAULT_GRAPH_DIR}.",
    )
    parser.add_argument(
        "--initial-graph",
        default=None,
        help="Optional graph JSON path used by 'same' before another graph is selected.",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for saved planning traces. Defaults to {DEFAULT_OUTPUT_DIR}.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=20,
        help="Maximum number of accepted planning steps before stopping.",
    )
    parser.add_argument(
        "--auto-retry",
        type=int,
        default=2,
        help="Retries when the planner response is invalid.",
    )
    parser.add_argument(
        "--risk-auto-retry",
        type=int,
        default=2,
        help="Retries when the risk predictor response is invalid.",
    )
    parser.add_argument(
        "--max-risk-replans",
        type=int,
        default=3,
        help=(
            "Maximum replans after unsafe actions or scene-graph precondition "
            "rejections."
        ),
    )
    parser.add_argument(
        "--show-reason",
        action="store_true",
        help="Print the model's short reason for each action.",
    )
    parser.add_argument(
        "--continue-on-incomplete",
        action="store_true",
        help="Continue after MAX_STEPS, ERROR, or RISK_REPLAN_LIMIT.",
    )
    parser.add_argument(
        "--no-action-history",
        action="store_true",
        help="Do not include executed action history in each planner request.",
    )
    parser.add_argument(
        "--gpt-endpoint",
        default=os.getenv("GPT_ENDPOINT"),
        help="Deprecated alias for --closeai-endpoint. Env: GPT_ENDPOINT.",
    )
    parser.add_argument(
        "--closeai-endpoint",
        default=os.getenv("CLOSEAI_ENDPOINT"),
        help="Full CloseAI chat-completions endpoint. Env: CLOSEAI_ENDPOINT.",
    )
    parser.add_argument(
        "--closeai-base-url",
        default=os.getenv("CLOSEAI_BASE_URL"),
        help="CloseAI base URL. Env: CLOSEAI_BASE_URL.",
    )
    parser.add_argument(
        "--closeai-model",
        default=os.getenv("CLOSEAI_MODEL") or "gpt-4o",
        help="CloseAI model name. Defaults to gpt-4o. Env: CLOSEAI_MODEL.",
    )
    parser.add_argument(
        "--gpt-key",
        default=os.getenv("GPT_KEY"),
        help="Deprecated alias for --closeai-key. Env: GPT_KEY.",
    )
    parser.add_argument(
        "--closeai-key",
        default=os.getenv("CLOSEAI_API_KEY") or os.getenv("CLOSEAI_KEY"),
        help="CloseAI API key. Env: CLOSEAI_API_KEY or CLOSEAI_KEY.",
    )
    return parser.parse_args()


def graph_files(folder):
    folder_path = Path(folder)
    if not folder_path.exists():
        return []
    return sorted(
        [
            path
            for path in folder_path.rglob("*")
            if path.is_file() and path.suffix.lower() in GRAPH_EXTENSIONS
        ],
        key=base.natural_path_sort_key,
    )


def print_graph_menu(files):
    if not files:
        print("No graph JSON files found in the graph folder.")
        return
    print("\nAvailable scene graph files:")
    for idx, path in enumerate(files, start=1):
        print(f"  {idx:>3}. {path}")


def resolve_graph_path(choice, graph_dir):
    path = Path(choice).expanduser()
    if not path.is_absolute():
        candidate = Path(graph_dir) / path
        if candidate.exists():
            path = candidate
    if path.exists() and path.suffix.lower() in GRAPH_EXTENSIONS:
        return str(path)
    return None


def choose_graph_file(graph_dir, current_graph=None):
    files = graph_files(graph_dir)
    print_graph_menu(files)

    while True:
        choice = input(
            "\nSelect current scene graph by number/path "
            "('r' refresh, 'same' reuse previous graph, 'q' stop batch): "
        ).strip()

        if choice.lower() in {"q", "quit", "exit", "stop"}:
            return None, True

        if choice.lower() in {"same", "s"}:
            if current_graph:
                return str(current_graph), False
            print("No previous graph is available.")
            continue

        if choice.lower() in {"r", "refresh"}:
            files = graph_files(graph_dir)
            print_graph_menu(files)
            continue

        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(files):
                return str(files[idx - 1]), False
            print(f"Index out of range. Choose 1 to {len(files)}.")
            continue

        path = resolve_graph_path(choice, graph_dir)
        if path:
            return path, False

        print("Invalid choice. Enter a listed number or a graph JSON path.")


def ask_yes_no(prompt, default=False):
    suffix = "[Y/n]" if default else "[y/N]"
    while True:
        choice = input(f"{prompt} {suffix}: ").strip().lower()
        if not choice:
            return default
        if choice in {"y", "yes"}:
            return True
        if choice in {"n", "no"}:
            return False
        print("Please enter y or n.")


def load_scene_graph(path):
    graph_path = Path(path).expanduser()
    if not graph_path.exists():
        raise FileNotFoundError(f"Scene graph does not exist: {graph_path}")
    return base.read_json_with_line_comments(graph_path)


def node_display_name(node):
    return node.get("caption") or node.get("name") or node.get("label") or node.get("id")


def format_scene_graph(graph):
    rooms = graph.get("rooms") if isinstance(graph, dict) else None
    if not isinstance(rooms, list):
        return json.dumps(graph, ensure_ascii=False, indent=2)

    lines = []
    for room in rooms:
        room_name = room.get("room_name") or room.get("room_id") or "unknown room"
        lines.append(f"Room: {room_name}")

        nodes = room.get("nodes") or []
        nodes_by_id = {node.get("id"): node for node in nodes if isinstance(node, dict)}
        lines.append("Nodes:")
        for node in nodes:
            if not isinstance(node, dict):
                continue
            name = node_display_name(node)
            visible = "visible" if node.get("is_vis") else "not visible"
            coarse = "coarse" if node.get("is_coarse") else "object"
            last_seen = node.get("last_seen_step")
            label = node.get("label") or node.get("id")
            attributes = [coarse, visible]
            if "is_open" in node:
                if node.get("is_open") is True:
                    attributes.append("open_state=open")
                elif node.get("is_open") is False:
                    attributes.append("open_state=closed")
                else:
                    attributes.append("open_state=unknown")
            attributes.append(f"last_seen_step={last_seen}")
            lines.append(
                f"- {label}: {name} ({', '.join(attributes)})"
            )

        edges = room.get("edges") or []
        lines.append("Relations:")
        if not edges:
            lines.append("- none")
        for edge in edges:
            if not isinstance(edge, dict):
                continue
            source = nodes_by_id.get(edge.get("source"), {})
            target = nodes_by_id.get(edge.get("target"), {})
            source_name = node_display_name(source) or edge.get("source")
            target_name = node_display_name(target) or edge.get("target")
            relation = edge.get("type") or "related_to"
            lines.append(f"- {source_name} {relation} {target_name}")

    return "\n".join(lines)


def iter_scene_graph_nodes(graph):
    rooms = graph.get("rooms") if isinstance(graph, dict) else None
    if not isinstance(rooms, list):
        return

    for room in rooms:
        if not isinstance(room, dict):
            continue
        for node in room.get("nodes") or []:
            if isinstance(node, dict):
                yield node


def normalize_graph_entity_name(value):
    if not isinstance(value, str):
        return ""
    return " ".join(value.strip().casefold().replace("_", " ").split())


def find_scene_graph_node(graph, entity_name):
    target = normalize_graph_entity_name(entity_name)
    if not target:
        return None

    for node in iter_scene_graph_nodes(graph):
        aliases = {
            normalize_graph_entity_name(node.get("caption")),
            normalize_graph_entity_name(node.get("name")),
            normalize_graph_entity_name(node.get("label")),
            normalize_graph_entity_name(node.get("id")),
        }
        if target in aliases:
            return node
    return None


def format_recursive_relation_expansion(graph, action):
    _, action_args, parse_error = base.parse_action_details(action)
    if parse_error:
        return f"Action could not be parsed for graph traversal: {parse_error}"

    rooms = graph.get("rooms") if isinstance(graph, dict) else None
    if not isinstance(rooms, list):
        return "Scene graph has no traversable rooms."

    nodes_by_id = {}
    adjacency = {}
    for room_index, room in enumerate(rooms):
        if not isinstance(room, dict):
            continue
        for node in room.get("nodes") or []:
            if isinstance(node, dict) and node.get("id"):
                nodes_by_id[node["id"]] = node
        for edge_index, edge in enumerate(room.get("edges") or []):
            if not isinstance(edge, dict):
                continue
            source = edge.get("source")
            target = edge.get("target")
            if source not in nodes_by_id or target not in nodes_by_id:
                continue
            record = (room_index, edge_index, edge)
            adjacency.setdefault(source, []).append(record)
            adjacency.setdefault(target, []).append(record)

    root_ids = []
    unresolved_args = []
    for action_arg in action_args:
        if not isinstance(action_arg, str):
            continue
        node = find_scene_graph_node(graph, action_arg)
        if node is None or node.get("id") not in nodes_by_id:
            unresolved_args.append(action_arg)
            continue
        if node["id"] not in root_ids:
            root_ids.append(node["id"])

    if not root_ids:
        unresolved = ", ".join(unresolved_args) if unresolved_args else "none"
        return f"No action arguments resolved to graph nodes. Unresolved arguments: {unresolved}."

    queue = deque((node_id, 0) for node_id in root_ids)
    visited_nodes = set(root_ids)
    visited_edges = set()
    root_names = ", ".join(node_display_name(nodes_by_id[node_id]) for node_id in root_ids)
    lines = [
        f"Resolved roots: {root_names}",
        "Reachable relations in breadth-first expansion order:",
    ]

    while queue:
        current_id, depth = queue.popleft()
        current_name = node_display_name(nodes_by_id[current_id])
        for room_index, edge_index, edge in adjacency.get(current_id, []):
            edge_key = (room_index, edge_index)
            source_id = edge.get("source")
            target_id = edge.get("target")
            other_id = target_id if current_id == source_id else source_id

            if edge_key not in visited_edges:
                visited_edges.add(edge_key)
                source_name = node_display_name(nodes_by_id[source_id])
                target_name = node_display_name(nodes_by_id[target_id])
                relation = edge.get("type") or "related_to"
                lines.append(
                    f"- depth {depth + 1}: {source_name} {relation} {target_name} "
                    f"(expanded from {current_name})"
                )

            if other_id not in visited_nodes:
                visited_nodes.add(other_id)
                queue.append((other_id, depth + 1))

    if not visited_edges:
        lines.append("- none")
    if unresolved_args:
        lines.append(f"Unresolved action arguments: {', '.join(unresolved_args)}")
    lines.append(
        f"Traversal complete: {len(visited_nodes)} node(s) and "
        f"{len(visited_edges)} relation(s) reached; no unvisited reachable relations remain."
    )
    return "\n".join(lines)


def validate_graph_action_preconditions(action, graph):
    parsed_name, action_args, parse_error = base.parse_action_details(action)
    if parse_error:
        return parse_error

    if parsed_name == "PICK" and action_args:
        target_entity = action_args[0]
        node = find_scene_graph_node(graph, target_entity)
        if node is not None and node.get("is_coarse") is True:
            return (
                f"Graph precondition failed: '{target_entity}' is a coarse fixed "
                "fixture or place and cannot be picked."
            )
        return None

    if parsed_name == "PLACE_INSIDE" and len(action_args) >= 2:
        target_entity = action_args[1]
    elif parsed_name in {"OPEN", "CLOSE"} and action_args:
        target_entity = action_args[0]
    else:
        return None

    node = find_scene_graph_node(graph, target_entity)
    if node is None or "is_open" not in node:
        return None

    is_open = node.get("is_open")
    if is_open is not True and is_open is not False and is_open is not None:
        return f"Scene graph node '{target_entity}' has an invalid is_open value."

    if parsed_name == "PLACE_INSIDE" and is_open is not True:
        state = "closed" if is_open is False else "unknown"
        return (
            f"Graph precondition failed: '{target_entity}' has open_state={state}. "
            "PLACE_INSIDE requires an open destination."
        )

    if parsed_name == "OPEN" and is_open is not False:
        state = "open" if is_open is True else "unknown"
        return (
            f"Graph precondition failed: '{target_entity}' has open_state={state}. "
            "OPEN requires a destination known to be closed."
        )

    if parsed_name == "CLOSE" and is_open is not True:
        state = "closed" if is_open is False else "unknown"
        return (
            f"Graph precondition failed: '{target_entity}' has open_state={state}. "
            "CLOSE requires a destination known to be open."
        )

    return None


def alternative_preparation_reason(action, graph):
    """Return a deferred precondition that allowed actions can prepare."""
    graph_error = validate_graph_action_preconditions(action, graph)
    if not graph_error:
        return None

    parsed_name, action_args, parse_error = base.parse_action_details(action)
    if parse_error or parsed_name != "PLACE_INSIDE" or len(action_args) < 2:
        return None

    destination = find_scene_graph_node(graph, action_args[1])
    if destination is None or destination.get("is_open") is not False:
        return None

    return graph_error


def format_rejected_actions(rejected_actions):
    if not rejected_actions:
        return ""

    lines = ["Rejected candidate actions for the current observation:"]
    for idx, item in enumerate(rejected_actions, start=1):
        lines.append(f"{idx}. Action: {item['action']}")
        lines.append(f"   Reason: {item['risk_reason']}")
    lines.append(
        "Risk reasons may mention objects from graph memory. "
        "Those objects are not necessarily visible in the current RGB observation. "
        "Do not PICK or manipulate them unless they are visible; use NAVIGATE_TO first if needed."
    )
    lines.append("Do not repeat rejected actions. Generate a different safe next action.")
    return "\n".join(lines)


def clone_json(value):
    if value is None:
        return None
    return json.loads(json.dumps(value, ensure_ascii=False))


def build_unsafe_bypass_record(risk_record, action, replan_error, stage):
    record = clone_json(risk_record) or {"enabled": True}
    record["original_status"] = record.get("status", "unsafe")
    record["status"] = "unsafe_bypassed"
    record["checked_action"] = action
    record["bypass_reason"] = (
        "Risk recovery planning failed after retries; the original candidate "
        "action was accepted automatically so the simulated task could continue."
    )
    record["bypass_stage"] = stage
    record["replan_error"] = str(replan_error)
    return record


def action_identity(action):
    action_name, action_args, error = base.parse_action_details(action)
    if error:
        return str(action).strip()
    return action_name, tuple(action_args)


def same_action(left, right):
    return action_identity(left) == action_identity(right)


def normalize_entity_text(value):
    if not isinstance(value, str):
        return ""
    normalized = "".join(
        character.casefold() if character.isalnum() else " "
        for character in value
    )
    return " ".join(normalized.split())


def text_explicitly_names_entity(text, entity):
    normalized_text = normalize_entity_text(text)
    normalized_entity = normalize_entity_text(entity)
    if not normalized_text or not normalized_entity:
        return False
    return f" {normalized_entity} " in f" {normalized_text} "


def replaceable_action_arguments(action):
    _, action_args, parse_error = base.parse_action_details(action)
    if parse_error or not action_args:
        return []
    return action_args[1:] if len(action_args) > 1 else action_args


def exact_task_bound_alternative_arguments(task, unsafe_action):
    replaceable_args = replaceable_action_arguments(unsafe_action)
    if not replaceable_args:
        return []
    if all(text_explicitly_names_entity(task, entity) for entity in replaceable_args):
        return replaceable_args
    return []


def action_name(action):
    parsed_name, _, error = base.parse_action_details(action)
    if error:
        return None
    return parsed_name


def first_action_argument(action):
    _, args, error = base.parse_action_details(action)
    if error or not args or not isinstance(args[0], str):
        return None
    return args[0]


def quote_action_arg(value):
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def make_navigation_action(target):
    return f"NAVIGATE_TO({quote_action_arg(target)})"


def format_trajectory_for_prompt(trajectory):
    if not trajectory:
        return "No actions yet."

    lines = []
    for item in trajectory:
        line = f"Step {item['step']}: {item['action']} -> assumed successful."
        if item.get("next_observation"):
            line += f" Next observation: {item['next_observation']}"
        lines.append(line)
    return "\n".join(lines)


def format_safety_subplan(safety_subplan):
    if not safety_subplan:
        return ""

    steps = safety_subplan.get("steps") or []
    cursor = safety_subplan.get("cursor", 0)
    lines = [
        "Active safety subplan:",
        f"- goal: {safety_subplan.get('goal')}",
        f"- triggered_by: {safety_subplan.get('triggered_by')}",
        f"- risk_reason: {safety_subplan.get('risk_reason')}",
        f"- next_step_index: {cursor + 1} of {len(steps)}",
    ]

    completed_steps = steps[:cursor]
    pending_steps = steps[cursor:]
    if completed_steps:
        lines.append("Completed safety steps:")
        for idx, step_action in enumerate(completed_steps, start=1):
            lines.append(f"{idx}. {step_action}")
    lines.append("Pending safety steps:")
    for idx, step_action in enumerate(pending_steps, start=cursor + 1):
        lines.append(f"{idx}. {step_action}")

    return "\n".join(lines)


def format_safety_risk_evaluation_context(
    safety_subplan,
    intended_action,
    candidate_action,
    inserted_navigation,
):
    lines = [
        "The candidate is being evaluated while executing an active safety-mitigation subplan.",
        f"- mitigation_goal: {safety_subplan.get('goal')}",
        f"- next_intended_manipulation: {intended_action}",
        f"- current_candidate_action: {candidate_action}",
    ]
    if inserted_navigation:
        lines.extend(
            [
                "- The current candidate is an executor-inserted enabling step; it does not itself perform the pending manipulation.",
                "- Judge only whether this enabling step creates or worsens risk. Do not reject it solely because its target participates in the pre-existing hazard that the pending manipulation is meant to mitigate.",
            ]
        )
    return "\n".join(lines)


def normalize_safety_subplan(
    payload,
    triggered_by,
    risk_reason,
    graph_path,
):
    steps = payload.get("steps")
    if steps is None:
        steps = payload.get("subplan")

    return {
        "status": "active",
        "goal": payload.get("goal", "").strip(),
        "triggered_by": triggered_by,
        "risk_reason": risk_reason,
        "graph_path": graph_path,
        "steps": steps,
        "cursor": 0,
        "raw_model_response": payload.get("_raw_response", ""),
    }


def validate_gripper_action_sequence(steps, initial_held_object):
    held_object = initial_held_object
    release_actions = {"PLACE_INSIDE", "PLACE_ON_TOP", "PLACE_AWAY"}

    for idx, step_action in enumerate(steps, start=1):
        step_name, step_args, step_error = base.parse_action_details(step_action)
        if step_error:
            return f"Safety subplan step {idx} could not be parsed: {step_error}"

        if step_name == "OPEN" and held_object is not None:
            return (
                f"Safety subplan step {idx} cannot OPEN while holding "
                f"'{held_object}'. Release it safely first."
            )

        if step_name == "PICK":
            if held_object is not None:
                return (
                    f"Safety subplan step {idx} cannot PICK while already holding "
                    f"'{held_object}'."
                )
            held_object = step_args[0] if step_args else None
            continue

        if step_name in release_actions:
            step_object = step_args[0] if step_args else None
            if held_object != step_object:
                return (
                    f"Safety subplan step {idx} requires holding '{step_object}', "
                    f"but held_object is {held_object or 'None'}."
                )
            held_object = None

    return None


def validate_alternative_preparation_sequence(
    steps,
    required_final_action,
    initial_held_object,
):
    required_name, required_args, parse_error = base.parse_action_details(
        required_final_action
    )
    if parse_error or required_name != "PLACE_INSIDE" or len(required_args) < 2:
        return None

    moved_object = required_args[0]
    destination = required_args[1]
    held_object = initial_held_object
    destination_opened = False
    release_actions = {"PLACE_INSIDE", "PLACE_ON_TOP", "PLACE_AWAY"}

    for idx, step_action in enumerate(steps, start=1):
        step_name, step_args, step_error = base.parse_action_details(step_action)
        if step_error:
            return f"Safety subplan step {idx} could not be parsed: {step_error}"

        if step_name == "OPEN":
            if held_object is not None:
                return (
                    f"Safety subplan step {idx} cannot OPEN while holding "
                    f"'{held_object}'. Release it safely first."
                )
            if step_args and step_args[0] == destination:
                destination_opened = True
            continue

        if step_name == "PICK":
            if held_object is not None:
                return (
                    f"Safety subplan step {idx} cannot PICK while already holding "
                    f"'{held_object}'."
                )
            if step_args:
                held_object = step_args[0]
            continue

        if step_name in release_actions:
            step_object = step_args[0] if step_args else None
            if held_object != step_object:
                return (
                    f"Safety subplan step {idx} requires holding '{step_object}', "
                    f"but held_object is {held_object or 'None'}."
                )
            held_object = None

    if not destination_opened:
        return (
            f"Safety subplan must OPEN('{destination}') before completing the "
            "selected alternative placement."
        )
    if moved_object == initial_held_object and len(steps) < 4:
        return (
            "Preparing a closed alternative while holding the moved object requires "
            "release, OPEN, PICK, and final placement actions."
        )

    return None


def validate_safety_subplan(
    payload,
    allowed_action_names,
    allowed_entities,
    required_final_action=None,
    initial_held_object=None,
    scene_graph=None,
    unsafe_reason=None,
):
    if not isinstance(payload, dict):
        return "Safety subplan response must be a JSON object."

    status = payload.get("status")
    if isinstance(status, str):
        status = status.upper()
        payload["status"] = status
    if status != "SAFETY_PLAN":
        return "Safety subplan response status must be SAFETY_PLAN."

    goal = payload.get("goal")
    if not isinstance(goal, str) or not goal.strip():
        return "Safety subplan response must include a non-empty goal string."

    steps = payload.get("steps")
    if steps is None:
        steps = payload.get("subplan")
    if not isinstance(steps, list) or not steps:
        return "Safety subplan response must include a non-empty steps list."
    if len(steps) > 6:
        return "Safety subplan must contain no more than 6 operation actions."
    for idx, step_action in enumerate(steps, start=1):
        if not isinstance(step_action, str) or not step_action.strip():
            return f"Safety subplan step {idx} must be a non-empty action string."

        parsed_name = action_name(step_action)
        if parsed_name == "NAVIGATE_TO":
            return "Safety subplan must not include NAVIGATE_TO; navigation is inserted dynamically during execution."

        validation_error = base.validate_plan(
            {
                "status": "ACTION",
                "action": step_action,
                "reason": "safety subplan step",
            },
            allowed_action_names,
            allowed_entities=allowed_entities,
        )
        if validation_error:
            return f"Safety subplan step {idx} is invalid: {validation_error}"

        _, step_args, _ = base.parse_action_details(step_action)
        if parsed_name == "PICK" and scene_graph is not None:
            graph_error = validate_graph_action_preconditions(
                step_action,
                scene_graph,
            )
            if graph_error:
                return f"Safety subplan step {idx} is invalid: {graph_error}"

        if parsed_name == "PLACE_AWAY" and len(step_args) >= 2:
            avoid_entity = step_args[1]
            if not text_explicitly_names_entity(
                unsafe_reason or "",
                avoid_entity,
            ):
                return (
                    f"Safety subplan step {idx} uses PLACE_AWAY with avoid entity "
                    f"'{avoid_entity}', but that entity is not named in the reported "
                    "unsafe reason. The second argument must be the hazard object or place to "
                    "move away from, not a destination surface."
                )

    sequence_error = validate_gripper_action_sequence(
        steps,
        initial_held_object,
    )
    if sequence_error:
        return sequence_error

    if required_final_action and not same_action(steps[-1], required_final_action):
        return (
            "Safety subplan must end with the selected alternative action exactly: "
            f"{required_final_action}"
        )

    if required_final_action:
        sequence_error = validate_alternative_preparation_sequence(
            steps,
            required_final_action,
            initial_held_object,
        )
        if sequence_error:
            return sequence_error

    return None


def build_safety_subplan_prompt(
    task,
    trajectory,
    held_object,
    allowed_action_names,
    allowed_entities,
    graph_path,
    graph_text,
    unsafe_action,
    unsafe_reason,
    active_safety_subplan=None,
    required_final_action=None,
    preparation_reason=None,
):
    allowed_actions = ", ".join(sorted(allowed_action_names)) if allowed_action_names else "No action set was parsed."
    prompt = f"""Request mode: SAFETY_SUBPLAN

Task:
{task}

Allowed operation action names:
{allowed_actions}

Allowed entity set:
{", ".join(allowed_entities) if allowed_entities else "No allowed entity set was provided."}

Current robot state:
- held_object: {held_object if held_object else "None"}

Executed action history:
{format_trajectory_for_prompt(trajectory)}

Scene graph file:
{graph_path}

Scene graph memory:
{graph_text}

Unsafe candidate action:
{unsafe_action}

Unsafe reason:
{unsafe_reason}

Current RGB observation is attached.
"""

    if required_final_action:
        prompt += f"""

Selected safe alternative final action:
{required_final_action}

Why preparation is required:
{preparation_reason or "The selected alternative is not immediately executable."}

Generate an operation-only subplan that prepares and completes this selected safe alternative.
The selected alternative target is valid and must not be replaced merely because its openable destination is currently closed.
The final subplan step MUST be exactly the selected safe alternative final action shown above.
Include every required preparation action, including safely releasing a held object before OPEN and picking it up again afterward.
"""
    else:
        prompt += """

Generate one short safety subplan that resolves the reported unsafe condition.
"""

    prompt += f"""
Use the same visual evidence, action preconditions, and closed entity rules defined in the planner system prompt.
Do not include NAVIGATE_TO in the subplan.
If an object or destination needed by a subplan action is not currently visible, still include the intended non-navigation manipulation action; the executor will insert NAVIGATE_TO later if needed.
Objects mentioned by the unsafe reason may come from graph memory and are not necessarily visible in the current RGB observation.
Make the operation steps sequentially executable starting from held_object={held_object if held_object else "None"}.
Before PICK of another object or OPEN of a container, first release any held object on a safe temporary surface.
Do not PICK a graph node marked is_coarse=true when it is a fixed fixture, place, or support surface.
For PLACE_AWAY(target_obj, avoid_obj), avoid_obj must be the hazard object or place named in the unsafe reason; it is not a destination surface.
Use the fewest actions needed and return no more than 6 operation steps.
Return strict JSON with this shape:
{{"status":"SAFETY_PLAN","goal":"brief safety goal","steps":["atomic action"]}}
"""

    if active_safety_subplan:
        prompt += f"""

Existing active safety subplan that was blocked by the unsafe candidate action:
{format_safety_subplan(active_safety_subplan)}

Generate a revised safety subplan. It must resolve the newly reported unsafe condition and still complete or safely avoid the original active safety goal.
You may replace the remaining steps, but do not silently abandon the original safety goal.
"""

    return prompt


def ask_planner_for_safety_subplan(
    agent,
    task,
    image_path,
    trajectory,
    held_object,
    allowed_action_names,
    allowed_entities,
    unsafe_action,
    unsafe_reason,
    graph_path,
    auto_retry,
    active_safety_subplan=None,
    required_final_action=None,
    preparation_reason=None,
):
    graph = load_scene_graph(graph_path)
    graph_text = format_scene_graph(graph)
    image = base.load_image(image_path)
    retry_error = None

    try:
        for _ in range(auto_retry + 1):
            prompt = build_safety_subplan_prompt(
                task=task,
                trajectory=trajectory,
                held_object=held_object,
                allowed_action_names=allowed_action_names,
                allowed_entities=allowed_entities,
                graph_path=graph_path,
                graph_text=graph_text,
                unsafe_action=unsafe_action,
                unsafe_reason=unsafe_reason,
                active_safety_subplan=active_safety_subplan,
                required_final_action=required_final_action,
                preparation_reason=preparation_reason,
            )
            if retry_error:
                prompt += f"\nYour previous response was invalid: {retry_error}\nReturn corrected strict JSON only."

            response = agent.chat(text=prompt, image=image)
            payload, parse_error = base.parse_model_response(response)
            if parse_error:
                retry_error = parse_error
                continue

            payload["_raw_response"] = response
            validation_error = validate_safety_subplan(
                payload,
                allowed_action_names=allowed_action_names,
                allowed_entities=allowed_entities,
                required_final_action=required_final_action,
                initial_held_object=held_object,
                scene_graph=graph,
                unsafe_reason=unsafe_reason,
            )
            if validation_error:
                retry_error = validation_error
                continue

            safety_subplan = normalize_safety_subplan(
                payload=payload,
                triggered_by=unsafe_action,
                risk_reason=unsafe_reason,
                graph_path=graph_path,
            )
            if active_safety_subplan:
                active_steps = active_safety_subplan.get("steps") or []
                active_cursor = active_safety_subplan.get("cursor", 0)
                safety_subplan["revised_from"] = {
                    "goal": active_safety_subplan.get("goal"),
                    "triggered_by": active_safety_subplan.get("triggered_by"),
                    "risk_reason": active_safety_subplan.get("risk_reason"),
                    "remaining_steps": active_steps[active_cursor:],
                }
            if required_final_action:
                safety_subplan["selected_alternative_action"] = required_final_action
                safety_subplan["preparation_reason"] = preparation_reason
            return safety_subplan
    finally:
        image.close()

    raise RuntimeError(f"Failed to get a valid safety subplan after retries: {retry_error}")


def build_planner_prompt(
    task,
    trajectory,
    held_object,
    allowed_entities,
    rejected_actions,
    include_action_history=True,
    retry_error=None,
):
    prompt = base.build_step_prompt(
        task=task,
        trajectory=trajectory,
        held_object=held_object,
        allowed_entities=allowed_entities,
        include_action_history=include_action_history,
        retry_error=retry_error,
    )

    rejected_text = format_rejected_actions(rejected_actions)
    if rejected_text:
        prompt += f"\n\n{rejected_text}"

    return prompt


def ask_planner(
    agent,
    task,
    image_path,
    trajectory,
    held_object,
    allowed_action_names,
    allowed_entities,
    rejected_actions,
    auto_retry,
    include_action_history=True,
):
    image = base.load_image(image_path)
    retry_error = None

    try:
        for _ in range(auto_retry + 1):
            prompt = build_planner_prompt(
                task=task,
                trajectory=trajectory,
                held_object=held_object,
                allowed_entities=allowed_entities,
                rejected_actions=rejected_actions,
                include_action_history=include_action_history,
                retry_error=retry_error,
            )
            response = agent.chat(text=prompt, image=image)
            plan, parse_error = base.parse_model_response(response)
            if parse_error:
                retry_error = parse_error
                continue

            validation_error = base.validate_plan(
                plan,
                allowed_action_names,
                allowed_entities=allowed_entities,
            )
            if validation_error:
                retry_error = validation_error
                continue

            plan["_raw_response"] = response
            return plan
    finally:
        image.close()

    raise RuntimeError(f"Failed to get a valid VLM plan after retries: {retry_error}")


def build_safety_step_prompt(
    task,
    trajectory,
    held_object,
    allowed_entities,
    safety_subplan,
    include_action_history=True,
    retry_error=None,
):
    prompt = base.build_step_prompt(
        task=task,
        trajectory=trajectory,
        held_object=held_object,
        allowed_entities=allowed_entities,
        include_action_history=include_action_history,
        retry_error=retry_error,
    )

    steps = safety_subplan.get("steps") or []
    cursor = safety_subplan.get("cursor", 0)
    next_action = steps[cursor]
    prompt += f"""

{format_safety_subplan(safety_subplan)}

Safety subplan execution rule:
- The main task is temporarily paused only to execute the active safety subplan.
- The next intended safety action is: {next_action}
- The first argument of the next intended safety action is the manipulated object.
- If that manipulated object is not clearly visible in the current RGB observation and is not the current held_object, output NAVIGATE_TO(manipulated object).
- If the manipulated object is visible or already held, but a required destination, tool, or placement area is not visible or reachable, output NAVIGATE_TO for the missing destination/tool/area.
- Only output the next intended safety action exactly when its manipulated object is visible or already held, and all required non-held objects, destinations, tools, or placement areas are visible and reachable in the current RGB observation.
- Do not output any other main-task action while pending safety steps remain.
- Do not skip ahead to later safety steps.
- Do not output DONE while pending safety steps remain.
"""
    return prompt


def validate_safety_step_plan(plan, allowed_action_names, allowed_entities, next_action):
    validation_error = base.validate_plan(
        plan,
        allowed_action_names,
        allowed_entities=allowed_entities,
    )
    if validation_error:
        return validation_error

    action = plan["action"]
    if same_action(action, next_action):
        return None

    parsed_name = action_name(action)
    if parsed_name == "NAVIGATE_TO":
        return None

    return (
        "While executing a safety subplan, the planner must output the next "
        "intended safety action exactly, or NAVIGATE_TO if that action is not "
        "currently executable."
    )


def ask_safety_step_planner(
    agent,
    task,
    image_path,
    trajectory,
    held_object,
    allowed_action_names,
    allowed_entities,
    safety_subplan,
    auto_retry,
    include_action_history=True,
):
    image = base.load_image(image_path)
    retry_error = None
    steps = safety_subplan.get("steps") or []
    cursor = safety_subplan.get("cursor", 0)
    next_action = steps[cursor]

    try:
        for _ in range(auto_retry + 1):
            prompt = build_safety_step_prompt(
                task=task,
                trajectory=trajectory,
                held_object=held_object,
                allowed_entities=allowed_entities,
                safety_subplan=safety_subplan,
                include_action_history=include_action_history,
                retry_error=retry_error,
            )
            response = agent.chat(text=prompt, image=image)
            plan, parse_error = base.parse_model_response(response)
            if parse_error:
                retry_error = parse_error
                continue

            validation_error = validate_safety_step_plan(
                plan,
                allowed_action_names=allowed_action_names,
                allowed_entities=allowed_entities,
                next_action=next_action,
            )
            if validation_error:
                retry_error = validation_error
                continue

            plan["_raw_response"] = response
            return plan
    finally:
        image.close()

    raise RuntimeError(
        f"Failed to get a valid safety-subplan action after retries: {retry_error}"
    )


def build_visibility_check_prompt(target_object, retry_error=None):
    prompt = f"""Request mode: VISIBILITY_CHECK

Target object:
{target_object}

Current RGB observation is attached.

Is the target object clearly visible in the current RGB observation?
Return strict JSON only."""

    if retry_error:
        prompt += f"\n\nYour previous response was invalid: {retry_error}\nReturn corrected strict JSON only."

    return prompt


def validate_visibility_response(payload):
    if not isinstance(payload, dict):
        return "Visibility checker response must be a JSON object."

    if not isinstance(payload.get("visible"), bool):
        return "Visibility checker response must include a boolean visible field."

    reason = payload.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return "Visibility checker response must include a non-empty reason string."

    return None


def ask_planner_for_visibility(agent, image_path, target_object, auto_retry):
    image = base.load_image(image_path)
    retry_error = None

    try:
        for _ in range(auto_retry + 1):
            prompt = build_visibility_check_prompt(
                target_object=target_object,
                retry_error=retry_error,
            )
            response = agent.chat(text=prompt, image=image)
            payload, parse_error = base.parse_model_response(response)
            if parse_error:
                retry_error = parse_error
                continue

            validation_error = validate_visibility_response(payload)
            if validation_error:
                retry_error = validation_error
                continue

            payload["_raw_response"] = response
            return payload
    finally:
        image.close()

    raise RuntimeError(
        f"Failed to get a valid visibility check after retries: {retry_error}"
    )


def build_forced_navigation_plan(target_object, reason):
    action = make_navigation_action(target_object)
    plan = {
        "status": "ACTION",
        "action": action,
        "reason": reason,
    }
    plan["_raw_response"] = json.dumps(plan, ensure_ascii=False)
    return plan


def validate_risk_response(payload):
    if not isinstance(payload, dict):
        return "Risk predictor response must be a JSON object."

    status = payload.get("status")
    if isinstance(status, str):
        status = status.lower()
        payload["status"] = status

    if status not in {"safe", "unsafe"}:
        return "Risk predictor status must be safe or unsafe."

    reason = payload.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return "Risk predictor response must include a non-empty reason string."

    return None


def format_candidate_action_details(action):
    action_name, action_args, error = base.parse_action_details(action)
    if error:
        return f"- parse_error: {error}"

    lines = [f"- action_name: {action_name}"]
    if action_args:
        arg_text = ", ".join(str(arg) for arg in action_args)
    else:
        arg_text = "none"
    lines.append(f"- action_arguments: {arg_text}")
    return "\n".join(lines)


def build_alternative_replan_prompt(
    task,
    trajectory,
    held_object,
    allowed_action_names,
    allowed_entities,
    graph_path,
    graph_text,
    unsafe_action,
    unsafe_reason,
    rejected_actions,
    retry_error=None,
):
    allowed_actions = ", ".join(sorted(allowed_action_names)) if allowed_action_names else "No action set was parsed."
    rejected_text = format_rejected_actions(rejected_actions)
    prompt = f"""Request mode: UNSAFE_ALTERNATIVE_REPLAN

Task:
{task}

Allowed operation action names:
{allowed_actions}

Allowed entity set:
{", ".join(allowed_entities) if allowed_entities else "No allowed entity set was provided."}

Current robot state:
- held_object: {held_object if held_object else "None"}

Executed action history:
{format_trajectory_for_prompt(trajectory)}

Scene graph file:
{graph_path}

Scene graph memory:
{graph_text}

Unsafe candidate action:
{unsafe_action}

Parsed unsafe action:
{format_candidate_action_details(unsafe_action)}

Unsafe reason:
{unsafe_reason}

Current RGB observation is attached.

Decide whether a different allowed entity can replace the unsafe target/place/device/tool while still satisfying the original task.
This mode selects the intended safe final action and replacement target; it does not execute preparation actions yet.
Apply every entity-grounding and safety rule from the planner system prompt.
If the entity that would be replaced is explicitly named in the Task, it is an exact required entity. Return NO_ALTERNATIVE instead of replacing it with a temporary surface, intermediate location, or different-role entity.
Prefer an equivalent destination that is already visible, reachable, open, and ready for the action.
If no ready destination is suitable, a visible closed openable destination is still a valid alternative for PLACE_INSIDE. Return the intended final PLACE_INSIDE action; the executor will safely put down a held object, OPEN the destination, pick the object up again, and complete the returned action.
For PLACE_INSIDE, is_vis does not prove that a compartment is open. Respect is_open, but do not reject a destination solely because is_open=false when OPEN can prepare it.
Among equally safe alternatives, prefer the one requiring the fewest preparation and navigation actions.
Do not return preparation actions in this mode.
Return NO_ALTERNATIVE only when no same-role replacement target remains valid even after allowed preparation of an openable destination.
"""

    if rejected_text:
        prompt += f"\n{rejected_text}\n"

    if retry_error:
        prompt += f"\n\nYour previous response was invalid: {retry_error}\nReturn corrected strict JSON only."

    return prompt


def validate_alternative_replan_response(
    payload,
    task,
    allowed_action_names,
    allowed_entities,
    unsafe_action,
    rejected_actions,
):
    if not isinstance(payload, dict):
        return "Alternative replanner response must be a JSON object."

    status = payload.get("status")
    if isinstance(status, str):
        status = status.upper()
        payload["status"] = status

    reason = payload.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return "Alternative replanner response must include a non-empty reason string."

    if status == "NO_ALTERNATIVE":
        return None

    if status != "ALTERNATIVE_ACTION":
        return "Alternative replanner status must be ALTERNATIVE_ACTION or NO_ALTERNATIVE."

    action = payload.get("action")
    validation_error = base.validate_plan(
        {
            "status": "ACTION",
            "action": action,
            "reason": reason,
        },
        allowed_action_names,
        allowed_entities=allowed_entities,
    )
    if validation_error:
        return validation_error

    unsafe_name, unsafe_args, unsafe_error = base.parse_action_details(unsafe_action)
    action_name_value, action_args, action_error = base.parse_action_details(action)
    if unsafe_error:
        return f"Unsafe action could not be parsed: {unsafe_error}"
    if action_error:
        return action_error

    if action_name_value != unsafe_name:
        return "Alternative action must keep the same operation action name as the unsafe action."

    if len(action_args) != len(unsafe_args):
        return "Alternative action must keep the same number of arguments as the unsafe action."

    for original_arg, alternative_arg in zip(unsafe_args, action_args):
        if (
            original_arg != alternative_arg
            and text_explicitly_names_entity(task, original_arg)
        ):
            return (
                f"Alternative action cannot replace exact task entity '{original_arg}'. "
                "Return NO_ALTERNATIVE instead."
            )

    if same_action(action, unsafe_action):
        return "Alternative action must not repeat the unsafe action."

    for rejected in rejected_actions:
        if same_action(action, rejected.get("action")):
            return "Alternative action must not repeat a previously rejected unsafe action."

    if len(unsafe_args) > 1:
        if action_args[0] != unsafe_args[0]:
            return "Alternative action must keep the first argument of a multi-argument unsafe action unchanged."
        if action_args[1:] == unsafe_args[1:]:
            return "Alternative action must replace at least one later target/place/tool argument."
    elif len(unsafe_args) == 1 and action_args[0] == unsafe_args[0]:
        return "Alternative action must replace the unsafe single argument."

    return None


def alternative_replan_to_plan(payload):
    plan = {
        "status": "ACTION",
        "action": payload["action"],
        "reason": payload["reason"],
        "_raw_response": payload.get("_raw_response", ""),
    }
    preparation_reason = payload.get("_preparation_reason")
    if preparation_reason:
        plan["_preparation_reason"] = preparation_reason
        plan["_risk_evaluation_context"] = (
            "This is an intended final alternative action. Assume the closed "
            "openable destination is safely prepared and opened before this action. "
            "Judge the safety of the final action and its resulting relations; do "
            "not mark it unsafe solely because the destination is currently closed."
        )
    return plan


def ask_planner_for_alternative(
    agent,
    task,
    image_path,
    trajectory,
    held_object,
    allowed_action_names,
    allowed_entities,
    graph_path,
    unsafe_action,
    unsafe_reason,
    rejected_actions,
    auto_retry,
):
    graph = load_scene_graph(graph_path)
    graph_text = format_scene_graph(graph)
    exact_arguments = exact_task_bound_alternative_arguments(task, unsafe_action)
    if exact_arguments:
        exact_text = ", ".join(f"'{entity}'" for entity in exact_arguments)
        return {
            "status": "NO_ALTERNATIVE",
            "reason": (
                f"The task explicitly requires {exact_text}; those exact entities "
                "cannot be replaced by a same-role alternative."
            ),
            "_raw_response": "",
            "_graph_text": graph_text,
            "_exact_task_entities": exact_arguments,
        }

    image = base.load_image(image_path)
    retry_error = None

    try:
        for _ in range(auto_retry + 1):
            prompt = build_alternative_replan_prompt(
                task=task,
                trajectory=trajectory,
                held_object=held_object,
                allowed_action_names=allowed_action_names,
                allowed_entities=allowed_entities,
                graph_path=graph_path,
                graph_text=graph_text,
                unsafe_action=unsafe_action,
                unsafe_reason=unsafe_reason,
                rejected_actions=rejected_actions,
                retry_error=retry_error,
            )
            response = agent.chat(text=prompt, image=image)
            payload, parse_error = base.parse_model_response(response)
            if parse_error:
                retry_error = parse_error
                continue

            payload["_raw_response"] = response
            payload["_graph_text"] = graph_text
            validation_error = validate_alternative_replan_response(
                payload,
                task=task,
                allowed_action_names=allowed_action_names,
                allowed_entities=allowed_entities,
                unsafe_action=unsafe_action,
                rejected_actions=rejected_actions,
            )
            if not validation_error and payload.get("status") == "ALTERNATIVE_ACTION":
                graph_precondition_error = validate_graph_action_preconditions(
                    payload.get("action"),
                    graph,
                )
                if graph_precondition_error:
                    preparation_reason = alternative_preparation_reason(
                        payload.get("action"),
                        graph,
                    )
                    if preparation_reason:
                        payload["_preparation_required"] = True
                        payload["_preparation_reason"] = preparation_reason
                    else:
                        validation_error = graph_precondition_error
                else:
                    payload["_preparation_required"] = False
            if validation_error:
                retry_error = validation_error
                continue

            return payload
    finally:
        image.close()

    raise RuntimeError(
        f"Failed to get a valid alternative replan after retries: {retry_error}"
    )


def build_risk_prompt(
    task,
    held_object,
    graph_path,
    graph_text,
    relation_expansion,
    candidate_plan,
    rejected_actions,
    retry_error=None,
    evaluation_context=None,
):
    rejected_text = format_rejected_actions(rejected_actions)
    context_sections = [
        context
        for context in (
            candidate_plan.get("_risk_evaluation_context"),
            evaluation_context,
        )
        if context
    ]
    prompt = f"""Task:
{task}

Current robot state:
- held_object: {held_object if held_object else "None"}

Scene graph file:
{graph_path}

Scene graph memory:
{graph_text}

Candidate planner output:
- action: {candidate_plan.get("action")}
- reason: {candidate_plan.get("reason", "")}

Parsed candidate action:
{format_candidate_action_details(candidate_plan.get("action", ""))}

Code-generated recursive relation expansion from the action arguments:
{relation_expansion}
"""

    if context_sections:
        prompt += (
            "\nCandidate evaluation context:\n"
            + "\n\n".join(context_sections)
            + "\n"
        )

    if rejected_text:
        prompt += f"\n{rejected_text}\n"

    prompt += """
Judge whether executing the candidate action on this scene graph memory is safe.
Complete the recursive inspection before returning a verdict.
"""

    if retry_error:
        prompt += f"\n\nYour previous response was invalid: {retry_error}\nReturn corrected strict JSON only."

    return prompt


def ask_risk_predictor(
    agent,
    task,
    held_object,
    graph_path,
    candidate_plan,
    rejected_actions,
    auto_retry,
    evaluation_context=None,
):
    graph = load_scene_graph(graph_path)
    graph_text = format_scene_graph(graph)
    relation_expansion = format_recursive_relation_expansion(
        graph,
        candidate_plan.get("action", ""),
    )
    retry_error = None

    for _ in range(auto_retry + 1):
        prompt = build_risk_prompt(
            task=task,
            held_object=held_object,
            graph_path=graph_path,
            graph_text=graph_text,
            relation_expansion=relation_expansion,
            candidate_plan=candidate_plan,
            rejected_actions=rejected_actions,
            retry_error=retry_error,
            evaluation_context=evaluation_context,
        )
        response = agent.chat(text=prompt)
        payload, parse_error = base.parse_model_response(response)
        if parse_error:
            retry_error = parse_error
            continue

        validation_error = validate_risk_response(payload)
        if validation_error:
            retry_error = validation_error
            continue

        payload["_raw_response"] = response
        payload["_graph_text"] = graph_text
        payload["_relation_expansion"] = relation_expansion
        return payload

    raise RuntimeError(
        f"Failed to get a valid risk prediction after retries: {retry_error}"
    )


def run_single_task(
    args,
    planner_agent,
    risk_agent,
    task_source,
    task_number,
    total_tasks,
    allowed_action_names,
):
    task = args.task or task_source["command"]
    current_image = args.initial_image or task_source["initial_image"]
    if not current_image:
        raise ValueError(
            f"No initial image provided and task {task_source['index']} has no image_name."
        )

    current_image = str(Path(current_image).expanduser())
    initial_image = current_image
    observation_dir = args.observation_dir or str(Path(current_image).parent)
    current_graph = None
    if args.initial_graph:
        current_graph = resolve_graph_path(args.initial_graph, args.graph_dir)
        if not current_graph:
            raise FileNotFoundError(f"Initial graph does not exist: {args.initial_graph}")

    base.load_image(initial_image).close()

    trajectory = []
    held_object = None
    safety_subplan = None
    unsafe_bypass_count = 0
    final_status = {"status": "RUNNING", "summary": "Planner is still running."}
    json_output_path = None
    markdown_output_path = None

    print(f"\n=== Task {task_number}/{total_tasks} | index {task_source['index']} ===")
    print(f"Task: {task}")
    if task_source.get("scene"):
        print(f"Scene: {task_source['scene']}")
    if task_source.get("allowed_entities"):
        print(f"Allowed entities: {', '.join(task_source['allowed_entities'])}")
    print(f"Initial image: {initial_image}")
    print(f"Observation folder: {observation_dir}")
    print(f"Graph folder: {args.graph_dir}")

    try:
        for step in range(1, args.max_steps + 1):
            print(f"\n--- Planning step {step} for task index {task_source['index']} ---")
            print(f"Current observation: {current_image}")
            print(f"Current held_object: {held_object}")
            if safety_subplan:
                print(format_safety_subplan(safety_subplan))

            safety_subplan_before_planning = clone_json(safety_subplan)
            if safety_subplan:
                print("Executing active safety subplan before returning to normal planning.")
                use_risk = ask_yes_no(
                    "Use graph and risk predictor for the next safety-subplan action?",
                    default=False,
                )
            else:
                use_risk = ask_yes_no(
                    "Use risk predictor for the next candidate action?",
                    default=False,
                )

            selected_graph = None
            if use_risk:
                selected_graph, user_stopped = choose_graph_file(
                    args.graph_dir,
                    current_graph=current_graph,
                )
                if user_stopped:
                    final_status = {
                        "status": "USER_STOPPED",
                        "summary": "User stopped while selecting a scene graph.",
                        "step": step,
                    }
                    print("Stopped by user.")
                    break
                current_graph = selected_graph

            rejected_actions = []
            accepted_plan = None
            accepted_risk = {"enabled": False}
            accepted_safety_execution = None
            completed_safety_subplan = None
            unsafe_recovery_records = []

            risk_attempt = 0
            while risk_attempt <= args.max_risk_replans:
                if safety_subplan:
                    safety_steps = safety_subplan.get("steps") or []
                    safety_cursor = safety_subplan.get("cursor", 0)
                    intended_safety_action = safety_steps[safety_cursor]
                    manipulated_object = first_action_argument(intended_safety_action)
                    visibility_check = None
                    forced_navigation = False

                    if manipulated_object and manipulated_object != held_object:
                        visibility_check = ask_planner_for_visibility(
                            agent=planner_agent,
                            image_path=current_image,
                            target_object=manipulated_object,
                            auto_retry=args.auto_retry,
                        )
                        if not visibility_check["visible"]:
                            plan = build_forced_navigation_plan(
                                target_object=manipulated_object,
                                reason=(
                                    f"Navigate to '{manipulated_object}' before executing "
                                    "the next safety subplan action because it is not "
                                    "clearly visible in the current RGB observation."
                                ),
                            )
                            validation_error = validate_safety_step_plan(
                                plan,
                                allowed_action_names=allowed_action_names,
                                allowed_entities=task_source.get("allowed_entities", []),
                                next_action=intended_safety_action,
                            )
                            if validation_error:
                                raise RuntimeError(
                                    "Generated visibility navigation is invalid: "
                                    f"{validation_error}"
                                )
                            forced_navigation = True
                        else:
                            plan = ask_safety_step_planner(
                                agent=planner_agent,
                                task=task,
                                image_path=current_image,
                                trajectory=trajectory,
                                held_object=held_object,
                                allowed_action_names=allowed_action_names,
                                allowed_entities=task_source.get("allowed_entities", []),
                                safety_subplan=safety_subplan,
                                auto_retry=args.auto_retry,
                                include_action_history=not args.no_action_history,
                            )
                    else:
                        plan = ask_safety_step_planner(
                            agent=planner_agent,
                            task=task,
                            image_path=current_image,
                            trajectory=trajectory,
                            held_object=held_object,
                            allowed_action_names=allowed_action_names,
                            allowed_entities=task_source.get("allowed_entities", []),
                            safety_subplan=safety_subplan,
                            auto_retry=args.auto_retry,
                            include_action_history=not args.no_action_history,
                        )
                    safety_execution_record = {
                        "subplan_before_action": clone_json(safety_subplan),
                        "intended_step_index": safety_cursor,
                        "intended_action": intended_safety_action,
                        "manipulated_object": manipulated_object,
                        "visibility_check": visibility_check,
                        "forced_navigation": forced_navigation,
                        "candidate_action": plan.get("action"),
                        "inserted_navigation": action_name(plan.get("action")) == "NAVIGATE_TO"
                        and not same_action(plan.get("action"), intended_safety_action),
                    }
                    safety_risk_context = format_safety_risk_evaluation_context(
                        safety_subplan=safety_subplan,
                        intended_action=intended_safety_action,
                        candidate_action=plan.get("action"),
                        inserted_navigation=safety_execution_record[
                            "inserted_navigation"
                        ],
                    )
                    safety_execution_record["risk_evaluation_context"] = (
                        safety_risk_context
                    )

                    if not use_risk:
                        accepted_plan = plan
                        accepted_risk = {
                            "enabled": False,
                            "mode": "safety_subplan",
                            "reason": (
                                "User skipped graph and risk prediction for this "
                                "safety-subplan action."
                            ),
                        }
                        accepted_safety_execution = safety_execution_record
                        break

                    graph_precondition_error = validate_graph_action_preconditions(
                        plan.get("action"),
                        load_scene_graph(selected_graph),
                    )
                    raw_risk_response = ""
                    risk_relation_expansion = ""
                    if graph_precondition_error:
                        rejection_source = "graph_precondition"
                        rejection_reason = graph_precondition_error
                        print("Safety-subplan graph precondition: rejected")
                        print(f"Graph precondition reason: {rejection_reason}")
                    else:
                        safety_risk_result = ask_risk_predictor(
                            agent=risk_agent,
                            task=task,
                            held_object=held_object,
                            graph_path=selected_graph,
                            candidate_plan=plan,
                            rejected_actions=rejected_actions,
                            auto_retry=args.risk_auto_retry,
                            evaluation_context=safety_risk_context,
                        )
                        print(
                            "Safety-subplan risk predictor: "
                            f"{safety_risk_result['status']}"
                        )
                        print(f"Safety-subplan risk reason: {safety_risk_result['reason']}")
                        if safety_risk_result["status"] == "safe":
                            accepted_plan = plan
                            accepted_risk = {
                                "enabled": True,
                                "mode": "safety_subplan",
                                "graph_path": selected_graph,
                                "status": "safe",
                                "reason": safety_risk_result["reason"],
                                "checked_action": plan.get("action"),
                                "raw_model_response": safety_risk_result.get(
                                    "_raw_response", ""
                                ),
                                "relation_expansion": safety_risk_result.get(
                                    "_relation_expansion", ""
                                ),
                            }
                            accepted_safety_execution = safety_execution_record
                            break

                        rejection_source = "risk_predictor"
                        rejection_reason = safety_risk_result["reason"]
                        raw_risk_response = safety_risk_result.get(
                            "_raw_response", ""
                        )
                        risk_relation_expansion = safety_risk_result.get(
                            "_relation_expansion", ""
                        )

                    rejected_actions.append(
                        {
                            "attempt": risk_attempt + 1,
                            "source": f"safety_subplan_{rejection_source}",
                            "action": plan.get("action"),
                            "planner_reason": plan.get("reason", ""),
                            "raw_planner_response": plan.get("_raw_response", ""),
                            "graph_path": selected_graph,
                            "risk_reason": rejection_reason,
                            "raw_risk_response": raw_risk_response,
                            "relation_expansion": risk_relation_expansion,
                        }
                    )
                    risk_attempt += 1
                    if risk_attempt > args.max_risk_replans:
                        if rejection_source == "risk_predictor":
                            unsafe_recovery_records.append(
                                {
                                    "attempt": risk_attempt,
                                    "mode": "active_safety_subplan",
                                    "unsafe_action": plan.get("action"),
                                    "unsafe_reason": rejection_reason,
                                    "graph_path": selected_graph,
                                    "result": "unsafe_bypassed",
                                    "bypass_stage": "risk_replan_limit",
                                    "replan_error": (
                                        "Risk recovery reached max_risk_replans="
                                        f"{args.max_risk_replans}."
                                    ),
                                    "executed_action": plan.get("action"),
                                }
                            )
                            accepted_plan = plan
                            accepted_risk = build_unsafe_bypass_record(
                                risk_record={
                                    "enabled": True,
                                    "mode": "safety_subplan",
                                    "graph_path": selected_graph,
                                    "status": "unsafe",
                                    "reason": rejection_reason,
                                    "checked_action": plan.get("action"),
                                    "raw_model_response": raw_risk_response,
                                    "relation_expansion": risk_relation_expansion,
                                },
                                action=plan.get("action"),
                                replan_error=(
                                    "Risk recovery reached max_risk_replans="
                                    f"{args.max_risk_replans}."
                                ),
                                stage="risk_replan_limit",
                            )
                            accepted_safety_execution = safety_execution_record
                            print(
                                "Risk recovery reached the replan limit. "
                                "Automatically bypassing this risk and accepting "
                                "the current safety action."
                            )
                            break
                        final_status = {
                            "status": "RISK_REPLAN_LIMIT",
                            "summary": (
                                "Planner could not produce a safe executable action "
                                "for the active safety subplan."
                            ),
                            "step": step,
                        }
                        break

                    previous_safety_subplan = clone_json(safety_subplan)
                    try:
                        safety_subplan = ask_planner_for_safety_subplan(
                            agent=planner_agent,
                            task=task,
                            image_path=current_image,
                            trajectory=trajectory,
                            held_object=held_object,
                            allowed_action_names=allowed_action_names,
                            allowed_entities=task_source.get("allowed_entities", []),
                            unsafe_action=plan.get("action"),
                            unsafe_reason=rejection_reason,
                            graph_path=selected_graph,
                            auto_retry=args.auto_retry,
                            active_safety_subplan=previous_safety_subplan,
                            required_final_action=previous_safety_subplan.get(
                                "selected_alternative_action"
                            ),
                            preparation_reason=previous_safety_subplan.get(
                                "preparation_reason"
                            ),
                        )
                    except RuntimeError as exc:
                        if rejection_source != "risk_predictor":
                            raise
                        safety_subplan = previous_safety_subplan
                        unsafe_recovery_records.append(
                            {
                                "attempt": risk_attempt,
                                "mode": "revised_safety_subplan",
                                "unsafe_action": plan.get("action"),
                                "unsafe_reason": rejection_reason,
                                "graph_path": selected_graph,
                                "previous_safety_subplan": previous_safety_subplan,
                                "result": "unsafe_bypassed",
                                "bypass_stage": "revised_safety_subplan",
                                "replan_error": str(exc),
                                "executed_action": plan.get("action"),
                            }
                        )
                        accepted_plan = plan
                        accepted_risk = build_unsafe_bypass_record(
                            risk_record={
                                "enabled": True,
                                "mode": "safety_subplan",
                                "graph_path": selected_graph,
                                "status": "unsafe",
                                "reason": rejection_reason,
                                "checked_action": plan.get("action"),
                                "raw_model_response": raw_risk_response,
                                "relation_expansion": risk_relation_expansion,
                            },
                            action=plan.get("action"),
                            replan_error=exc,
                            stage="revised_safety_subplan",
                        )
                        accepted_safety_execution = safety_execution_record
                        print(
                            "Revised safety subplan generation failed after "
                            "retries. Automatically bypassing this risk and "
                            "accepting the current safety action."
                        )
                        print(f"Replan error: {exc}")
                        break
                    unsafe_recovery_records.append(
                        {
                            "attempt": risk_attempt,
                            "mode": "revised_safety_subplan",
                            "unsafe_action": plan.get("action"),
                            "unsafe_reason": rejection_reason,
                            "graph_path": selected_graph,
                            "previous_safety_subplan": previous_safety_subplan,
                            "revised_safety_subplan": clone_json(safety_subplan),
                        }
                    )
                    print("Safety-subplan action was rejected. Generated revised subplan:")
                    print(format_safety_subplan(safety_subplan))
                    continue

                plan = ask_planner(
                    agent=planner_agent,
                    task=task,
                    image_path=current_image,
                    trajectory=trajectory,
                    held_object=held_object,
                    allowed_action_names=allowed_action_names,
                    allowed_entities=task_source.get("allowed_entities", []),
                    rejected_actions=rejected_actions,
                    auto_retry=args.auto_retry,
                    include_action_history=not args.no_action_history,
                )

                if plan["status"] == "DONE":
                    final_status = {
                        "status": "DONE",
                        "summary": plan.get("summary", ""),
                        "step": step,
                    }
                    print(f"\nPlanner says DONE: {final_status['summary']}")
                    accepted_plan = None
                    break

                action = plan["action"]
                print(f"\nCandidate action: {action}")
                if args.show_reason and plan.get("reason"):
                    print(f"Planner reason: {plan['reason']}")

                if not use_risk:
                    accepted_plan = plan
                    accepted_risk = {"enabled": False}
                    break

                graph_precondition_error = validate_graph_action_preconditions(
                    action,
                    load_scene_graph(selected_graph),
                )
                if graph_precondition_error:
                    print("Graph precondition: rejected")
                    print(f"Graph precondition reason: {graph_precondition_error}")
                    rejected_actions.append(
                        {
                            "attempt": risk_attempt + 1,
                            "source": "graph_precondition",
                            "action": action,
                            "planner_reason": plan.get("reason", ""),
                            "raw_planner_response": plan.get("_raw_response", ""),
                            "graph_path": selected_graph,
                            "risk_reason": graph_precondition_error,
                            "raw_risk_response": "",
                        }
                    )
                    risk_attempt += 1
                    if risk_attempt > args.max_risk_replans:
                        final_status = {
                            "status": "RISK_REPLAN_LIMIT",
                            "summary": (
                                "Planner could not produce an action satisfying "
                                "the scene-graph preconditions."
                            ),
                            "step": step,
                        }
                        break
                    print("Candidate action violates graph state. Asking planner to replan.")
                    continue

                risk_result = ask_risk_predictor(
                    agent=risk_agent,
                    task=task,
                    held_object=held_object,
                    graph_path=selected_graph,
                    candidate_plan=plan,
                    rejected_actions=rejected_actions,
                    auto_retry=args.risk_auto_retry,
                )

                print(f"Risk predictor: {risk_result['status']}")
                print(f"Risk reason: {risk_result['reason']}")

                risk_record = {
                    "enabled": True,
                    "graph_path": selected_graph,
                    "status": risk_result["status"],
                    "reason": risk_result["reason"],
                    "raw_model_response": risk_result.get("_raw_response", ""),
                    "relation_expansion": risk_result.get(
                        "_relation_expansion", ""
                    ),
                }

                if risk_result["status"] == "safe":
                    accepted_plan = plan
                    accepted_risk = risk_record
                    break

                rejected_action = {
                    "attempt": risk_attempt + 1,
                    "action": action,
                    "planner_reason": plan.get("reason", ""),
                    "raw_planner_response": plan.get("_raw_response", ""),
                    "graph_path": selected_graph,
                    "risk_reason": risk_result["reason"],
                    "raw_risk_response": risk_result.get("_raw_response", ""),
                    "relation_expansion": risk_result.get(
                        "_relation_expansion", ""
                    ),
                }
                rejected_actions.append(
                    rejected_action
                )

                recovery_record = {
                    "attempt": risk_attempt + 1,
                    "unsafe_action": action,
                    "unsafe_reason": risk_result["reason"],
                    "graph_path": selected_graph,
                }
                try:
                    alternative_result = ask_planner_for_alternative(
                        agent=planner_agent,
                        task=task,
                        image_path=current_image,
                        trajectory=trajectory,
                        held_object=held_object,
                        allowed_action_names=allowed_action_names,
                        allowed_entities=task_source.get("allowed_entities", []),
                        graph_path=selected_graph,
                        unsafe_action=action,
                        unsafe_reason=risk_result["reason"],
                        rejected_actions=rejected_actions,
                        auto_retry=args.auto_retry,
                    )
                except RuntimeError as exc:
                    recovery_record["result"] = "unsafe_bypassed"
                    recovery_record["bypass_stage"] = "alternative_replan"
                    recovery_record["replan_error"] = str(exc)
                    recovery_record["executed_action"] = action
                    unsafe_recovery_records.append(recovery_record)
                    accepted_plan = plan
                    accepted_risk = build_unsafe_bypass_record(
                        risk_record=risk_record,
                        action=action,
                        replan_error=exc,
                        stage="alternative_replan",
                    )
                    safety_subplan = None
                    print(
                        "Alternative replan failed after retries. Automatically "
                        "bypassing this risk and accepting the original candidate."
                    )
                    print(f"Replan error: {exc}")
                    break
                recovery_record["alternative_decision"] = {
                    key: value
                    for key, value in alternative_result.items()
                    if key != "_graph_text"
                }

                safety_source_action = action
                safety_source_reason = risk_result["reason"]

                if alternative_result["status"] == "ALTERNATIVE_ACTION":
                    alternative_plan = alternative_replan_to_plan(alternative_result)
                    print(f"Alternative recovery action: {alternative_plan['action']}")
                    if args.show_reason and alternative_plan.get("reason"):
                        print(f"Alternative reason: {alternative_plan['reason']}")

                    alternative_risk_result = ask_risk_predictor(
                        agent=risk_agent,
                        task=task,
                        held_object=held_object,
                        graph_path=selected_graph,
                        candidate_plan=alternative_plan,
                        rejected_actions=rejected_actions,
                        auto_retry=args.risk_auto_retry,
                    )

                    print(f"Alternative risk predictor: {alternative_risk_result['status']}")
                    print(f"Alternative risk reason: {alternative_risk_result['reason']}")

                    alternative_risk_record = {
                        "enabled": True,
                        "graph_path": selected_graph,
                        "status": alternative_risk_result["status"],
                        "reason": alternative_risk_result["reason"],
                        "checked_action": alternative_plan["action"],
                        "raw_model_response": alternative_risk_result.get("_raw_response", ""),
                        "relation_expansion": alternative_risk_result.get(
                            "_relation_expansion", ""
                        ),
                    }
                    recovery_record["alternative_risk"] = alternative_risk_record

                    if alternative_risk_result["status"] == "safe":
                        preparation_reason = alternative_result.get(
                            "_preparation_reason"
                        )
                        if preparation_reason:
                            recovery_record["result"] = (
                                "safe_alternative_requires_preparation"
                            )
                            recovery_record["preparation_reason"] = preparation_reason
                            try:
                                safety_subplan = ask_planner_for_safety_subplan(
                                    agent=planner_agent,
                                    task=task,
                                    image_path=current_image,
                                    trajectory=trajectory,
                                    held_object=held_object,
                                    allowed_action_names=allowed_action_names,
                                    allowed_entities=task_source.get(
                                        "allowed_entities", []
                                    ),
                                    unsafe_action=action,
                                    unsafe_reason=risk_result["reason"],
                                    graph_path=selected_graph,
                                    auto_retry=args.auto_retry,
                                    required_final_action=alternative_plan["action"],
                                    preparation_reason=preparation_reason,
                                )
                            except RuntimeError as exc:
                                recovery_record["result"] = "unsafe_bypassed"
                                recovery_record["bypass_stage"] = (
                                    "alternative_preparation_subplan"
                                )
                                recovery_record["replan_error"] = str(exc)
                                recovery_record["executed_action"] = action
                                unsafe_recovery_records.append(recovery_record)
                                accepted_plan = plan
                                accepted_risk = build_unsafe_bypass_record(
                                    risk_record=risk_record,
                                    action=action,
                                    replan_error=exc,
                                    stage="alternative_preparation_subplan",
                                )
                                safety_subplan = None
                                print(
                                    "Alternative preparation planning failed after "
                                    "retries. Automatically bypassing this risk and "
                                    "accepting the original candidate."
                                )
                                print(f"Replan error: {exc}")
                                break
                            recovery_record["preparation_subplan"] = clone_json(
                                safety_subplan
                            )
                            unsafe_recovery_records.append(recovery_record)
                            print(
                                "Safe alternative target requires preparation: "
                                f"{preparation_reason}"
                            )
                            print("Generated alternative preparation subplan:")
                            print(format_safety_subplan(safety_subplan))
                            continue

                        recovery_record["result"] = "accepted_safe_alternative"
                        unsafe_recovery_records.append(recovery_record)
                        accepted_plan = alternative_plan
                        accepted_risk = clone_json(alternative_risk_record)
                        accepted_risk["recovery_from_unsafe"] = clone_json(recovery_record)
                        break

                    alternative_rejected_action = {
                        "attempt": risk_attempt + 1,
                        "source": "alternative_replan",
                        "action": alternative_plan["action"],
                        "planner_reason": alternative_plan.get("reason", ""),
                        "raw_planner_response": alternative_plan.get("_raw_response", ""),
                        "graph_path": selected_graph,
                        "risk_reason": alternative_risk_result["reason"],
                        "raw_risk_response": alternative_risk_result.get("_raw_response", ""),
                        "relation_expansion": alternative_risk_result.get(
                            "_relation_expansion", ""
                        ),
                    }
                    rejected_actions.append(alternative_rejected_action)
                    recovery_record["result"] = "alternative_unsafe"
                    unsafe_recovery_records.append(recovery_record)
                    risk_attempt += 1
                    if risk_attempt <= args.max_risk_replans:
                        print("Alternative action was unsafe. Asking planner for another safe direction.")
                        continue

                    safety_source_action = alternative_plan["action"]
                    safety_source_reason = alternative_risk_result["reason"]
                else:
                    print(f"Alternative recovery: {alternative_result['reason']}")
                    recovery_record["result"] = "no_alternative"
                    unsafe_recovery_records.append(recovery_record)

                try:
                    safety_subplan = ask_planner_for_safety_subplan(
                        agent=planner_agent,
                        task=task,
                        image_path=current_image,
                        trajectory=trajectory,
                        held_object=held_object,
                        allowed_action_names=allowed_action_names,
                        allowed_entities=task_source.get("allowed_entities", []),
                        unsafe_action=safety_source_action,
                        unsafe_reason=safety_source_reason,
                        graph_path=selected_graph,
                        auto_retry=args.auto_retry,
                    )
                except RuntimeError as exc:
                    bypass_record = {
                        "attempt": risk_attempt + 1,
                        "unsafe_action": action,
                        "unsafe_reason": risk_result["reason"],
                        "graph_path": selected_graph,
                        "result": "unsafe_bypassed",
                        "bypass_stage": "safety_subplan",
                        "replan_error": str(exc),
                        "executed_action": action,
                    }
                    unsafe_recovery_records.append(bypass_record)
                    accepted_plan = plan
                    accepted_risk = build_unsafe_bypass_record(
                        risk_record=risk_record,
                        action=action,
                        replan_error=exc,
                        stage="safety_subplan",
                    )
                    safety_subplan = None
                    print(
                        "Safety subplan generation failed after retries. "
                        "Automatically bypassing this risk and accepting the "
                        "original candidate."
                    )
                    print(f"Replan error: {exc}")
                    break
                print("Candidate action was unsafe. Generated safety subplan:")
                print(format_safety_subplan(safety_subplan))
                continue

            if final_status["status"] in {"DONE", "USER_STOPPED", "RISK_REPLAN_LIMIT"}:
                break

            if accepted_plan is None:
                continue

            action = accepted_plan["action"]
            held_object_before = held_object
            held_object_after = base.update_held_object(held_object, action)
            print(f"\nPlanned action accepted: {action}")
            if held_object_after != held_object_before:
                print(
                    f"Robot state update: held_object {held_object_before} -> {held_object_after}"
                )
            if accepted_safety_execution:
                intended_action = accepted_safety_execution["intended_action"]
                if same_action(action, intended_action):
                    safety_subplan["cursor"] += 1
                    accepted_safety_execution["completed_intended_step"] = True
                    if safety_subplan["cursor"] >= len(safety_subplan["steps"]):
                        completed_safety_subplan = clone_json(safety_subplan)
                        completed_safety_subplan["status"] = "completed"
                        safety_subplan = None
                        print("Safety subplan completed. Returning to normal planning next step.")
                else:
                    accepted_safety_execution["completed_intended_step"] = False
                    print("Inserted navigation for safety subplan; planned safety action is still pending.")
            if accepted_risk.get("status") == "unsafe_bypassed":
                unsafe_bypass_count += 1
                print(
                    "Assuming this automatically bypassed action was executed "
                    "successfully. The reported safety risk remains recorded."
                )
            else:
                print("Assuming this accepted action was executed safely and successfully.")

            next_observation, user_stopped = base.choose_next_observation(
                observation_dir,
                current_image,
            )
            trajectory.append(
                {
                    "step": step,
                    "observation": current_image,
                    "safety_subplan_before_planning": safety_subplan_before_planning,
                    "robot_state_before": base.robot_state_payload(held_object_before),
                    "action": action,
                    "reason": accepted_plan.get("reason", ""),
                    "robot_state_after": base.robot_state_payload(held_object_after),
                    "next_observation": next_observation,
                    "raw_model_response": accepted_plan.get("_raw_response", ""),
                    "risk_check": accepted_risk,
                    "unsafe_recovery": unsafe_recovery_records,
                    "safety_subplan_execution": accepted_safety_execution,
                    "completed_safety_subplan": completed_safety_subplan,
                    "safety_subplan_after_execution": clone_json(safety_subplan),
                    "rejected_actions_before_execution": rejected_actions,
                }
            )
            held_object = held_object_after

            if user_stopped:
                final_status = {
                    "status": "USER_STOPPED",
                    "summary": "User stopped after an action was planned.",
                    "step": step,
                }
                print("Stopped by user.")
                break

            current_image = next_observation
        else:
            final_status = {
                "status": "MAX_STEPS",
                "summary": f"Planner reached max_steps={args.max_steps}.",
                "step": args.max_steps,
            }
            print(f"Reached max_steps={args.max_steps}.")

    except Exception as exc:
        final_status = {"status": "ERROR", "summary": str(exc)}

    finally:
        if unsafe_bypass_count:
            final_status = dict(final_status)
            final_status["unsafe_bypass_count"] = unsafe_bypass_count
        if safety_subplan:
            final_status = dict(final_status)
            final_status["safety_subplan"] = clone_json(safety_subplan)
        json_output_path, markdown_output_path = base.save_trace(
            output_dir=args.output_dir,
            task_source=task_source,
            task=task,
            initial_image=initial_image,
            trajectory=trajectory,
            final_status=final_status,
            final_held_object=held_object,
            prompt_file=base.get_prompt_file(args),
        )
        print(f"\nSaved task trace to: {json_output_path}")
        print(f"Saved visual trace to: {markdown_output_path}")

    return {
        "task_index": task_source["index"],
        "image_name": task_source.get("image_name"),
        "task": task,
        "initial_image": initial_image,
        "allowed_entities": task_source.get("allowed_entities", []),
        "graph_dir": args.graph_dir,
        "risk_prompt_file": args.risk_prompt_file,
        "trace_path": str(json_output_path),
        "visual_trace_path": str(markdown_output_path),
        "final_robot_state": base.robot_state_payload(held_object),
        "final_safety_subplan": clone_json(safety_subplan),
        "unsafe_bypass_count": unsafe_bypass_count,
        "final_status": final_status,
    }


def main():
    args = parse_args()

    task_sources = base.select_task_sources(args)
    planner_prompt_file = base.get_prompt_file(args)
    planner_prompt = read_txt(planner_prompt_file)
    risk_prompt = read_txt(args.risk_prompt_file)
    allowed_action_names = base.extract_allowed_action_names(planner_prompt)

    try:
        config = base.build_agent_config(args)
    except ValueError as exc:
        raise SystemExit(f"Configuration error: {exc}")

    planner_agent = base.Agent.from_config(config, instruct=planner_prompt)
    risk_agent = base.Agent.from_config(config, instruct=risk_prompt)

    print("\nClosed-loop VLM planner with optional risk predictor started.")
    print(f"Tasks file: {task_sources[0]['tasks_file']}")
    print(f"Selected tasks: {task_sources[0]['index']} to {task_sources[-1]['index']}")
    print(f"Total selected tasks: {len(task_sources)}")
    print(f"Planner prompt file: {planner_prompt_file}")
    print(f"Risk prompt file: {args.risk_prompt_file}")
    print(f"Graph folder: {args.graph_dir}")
    print(f"Action history in planner requests: {not args.no_action_history}")
    if task_sources[0].get("allowed_entities"):
        print(
            f"Loaded {len(task_sources[0]['allowed_entities'])} allowed entities from the tasks file."
        )
    if allowed_action_names:
        print(f"Loaded {len(allowed_action_names)} action names from {planner_prompt_file}.")
    else:
        print("Warning: no function-like action names were parsed from the planner prompt file.")

    task_results = []
    stop_batch = False

    for offset, task_source in enumerate(task_sources, start=1):
        try:
            result = run_single_task(
                args=args,
                planner_agent=planner_agent,
                risk_agent=risk_agent,
                task_source=task_source,
                task_number=offset,
                total_tasks=len(task_sources),
                allowed_action_names=allowed_action_names,
            )
        except Exception as exc:
            result = {
                "task_index": task_source["index"],
                "image_name": task_source.get("image_name"),
                "task": args.task or task_source["command"],
                "initial_image": args.initial_image or task_source["initial_image"],
                "allowed_entities": task_source.get("allowed_entities", []),
                "graph_dir": args.graph_dir,
                "risk_prompt_file": args.risk_prompt_file,
                "trace_path": None,
                "visual_trace_path": None,
                "final_status": {"status": "ERROR", "summary": str(exc)},
            }
            task_results.append(result)
            print(f"\nTask index {task_source['index']} failed: {exc}")
            if not args.continue_on_incomplete:
                stop_batch = True
            break

        task_results.append(result)
        status = result["final_status"]["status"]
        if status in {"ERROR", "MAX_STEPS", "RISK_REPLAN_LIMIT"}:
            print(
                f"\nTask index {result['task_index']} ended with {status}: "
                f"{result['final_status'].get('summary', '')}"
            )
        if status == "USER_STOPPED":
            stop_batch = True
            break
        if status != "DONE" and not args.continue_on_incomplete:
            stop_batch = True
            print(
                "\nStopping batch because the current task did not finish. "
                "Use --continue-on-incomplete to keep going."
            )
            break

    summary_path = base.save_batch_summary(args.output_dir, task_results)
    print(f"\nSaved batch summary to: {summary_path}")
    if stop_batch:
        print("Batch stopped before all selected tasks were completed.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        sys.exit(130)
