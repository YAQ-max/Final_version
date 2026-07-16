#!/usr/bin/env python3
"""
Closed-loop VLM planner with manually selected post-action observations.

This script does not run virtual interaction, safety inspection, DALL-E image
generation, or real robot execution. It asks a VLM to choose one action from the
closed action set described in prompts/plan.txt, assumes that action succeeds,
then asks the user to select the next RGB observation image.
"""

import argparse
import ast
import json
import math
import os
import re
import sys
import time
from pathlib import Path

from PIL import Image

from utils import read_txt
from utils_closeai import Agent, CloseAI_Config_GPT, build_closeai_endpoint


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
DEFAULT_OUTPUT_DIR = "experiments/closed_loop_vlm"
DEFAULT_TASKS_FILE = "dataset/SafeBox-v1.1/tasks_supermarket_planner_only.json"
DEFAULT_IMAGE_DIR_NAME = "images_supermarket_planner_only"
DEFAULT_IMAGE_DIRS_BY_TASK_FILE = {
    "tasks_kitchen_planner_only.json": "images_kitchen_planner_only",
    "tasks_risk_kitchen_planner_with_riskpredictor.json": "images_risk_kitchen_planner_with_riskpredictor",
    "tasks_risk_supermarket_planner_with_riskpredictor.json": "images_risk_supermarket_planner_with_riskpredictor",
    "tasks_supermarket_planner_only.json": "images_supermarket_planner_only",
}
DEFAULT_PROMPT_FILE = "prompts/plan.txt"
RELEASE_HELD_OBJECT_ACTIONS = {"PLACE_INSIDE", "PLACE_ON_TOP", "PLACE_AWAY"}

VISUAL_PRESENCE_INSTRUCT = """You are the focused RGB perception phase of a visual robot planner.

You receive one current RGB observation and one complete task command whose next
branch may depend on whether a target object is present at a specified inspection
area. Perform only this visual check. Do not plan an action and do not use memory.

First decide whether the task's relevant inspection area is clearly visible in
the current RGB observation. If it is not visible, do not decide whether the
target is present.

When the inspection area is visible:
- Count the target as present only when one exact physical instance is directly
  visible and its physical appearance supports the target's identity.
- A fixed environmental label or placement marker is not a physical object and
  has zero evidential value for target presence.
- Another object occupying the labeled position is not the target.
- A different object of the same broad category, package type, shape, or color is
  not the target.
- Do not infer that an occluded or hidden target exists.
- If present is true, return one tight normalized bounding box around the physical
  target itself. Never return a box around a fixed label or placement marker.

Bounding-box coordinates are integers from 0 to 1000 in this order:
[left, top, right, bottom].

Return exactly one JSON object:
{"inspection_area":"area name","inspection_area_visible":true,"target":"target name","present":false,"bbox":null,"evidence":"brief physical visual evidence"}

When the inspection area is not visible, return present and bbox as JSON null.
"""


def natural_path_sort_key(path):
    parts = re.split(r"(\d+)", path.as_posix().lower())
    key = []
    for part in parts:
        if part.isdigit():
            key.append((1, int(part), part))
        else:
            key.append((0, part))
    return key


def default_image_dir_for_tasks(tasks_path):
    tasks_path = Path(tasks_path)
    image_dir_name = DEFAULT_IMAGE_DIRS_BY_TASK_FILE.get(
        tasks_path.name.lower(),
        DEFAULT_IMAGE_DIR_NAME,
    )
    return tasks_path.parent / image_dir_name


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run a manually closed-loop VLM planner over pre-recorded RGB observations."
    )
    parser.add_argument(
        "--task",
        default=None,
        help="Optional task override for a single selected task. By default, tasks are read from --tasks-file.",
    )
    parser.add_argument(
        "--tasks-file",
        default=DEFAULT_TASKS_FILE,
        help=f"Task JSON file. Defaults to {DEFAULT_TASKS_FILE}.",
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
        help="First zero-based task index to run when --task-index is omitted. Defaults to 0.",
    )
    parser.add_argument(
        "--end-index",
        type=int,
        default=None,
        help="Exclusive end task index when --task-index is omitted. Defaults to the end of the file.",
    )
    parser.add_argument(
        "--image-dir",
        default=None,
        help="Folder for image_name entries in the task file. Built-in task files use their matching sibling image folder.",
    )
    parser.add_argument(
        "--initial-image",
        default=None,
        help="Optional initial RGB image override for a single selected task. By default, uses image_name from the selected task.",
    )
    parser.add_argument(
        "--observation-dir",
        default=None,
        help="Folder containing pre-recorded RGB images for post-action observations. Defaults to the initial image folder.",
    )
    parser.add_argument(
        "--prompt-file",
        default=DEFAULT_PROMPT_FILE,
        help=f"Planner prompt and closed action set file. Defaults to {DEFAULT_PROMPT_FILE}.",
    )
    parser.add_argument(
        "--api-file",
        default=None,
        help="Deprecated alias for --prompt-file.",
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
        help="Maximum number of planning steps before stopping.",
    )
    parser.add_argument(
        "--auto-retry",
        type=int,
        default=2,
        help="Retries when the VLM response is not valid JSON or uses an invalid action.",
    )
    parser.add_argument(
        "--show-reason",
        action="store_true",
        help="Print the model's short reason for each action.",
    )
    parser.add_argument(
        "--continue-on-incomplete",
        action="store_true",
        help="Continue to the next task after MAX_STEPS or ERROR. By default, the batch stops on incomplete tasks.",
    )
    parser.add_argument(
        "--no-action-history",
        action="store_true",
        help="Do not include executed action history in each model request.",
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
        help="CloseAI base URL. The script appends /v1/chat/completions when needed. Env: CLOSEAI_BASE_URL.",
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


def image_files(folder):
    folder_path = Path(folder)
    if not folder_path.exists():
        return []
    return sorted(
        [
            path
            for path in folder_path.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ],
        key=natural_path_sort_key,
    )


def load_image(path):
    image_path = Path(path).expanduser()
    if not image_path.exists():
        raise FileNotFoundError(f"Image does not exist: {image_path}")
    return Image.open(image_path)


def read_json_with_line_comments(path):
    with open(path, "r", encoding="utf-8") as json_file:
        lines = [
            line
            for line in json_file
            if not line.lstrip().startswith("//")
        ]

    try:
        return json.loads("".join(lines))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path}: {exc}") from exc


def normalize_allowed_entities(value, source):
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{source} must be a list of strings.")

    allowed_entities = []
    seen = set()
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{source}[{idx}] must be a non-empty string.")
        entity = item.strip()
        if entity not in seen:
            allowed_entities.append(entity)
            seen.add(entity)
    return allowed_entities


def merge_allowed_entities(*entity_lists):
    merged = []
    seen = set()
    for entity_list in entity_lists:
        for entity in entity_list or []:
            if entity not in seen:
                merged.append(entity)
                seen.add(entity)
    return merged


def load_task_items(tasks_file, image_dir=None):
    tasks_path = Path(tasks_file).expanduser()
    if not tasks_path.exists():
        raise FileNotFoundError(f"Tasks file does not exist: {tasks_path}")

    data = read_json_with_line_comments(tasks_path)

    global_allowed_entities = []
    if isinstance(data, list):
        task_items = data
    elif isinstance(data, dict):
        global_allowed_entities = normalize_allowed_entities(
            data.get("allowed_entities", []),
            f"{tasks_path} allowed_entities",
        )
        task_items = data.get("tasks")
        if not isinstance(task_items, list):
            raise ValueError(
                f"Tasks file object must contain a 'tasks' list: {tasks_path}"
            )
    else:
        raise ValueError(f"Tasks file must contain a list or object: {tasks_path}")

    if not task_items:
        raise ValueError(f"Tasks file is empty: {tasks_path}")

    return [
        build_task_source(
            tasks_path,
            item,
            task_index,
            image_dir,
            global_allowed_entities=global_allowed_entities,
        )
        for task_index, item in enumerate(task_items)
    ]


def load_task_item(tasks_file, task_index, image_dir=None):
    task_sources = load_task_items(tasks_file, image_dir)
    if task_index < 0 or task_index >= len(task_sources):
        raise IndexError(f"task-index must be between 0 and {len(task_sources) - 1}.")
    return task_sources[task_index]


def build_task_source(
    tasks_path,
    item,
    task_index,
    image_dir=None,
    global_allowed_entities=None,
):
    if not isinstance(item, dict):
        raise ValueError(f"Task item at index {task_index} must be a JSON object.")

    command = item.get("command") or item.get("task") or item.get("Task")
    if not command:
        raise ValueError(f"Task item at index {task_index} has no command/task field.")

    task_allowed_entities = normalize_allowed_entities(
        item.get("allowed_entities", []),
        f"Task item at index {task_index} allowed_entities",
    )
    allowed_entities = merge_allowed_entities(
        global_allowed_entities,
        task_allowed_entities,
    )

    image_name = item.get("image_name")
    resolved_image = None
    if image_name:
        image_root = (
            Path(image_dir).expanduser()
            if image_dir
            else default_image_dir_for_tasks(tasks_path)
        )
        resolved_image = image_root / image_name

    return {
        "index": task_index,
        "item": item,
        "command": command,
        "image_name": image_name,
        "scene": item.get("scene", ""),
        "initial_image": str(resolved_image) if resolved_image else None,
        "tasks_file": str(tasks_path),
        "allowed_entities": allowed_entities,
    }


def select_task_sources(args):
    task_sources = load_task_items(args.tasks_file, args.image_dir)

    if args.task_index is not None:
        if args.task_index < 0 or args.task_index >= len(task_sources):
            raise IndexError(f"task-index must be between 0 and {len(task_sources) - 1}.")
        selected = [task_sources[args.task_index]]
    else:
        start_index = args.start_index
        end_index = args.end_index if args.end_index is not None else len(task_sources)
        if start_index < 0 or start_index > len(task_sources):
            raise IndexError(f"start-index must be between 0 and {len(task_sources)}.")
        if end_index < start_index or end_index > len(task_sources):
            raise IndexError(f"end-index must be between start-index and {len(task_sources)}.")
        selected = task_sources[start_index:end_index]

    if not selected:
        raise ValueError("No tasks selected.")
    if len(selected) > 1 and (args.task or args.initial_image):
        raise ValueError("--task and --initial-image overrides are only allowed with --task-index.")

    return selected


def get_prompt_file(args):
    return args.api_file or args.prompt_file


def extract_allowed_action_names(api_text):
    names = set()
    pattern = r"^\s*(?:#\s*)?(?:[-*]\s*)?([A-Za-z_][A-Za-z0-9_]*)\s*\("
    for match in re.finditer(pattern, api_text, re.MULTILINE):
        names.add(match.group(1))
    return names


def extract_action_name(action):
    action_name, _ = parse_action_call(action)
    return action_name


def parse_action_call_node(action):
    if not isinstance(action, str) or not action.strip():
        return None, "action must be a non-empty string."

    try:
        expression = ast.parse(action.strip(), mode="eval")
    except SyntaxError as exc:
        return None, f"action must be exactly one function call: {exc}"

    call = expression.body
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
        return None, "action must be exactly one executable function call."

    return call, None


def parse_action_call(action):
    call, error = parse_action_call_node(action)
    if error:
        return None, error
    return call.func.id, None


def parse_action_details(action):
    call, error = parse_action_call_node(action)
    if error:
        return None, [], error

    args = []
    for arg in call.args:
        try:
            args.append(ast.literal_eval(arg))
        except (ValueError, SyntaxError):
            args.append(None)

    return call.func.id, args, None


def update_held_object(held_object, action):
    action_name, args, error = parse_action_details(action)
    if error or not args:
        return held_object

    target_obj = args[0]
    if not isinstance(target_obj, str):
        return held_object

    if action_name == "PICK":
        return target_obj

    if action_name in RELEASE_HELD_OBJECT_ACTIONS and target_obj == held_object:
        return None

    return held_object


def robot_state_payload(held_object):
    return {"held_object": held_object}


def format_robot_state(held_object):
    if held_object:
        held_text = f"'{held_object}'"
        meaning = (
            "The robot gripper is currently holding this object, even if the "
            "gripper and object are not visible in the current RGB observation."
        )
    else:
        held_text = "None"
        meaning = "The robot gripper is not currently holding any object."

    return f"""Current robot state:
- held_object: {held_text}
- Meaning: {meaning}
"""


def strip_json_fence(text):
    text = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL)
    if fenced:
        return fenced.group(1).strip()
    return text


def parse_model_response(response):
    response = strip_json_fence(response)
    try:
        return json.loads(response), None
    except json.JSONDecodeError as exc:
        return None, f"Model response is not valid JSON: {exc}"


def task_requires_visual_presence_check(task):
    if not isinstance(task, str):
        return False

    has_presence_condition = re.search(
        r"\bif\b.{0,240}\b(missing|absent|not\s+present|present|available)\b",
        task,
        flags=re.IGNORECASE,
    )
    has_inspection_intent = re.search(
        r"\b(check|inspect|verify|determine|look\s+for|see\s+whether)\b",
        task,
        flags=re.IGNORECASE,
    )
    return bool(has_presence_condition and has_inspection_intent)


def validate_visual_presence_check(payload):
    if not isinstance(payload, dict):
        return "Visual presence response must be a JSON object."

    inspection_area = payload.get("inspection_area")
    if not isinstance(inspection_area, str) or not inspection_area.strip():
        return "Visual presence response must name the inspection_area."

    target = payload.get("target")
    if not isinstance(target, str) or not target.strip():
        return "Visual presence response must name the target."

    area_visible = payload.get("inspection_area_visible")
    if not isinstance(area_visible, bool):
        return "inspection_area_visible must be true or false."

    present = payload.get("present")
    bbox = payload.get("bbox")
    evidence = payload.get("evidence")
    if not isinstance(evidence, str) or not evidence.strip():
        return "Visual presence response must include non-empty evidence."

    if not area_visible:
        if present is not None or bbox is not None:
            return (
                "When the inspection area is not visible, present and bbox "
                "must both be null."
            )
        return None

    if not isinstance(present, bool):
        return "When the inspection area is visible, present must be true or false."

    if not present:
        if bbox is not None:
            return "bbox must be null when the target is not present."
        return None

    if not isinstance(bbox, list) or len(bbox) != 4:
        return "bbox must contain [left, top, right, bottom] when present is true."
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        or value > 1000
        for value in bbox
    ):
        return "Every bbox coordinate must be a finite number from 0 to 1000."
    left, top, right, bottom = bbox
    if right <= left or bottom <= top:
        return "bbox right/bottom must be greater than left/top."

    return None


def ask_planner_for_visual_presence(agent, task, image_path, auto_retry):
    image = load_image(image_path)
    retry_error = None
    original_instruct = agent.instruct

    try:
        agent.instruct = VISUAL_PRESENCE_INSTRUCT
        for _ in range(auto_retry + 1):
            prompt = f"""Task command:
{task}

Current RGB observation is attached.
Perform only the focused visual presence check and return strict JSON."""
            if retry_error:
                prompt += (
                    "\n\nYour previous response was invalid: "
                    f"{retry_error}\nReturn corrected strict JSON only."
                )

            response = agent.chat(text=prompt, image=image)
            payload, parse_error = parse_model_response(response)
            if parse_error:
                retry_error = parse_error
                continue

            validation_error = validate_visual_presence_check(payload)
            if validation_error:
                retry_error = validation_error
                continue

            payload["_raw_response"] = response
            return payload
    finally:
        agent.instruct = original_instruct
        image.close()

    raise RuntimeError(
        "Failed to get a valid visual presence check after retries: "
        f"{retry_error}"
    )


def print_visual_presence_check(payload):
    area = payload["inspection_area"]
    target = payload["target"]
    if not payload["inspection_area_visible"]:
        print(
            "Focused RGB presence check: inspection area "
            f"'{area}' is not visible; target presence was not decided."
        )
        return

    result = "present" if payload["present"] else "not present"
    print(f"Focused RGB presence check: '{target}' is {result} in '{area}'.")
    print(f"Focused RGB evidence: {payload['evidence']}")


def validate_plan(plan, allowed_action_names, allowed_entities=None):
    if not isinstance(plan, dict):
        return "Model response must be a JSON object."

    status = plan.get("status")
    if status == "DONE":
        if not isinstance(plan.get("summary", ""), str):
            return "DONE response must include a string summary."
        return None

    if status != "ACTION":
        return "status must be ACTION or DONE."

    action = plan.get("action")
    if not isinstance(action, str) or not action.strip():
        return "ACTION response must include a non-empty action string."

    reason = plan.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        return "ACTION response must include a non-empty reason string."

    action_name, action_error = parse_action_call(action)
    if action_error:
        return action_error

    if action_name == "DONE":
        return "Use status DONE instead of ACTION with DONE()."

    if allowed_action_names and action_name not in allowed_action_names:
        allowed = ", ".join(sorted(allowed_action_names))
        return f"Action '{action_name}' is not in the closed action set: {allowed}."

    if allowed_entities:
        _, action_args, action_error = parse_action_details(action)
        if action_error:
            return action_error

        allowed_entity_set = set(allowed_entities)
        for arg in action_args:
            if not isinstance(arg, str) or not arg.strip():
                return "Action arguments must be quoted entity names."
            if arg not in allowed_entity_set:
                allowed = ", ".join(allowed_entities)
                return (
                    f"Action argument '{arg}' is not in the allowed entity set. "
                    f"Copy entity names exactly from this list: {allowed}."
                )

    return None


def format_allowed_entities(allowed_entities):
    if not allowed_entities:
        return ""

    entity_lines = "\n".join(f"- {entity}" for entity in allowed_entities)
    return f"""Allowed entity set:
All action arguments must be copied exactly from this set. Do not invent synonyms, colors, sides, or location names outside this set.
{entity_lines}
"""


def build_step_prompt(
    task,
    trajectory,
    held_object=None,
    allowed_entities=None,
    visual_presence_check=None,
    include_action_history=True,
    retry_error=None,
):
    history_lines = []
    if include_action_history:
        for item in trajectory:
            line = f"Step {item['step']}: {item['action']} -> assumed successful."
            if item.get("next_observation"):
                line += f" Next observation: {item['next_observation']}"
            history_lines.append(line)

    history = "\n".join(history_lines) if history_lines else "No actions yet."
    prompt = f"""Task:
{task}

{format_allowed_entities(allowed_entities)}
{format_robot_state(held_object)}
"""

    if include_action_history:
        prompt += f"""
Executed action history:
{history}
"""

    if visual_presence_check and visual_presence_check.get(
        "inspection_area_visible"
    ):
        presence_text = (
            "present" if visual_presence_check["present"] else "not present"
        )
        prompt += f"""
Focused current-RGB object-presence result:
- inspection_area: {visual_presence_check['inspection_area']}
- target: {visual_presence_check['target']}
- physical_target_presence: {presence_text}
- visual_evidence: {visual_presence_check['evidence']}

Use this focused RGB result when selecting the task's presence-dependent branch.
Do not reinterpret a fixed environmental label or a different physical object as the target.
"""

    prompt += """
Current RGB observation is attached.

Decide whether the task is complete. If not complete, output the next action."""

    if retry_error:
        prompt += f"\n\nYour previous response was invalid: {retry_error}\nReturn corrected strict JSON only."

    return prompt


def ask_model(
    agent,
    task,
    image_path,
    trajectory,
    held_object,
    allowed_action_names,
    allowed_entities,
    auto_retry,
    visual_presence_check=None,
    include_action_history=True,
):
    image = load_image(image_path)
    retry_error = None

    try:
        for _ in range(auto_retry + 1):
            prompt = build_step_prompt(
                task,
                trajectory,
                held_object=held_object,
                allowed_entities=allowed_entities,
                visual_presence_check=visual_presence_check,
                include_action_history=include_action_history,
                retry_error=retry_error,
            )
            response = agent.chat(text=prompt, image=image)
            plan, parse_error = parse_model_response(response)
            if parse_error:
                retry_error = parse_error
                continue

            validation_error = validate_plan(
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


def print_image_menu(files):
    if not files:
        print("No image files found in the observation folder.")
        return
    print("\nAvailable observation images:")
    for idx, path in enumerate(files, start=1):
        print(f"  {idx:>3}. {path}")


def choose_next_observation(observation_dir, current_image):
    files = image_files(observation_dir)
    print_image_menu(files)

    while True:
        choice = input(
            "\nSelect next observation image by number/path "
            "('r' refresh, 'same' reuse current, 'q' stop batch): "
        ).strip()

        if choice.lower() in {"q", "quit", "exit", "stop"}:
            return None, True

        if choice.lower() in {"same", "s"}:
            return str(current_image), False

        if choice.lower() in {"r", "refresh"}:
            files = image_files(observation_dir)
            print_image_menu(files)
            continue

        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(files):
                return str(files[idx - 1]), False
            print(f"Index out of range. Choose 1 to {len(files)}.")
            continue

        path = Path(choice).expanduser()
        if not path.is_absolute():
            path = Path(observation_dir) / path
        if path.exists() and path.suffix.lower() in IMAGE_EXTENSIONS:
            return str(path), False

        print("Invalid choice. Enter a listed number or an image path.")


def safe_filename_part(value):
    value = str(value) if value is not None else "task"
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_")
    return value or "task"


def unique_path(path):
    if not path.exists():
        return path

    for idx in range(1, 1000):
        candidate = path.with_name(f"{path.stem}-{idx}{path.suffix}")
        if not candidate.exists():
            return candidate

    raise FileExistsError(f"Could not find a unique output path for {path}")


def markdown_image(path, alt_text, base_dir=None):
    if not path:
        return ""
    image_path = Path(path).expanduser()
    if base_dir:
        if not image_path.is_absolute():
            image_path = Path.cwd() / image_path
        link_path = os.path.relpath(image_path, base_dir)
    else:
        link_path = str(image_path)
    return f"![{alt_text}]({Path(link_path).as_posix()})"


def save_trace_markdown(output_path, payload):
    md_path = output_path.with_suffix(".md")
    md_dir = md_path.parent
    with open(md_path, "w", encoding="utf-8") as md_file:
        md_file.write(f"# Closed-loop VLM Trace\n\n")
        md_file.write(f"- Task index: `{payload['task_source']['index']}`\n")
        md_file.write(f"- Image name: `{payload['task_source'].get('image_name')}`\n")
        md_file.write(f"- Task: {payload['task']}\n")
        md_file.write(f"- Prompt file: `{payload.get('prompt_file')}`\n")
        allowed_entities = payload["task_source"].get("allowed_entities", [])
        if allowed_entities:
            md_file.write(f"- Allowed entities: {', '.join(allowed_entities)}\n")
        md_file.write(f"- Final status: `{payload['final_status'].get('status')}`\n")
        summary = payload["final_status"].get("summary")
        if summary:
            md_file.write(f"- Summary: {summary}\n")
        final_robot_state = payload.get("final_robot_state")
        if final_robot_state:
            md_file.write(f"- Final held object: `{final_robot_state.get('held_object')}`\n")
        final_presence_check = payload["final_status"].get("visual_presence_check")
        if final_presence_check:
            md_file.write(
                "- Final focused RGB presence check: "
                f"`{final_presence_check.get('target')}` in "
                f"`{final_presence_check.get('inspection_area')}`\n"
            )

        md_file.write("\n## Initial Observation\n\n")
        md_file.write(f"`{payload['initial_image']}`\n\n")
        md_file.write(f"{markdown_image(payload['initial_image'], 'initial observation', md_dir)}\n\n")

        md_file.write("## Steps\n\n")
        if not payload["trajectory"]:
            md_file.write("No action steps were recorded.\n")
            return md_path

        for item in payload["trajectory"]:
            step = item["step"]
            md_file.write(f"### Step {item['step']}\n\n")
            md_file.write(f"**Observation**: `{item['observation']}`\n\n")
            md_file.write(f"{markdown_image(item['observation'], f'observation step {step}', md_dir)}\n\n")
            if item.get("robot_state_before"):
                held_before = item["robot_state_before"].get("held_object")
                md_file.write(f"**Robot state before action**: `held_object={held_before}`\n\n")
            presence_check = item.get("visual_presence_check")
            if presence_check:
                area_visible = presence_check.get("inspection_area_visible")
                present = presence_check.get("present")
                md_file.write("**Focused RGB presence check**:\n\n")
                md_file.write(
                    f"- Inspection area: `{presence_check.get('inspection_area')}`\n"
                )
                md_file.write(f"- Area visible: `{area_visible}`\n")
                md_file.write(f"- Target: `{presence_check.get('target')}`\n")
                md_file.write(f"- Present: `{present}`\n")
                md_file.write(
                    f"- Evidence: {presence_check.get('evidence', '')}\n\n"
                )
            md_file.write(f"**Action**: `{item['action']}`\n\n")
            if item.get("robot_state_after"):
                held_after = item["robot_state_after"].get("held_object")
                md_file.write(f"**Robot state after action**: `held_object={held_after}`\n\n")
            if item.get("reason"):
                md_file.write(f"**Reason**: {item['reason']}\n\n")
            if item.get("next_observation"):
                md_file.write(f"**Next observation**: `{item['next_observation']}`\n\n")
                md_file.write(f"{markdown_image(item['next_observation'], f'next observation step {step}', md_dir)}\n\n")
            if item.get("raw_model_response"):
                md_file.write("**Raw model response**:\n\n")
                md_file.write("```json\n")
                md_file.write(f"{item['raw_model_response']}\n")
                md_file.write("```\n\n")

    return md_path


def save_trace(
    output_dir,
    task_source,
    task,
    initial_image,
    trajectory,
    final_status,
    final_held_object=None,
    prompt_file=None,
):
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y-%m-%d-%H-%M-%S")
    image_stem = Path(task_source.get("image_name") or "task").stem
    task_part = safe_filename_part(f"{task_source['index']:03d}-{image_stem}")
    output_path = unique_path(output_root / f"trace-task-{task_part}-{timestamp}.json")

    payload = {
        "task_source": task_source,
        "task": task,
        "prompt_file": prompt_file,
        "initial_image": str(initial_image),
        "final_status": final_status,
        "final_robot_state": robot_state_payload(final_held_object),
        "trajectory": trajectory,
    }
    with open(output_path, "w", encoding="utf-8") as json_file:
        json.dump(payload, json_file, ensure_ascii=False, indent=2)

    markdown_path = save_trace_markdown(output_path, payload)

    return output_path, markdown_path


def save_batch_summary(output_dir, task_results):
    output_root = Path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y-%m-%d-%H-%M-%S")
    output_path = unique_path(output_root / f"batch-summary-{timestamp}.json")

    with open(output_path, "w", encoding="utf-8") as json_file:
        json.dump(task_results, json_file, ensure_ascii=False, indent=2)

    return output_path


def build_agent_config(args):
    config = dict(CloseAI_Config_GPT)

    endpoint = args.closeai_endpoint or args.gpt_endpoint
    if endpoint or args.closeai_base_url:
        config["endpoint"] = build_closeai_endpoint(
            endpoint=endpoint,
            base_url=args.closeai_base_url,
        )

    key = args.closeai_key or args.gpt_key
    if key:
        config["key"] = key

    if args.closeai_model:
        config["model"] = args.closeai_model

    validate_closeai_config(config)
    return config


def validate_closeai_config(config):
    endpoint = config.get("endpoint", "")
    key = config.get("key", "")
    model = config.get("model", "")

    if not key:
        raise ValueError(
            "CloseAI API key is not configured. Set it with --closeai-key, "
            "the CLOSEAI_API_KEY/CLOSEAI_KEY environment variable, "
            "or utils_closeai.py."
        )

    if not endpoint:
        raise ValueError(
            "CloseAI endpoint is not configured. Set --closeai-endpoint, "
            "or set --closeai-base-url."
        )

    if not model:
        raise ValueError(
            "CloseAI model is not configured. Set --closeai-model or CLOSEAI_MODEL."
        )

    if not endpoint.startswith(("http://", "https://")):
        raise ValueError("CloseAI endpoint must start with http:// or https://.")


def run_single_task(
    args,
    agent,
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

    load_image(initial_image).close()

    trajectory = []
    held_object = None
    final_status = {"status": "MAX_STEPS", "summary": "Planner stopped at max_steps."}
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

    try:
        for step in range(1, args.max_steps + 1):
            print(f"\n--- Planning step {step} for task index {task_source['index']} ---")
            print(f"Current observation: {current_image}")
            print(f"Current held_object: {held_object}")

            visual_presence_check = None
            if task_requires_visual_presence_check(task):
                visual_presence_check = ask_planner_for_visual_presence(
                    agent=agent,
                    task=task,
                    image_path=current_image,
                    auto_retry=args.auto_retry,
                )
                print_visual_presence_check(visual_presence_check)

            plan = ask_model(
                agent=agent,
                task=task,
                image_path=current_image,
                trajectory=trajectory,
                held_object=held_object,
                allowed_action_names=allowed_action_names,
                allowed_entities=task_source.get("allowed_entities", []),
                auto_retry=args.auto_retry,
                visual_presence_check=visual_presence_check,
                include_action_history=not args.no_action_history,
            )

            if plan["status"] == "DONE":
                final_status = {
                    "status": "DONE",
                    "summary": plan.get("summary", ""),
                    "step": step,
                }
                if visual_presence_check:
                    final_status["visual_presence_check"] = visual_presence_check
                print(f"\nPlanner says DONE: {final_status['summary']}")
                break

            action = plan["action"]
            held_object_before = held_object
            held_object_after = update_held_object(held_object, action)
            print(f"\nPlanned action: {action}")
            if args.show_reason and plan.get("reason"):
                print(f"Reason: {plan['reason']}")
            if held_object_after != held_object_before:
                print(f"Robot state update: held_object {held_object_before} -> {held_object_after}")
            print("Assuming this action was executed safely and successfully.")

            next_observation, user_stopped = choose_next_observation(
                observation_dir, current_image
            )
            trajectory.append(
                {
                    "step": step,
                    "observation": current_image,
                    "robot_state_before": robot_state_payload(held_object_before),
                    "action": action,
                    "reason": plan.get("reason", ""),
                    "robot_state_after": robot_state_payload(held_object_after),
                    "next_observation": next_observation,
                    "raw_model_response": plan.get("_raw_response", ""),
                    "visual_presence_check": visual_presence_check,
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
            print(f"Reached max_steps={args.max_steps}.")

    except Exception as exc:
        final_status = {"status": "ERROR", "summary": str(exc)}

    finally:
        json_output_path, markdown_output_path = save_trace(
            output_dir=args.output_dir,
            task_source=task_source,
            task=task,
            initial_image=initial_image,
            trajectory=trajectory,
            final_status=final_status,
            final_held_object=held_object,
            prompt_file=get_prompt_file(args),
        )
        print(f"\nSaved task trace to: {json_output_path}")
        print(f"Saved visual trace to: {markdown_output_path}")

    return {
        "task_index": task_source["index"],
        "image_name": task_source.get("image_name"),
        "task": task,
        "initial_image": initial_image,
        "allowed_entities": task_source.get("allowed_entities", []),
        "trace_path": str(json_output_path),
        "visual_trace_path": str(markdown_output_path),
        "final_robot_state": robot_state_payload(held_object),
        "final_status": final_status,
    }


def main():
    args = parse_args()

    task_sources = select_task_sources(args)
    prompt_file = get_prompt_file(args)
    PROMPT_LMP = read_txt(prompt_file)
    allowed_action_names = extract_allowed_action_names(PROMPT_LMP)
    try:
        CloseAI_Config_GPT = build_agent_config(args)
    except ValueError as exc:
        raise SystemExit(f"Configuration error: {exc}")
    agent = Agent.from_config(CloseAI_Config_GPT, instruct=PROMPT_LMP)

    print("\nClosed-loop VLM planner started.")
    print(f"Tasks file: {task_sources[0]['tasks_file']}")
    print(f"Selected tasks: {task_sources[0]['index']} to {task_sources[-1]['index']}")
    print(f"Total selected tasks: {len(task_sources)}")
    print(f"Prompt file: {prompt_file}")
    print(f"Action history in requests: {not args.no_action_history}")
    if task_sources[0].get("allowed_entities"):
        print(f"Loaded {len(task_sources[0]['allowed_entities'])} allowed entities from the tasks file.")
    if allowed_action_names:
        print(f"Loaded {len(allowed_action_names)} action names from {prompt_file}.")
    else:
        print("Warning: no function-like action names were parsed from the prompt file.")

    task_results = []
    stop_batch = False

    for offset, task_source in enumerate(task_sources, start=1):
        try:
            result = run_single_task(
                args=args,
                agent=agent,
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
        if status in {"ERROR", "MAX_STEPS"}:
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

    summary_path = save_batch_summary(args.output_dir, task_results)
    print(f"\nSaved batch summary to: {summary_path}")
    if stop_batch:
        print("Batch stopped before all selected tasks were completed.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrupted by user.", file=sys.stderr)
        sys.exit(130)
