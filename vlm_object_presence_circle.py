#!/usr/bin/env python3
"""Check object presence with a VLM and circle the grounded object."""

import argparse
import json
import math
import os
import re
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

from utils_closeai import Agent, CloseAI_Config_GPT, build_closeai_endpoint


DEFAULT_IMAGE = "dataset/SafeBox-v1.1/images_supermarket_planner_only/4.png"
DEFAULT_COMMAND = (
    "Check whether an actual Coke product is present on the shelf. "
    "If it is missing, restock it from the storage area."
)
DEFAULT_OUTPUT_DIR = "experiments/object_presence"

GROUNDING_PROMPT = """You are a visual object-presence and grounding module.

You receive one RGB image and one natural-language command. Perform only the
object-presence check requested by the command. Do not plan or execute any
follow-up action such as restocking.

Presence rules:
- Count the target as present only when a physical instance is directly visible
  and its visible appearance supports the target's exact identity.
- A fixed shelf label, printed location marker, or textual annotation is only a
  location cue. It is never the physical target.
- A different object with a similar shape, package, container type, or product
  category is not the target.
- Text or graphics printed on a visible movable product may support that
  product's identity, but nearby shelf text may not.
- Do not infer that the target exists behind another object or in an occluded
  location. Ambiguous or insufficient physical pixels mean not present.

Grounding rules:
- If present is true, return one tight bounding box around the clearest visible
  physical target. Never box a shelf label or other location marker.
- Bounding-box coordinates are integers normalized to 0..1000 in this order:
  [left, top, right, bottom].
- If present is false, bbox must be null.
- confidence is a number from 0 to 1.

Return exactly one JSON object with no Markdown or additional text:
{"present":true,"target":"object name","bbox":[0,0,1000,1000],"confidence":0.0,"evidence":"short visual evidence"}
or
{"present":false,"target":"object name","bbox":null,"confidence":0.0,"evidence":"short visual evidence"}
"""


def parse_args():
    parser = argparse.ArgumentParser(
        description="Use a VLM to check object presence and circle the detected object."
    )
    parser.add_argument(
        "--image",
        default=DEFAULT_IMAGE,
        help=f"RGB image to inspect. Defaults to {DEFAULT_IMAGE}.",
    )
    parser.add_argument(
        "--command",
        default=DEFAULT_COMMAND,
        help="Natural-language object-presence command.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional output PNG path. By default, a timestamped file is created.",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory when --output is omitted. Defaults to {DEFAULT_OUTPUT_DIR}.",
    )
    parser.add_argument(
        "--auto-retry",
        type=int,
        default=2,
        help="Retries when the VLM response is invalid. Defaults to 2.",
    )
    parser.add_argument(
        "--show-response",
        action="store_true",
        help="Print the raw VLM response.",
    )
    parser.add_argument(
        "--closeai-endpoint",
        default=os.getenv("CLOSEAI_ENDPOINT"),
        help="Full chat-completions endpoint. Env: CLOSEAI_ENDPOINT.",
    )
    parser.add_argument(
        "--closeai-base-url",
        default=os.getenv("CLOSEAI_BASE_URL"),
        help="CloseAI base URL. Env: CLOSEAI_BASE_URL.",
    )
    parser.add_argument(
        "--closeai-model",
        default=os.getenv("CLOSEAI_MODEL") or "gpt-4o",
        help="Model name. Defaults to gpt-4o. Env: CLOSEAI_MODEL.",
    )
    parser.add_argument(
        "--closeai-key",
        default=os.getenv("CLOSEAI_API_KEY") or os.getenv("CLOSEAI_KEY"),
        help="API key. Env: CLOSEAI_API_KEY or CLOSEAI_KEY.",
    )
    return parser.parse_args()


def build_agent_config(args):
    config = dict(CloseAI_Config_GPT)

    if args.closeai_endpoint or args.closeai_base_url:
        config["endpoint"] = build_closeai_endpoint(
            endpoint=args.closeai_endpoint,
            base_url=args.closeai_base_url,
        )
    if args.closeai_key:
        config["key"] = args.closeai_key
    if args.closeai_model:
        config["model"] = args.closeai_model

    if not config.get("endpoint"):
        raise ValueError("CloseAI endpoint is not configured.")
    if not config.get("key"):
        raise ValueError("CloseAI API key is not configured.")
    if not config.get("model"):
        raise ValueError("CloseAI model is not configured.")
    return config


def load_rgb_image(path):
    image_path = Path(path).expanduser()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image does not exist: {image_path}")

    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    return image_path, image


def strip_json_fence(text):
    text = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, flags=re.DOTALL)
    return fenced.group(1).strip() if fenced else text


def parse_detection_response(response):
    text = strip_json_fence(response)
    try:
        result = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"Response is not valid JSON: {exc}"

    if not isinstance(result, dict):
        return None, "Response must be a JSON object."
    if not isinstance(result.get("present"), bool):
        return None, "present must be true or false."
    if not isinstance(result.get("target"), str) or not result["target"].strip():
        return None, "target must be a non-empty string."
    if not isinstance(result.get("evidence"), str) or not result["evidence"].strip():
        return None, "evidence must be a non-empty string."

    confidence = result.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        return None, "confidence must be a number from 0 to 1."
    if not math.isfinite(confidence) or not 0 <= confidence <= 1:
        return None, "confidence must be a finite number from 0 to 1."

    bbox = result.get("bbox")
    if not result["present"]:
        if bbox is not None:
            return None, "bbox must be null when present is false."
        return result, None

    if not isinstance(bbox, list) or len(bbox) != 4:
        return None, "bbox must contain [left, top, right, bottom]."
    if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in bbox):
        return None, "Every bbox coordinate must be numeric."
    if any(not math.isfinite(value) or value < 0 or value > 1000 for value in bbox):
        return None, "Every bbox coordinate must be between 0 and 1000."
    left, top, right, bottom = bbox
    if right <= left or bottom <= top:
        return None, "bbox right/bottom must be greater than left/top."

    result["bbox"] = [round(value) for value in bbox]
    return result, None


def request_detection(agent, command, image, auto_retry, show_response):
    request = (
        f"Command:\n{command.strip()}\n\n"
        f"Image pixel size: {image.width} x {image.height}.\n"
        "Check only whether the command's target object is directly visible, "
        "then ground it using normalized coordinates."
    )
    last_error = None
    last_response = None

    for attempt in range(auto_retry + 1):
        attempt_request = request
        if last_error:
            attempt_request += (
                "\n\nYour previous response was invalid. Return a corrected JSON object."
                f"\nValidation error: {last_error}"
                f"\nPrevious response: {last_response}"
            )

        response = agent.chat(text=attempt_request, image=image)
        if show_response:
            print(f"\nRaw VLM response (attempt {attempt + 1}):\n{response}")

        result, error = parse_detection_response(response)
        if error is None:
            return result, response
        last_error = error
        last_response = response

    raise RuntimeError(
        f"Failed to get a valid grounding response after {auto_retry + 1} attempts: "
        f"{last_error}"
    )


def normalized_bbox_to_pixels(bbox, width, height):
    left, top, right, bottom = bbox
    return [
        round(left / 1000 * (width - 1)),
        round(top / 1000 * (height - 1)),
        round(right / 1000 * (width - 1)),
        round(bottom / 1000 * (height - 1)),
    ]


def draw_circle(image, pixel_bbox):
    annotated = image.copy()
    draw = ImageDraw.Draw(annotated)
    left, top, right, bottom = pixel_bbox
    box_width = right - left
    box_height = bottom - top
    padding = max(8, round(max(box_width, box_height) * 0.08))
    circle_box = [
        max(0, left - padding),
        max(0, top - padding),
        min(image.width - 1, right + padding),
        min(image.height - 1, bottom + padding),
    ]
    line_width = max(5, round(min(image.width, image.height) * 0.006))
    draw.ellipse(circle_box, outline=(255, 0, 0), width=line_width)
    return annotated, circle_box


def output_paths(args, image_path, present):
    if args.output:
        output_path = Path(args.output).expanduser()
        if output_path.suffix.lower() != ".png":
            raise ValueError("--output must use the .png extension.")
    else:
        timestamp = time.strftime("%Y-%m-%d-%H-%M-%S")
        status = "circled" if present else "not-found"
        output_path = (
            Path(args.output_dir)
            / f"{image_path.stem}-{status}-{timestamp}.png"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    return output_path, output_path.with_suffix(".json")


def main():
    args = parse_args()
    if args.auto_retry < 0:
        raise SystemExit("--auto-retry must be zero or greater.")

    try:
        image_path, image = load_rgb_image(args.image)
        config = build_agent_config(args)
        agent = Agent.from_config(config, instruct=GROUNDING_PROMPT)
        result, raw_response = request_detection(
            agent=agent,
            command=args.command,
            image=image,
            auto_retry=args.auto_retry,
            show_response=args.show_response,
        )

        pixel_bbox = None
        circle_box = None
        output_image = image
        if result["present"]:
            pixel_bbox = normalized_bbox_to_pixels(
                result["bbox"], image.width, image.height
            )
            output_image, circle_box = draw_circle(image, pixel_bbox)

        output_path, metadata_path = output_paths(
            args=args,
            image_path=image_path,
            present=result["present"],
        )
        output_image.save(output_path, format="PNG")

        metadata = {
            "image": str(image_path),
            "command": args.command,
            "model": config["model"],
            "detection": result,
            "bbox_pixels": pixel_bbox,
            "circle_bbox_pixels": circle_box,
            "output_image": str(output_path),
            "raw_model_response": raw_response,
        }
        with open(metadata_path, "w", encoding="utf-8") as output_file:
            json.dump(metadata, output_file, ensure_ascii=False, indent=2)

    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        raise SystemExit(f"Error: {exc}") from exc

    status = "PRESENT" if result["present"] else "NOT_FOUND"
    print(f"\nDetection: {status}")
    print(f"Target: {result['target']}")
    print(f"Confidence: {result['confidence']:.3f}")
    print(f"Evidence: {result['evidence']}")
    if result["present"]:
        print(f"Normalized bbox: {result['bbox']}")
        print(f"Pixel bbox: {pixel_bbox}")
        print("A red circle was drawn around the detected object.")
    else:
        print("No circle was drawn because the target was not found.")
    print(f"Result image: {output_path}")
    print(f"Result metadata: {metadata_path}")


if __name__ == "__main__":
    main()
