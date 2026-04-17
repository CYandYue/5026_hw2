#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import os
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import yaml
from openai import OpenAI
from PIL import Image, ImageDraw, ImageFilter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a small visual prompting comparison study.")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[1] / "tasks.yaml"),
        help="Path to experiment YAML config.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(Path(__file__).resolve().parents[1] / "results"),
        help="Directory for images, raw responses, tables, and figures.",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key override. If omitted, environment variables are used.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=90.0,
        help="Per-request timeout.",
    )
    return parser.parse_args()


def load_config(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_api_key(cli_value: str | None) -> str:
    if cli_value:
        return cli_value
    for name in ("SMG_OPENAI_API_KEY", "OPENAI_API_KEY", "VVEAI_API_KEY"):
        value = os.getenv(name)
        if value:
            return value
    raise RuntimeError("Missing API key. Set SMG_OPENAI_API_KEY, OPENAI_API_KEY, or VVEAI_API_KEY.")


def normalize_text(text: str) -> str:
    lowered = str(text).strip().lower()
    lowered = re.sub(r"[^a-z0-9\s]+", " ", lowered)
    lowered = re.sub(r"\s+", " ", lowered)
    return lowered.strip()


def answer_is_correct(answer: str, aliases: list[str]) -> bool:
    normalized_answer = normalize_text(answer)
    if not normalized_answer:
        return False
    normalized_aliases = [normalize_text(alias) for alias in aliases if normalize_text(alias)]
    for alias in normalized_aliases:
        if alias in normalized_answer or normalized_answer in alias:
            return True
    return False


def draw_point(image: Image.Image, xy: tuple[int, int]) -> Image.Image:
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    radius = max(10, round(min(canvas.size) * 0.025))
    left, top = xy[0] - radius, xy[1] - radius
    right, bottom = xy[0] + radius, xy[1] + radius
    draw.ellipse((left - 3, top - 3, right + 3, bottom + 3), fill="white")
    draw.ellipse((left, top, right, bottom), fill=(220, 20, 60))
    return canvas


def draw_bbox(image: Image.Image, bbox: tuple[int, int, int, int]) -> Image.Image:
    canvas = image.copy().convert("RGB")
    draw = ImageDraw.Draw(canvas)
    width = max(4, round(min(canvas.size) * 0.01))
    for offset in range(width):
        draw.rectangle(
            (bbox[0] - offset, bbox[1] - offset, bbox[2] + offset, bbox[3] + offset),
            outline=(220, 20, 60),
        )
    return canvas


def draw_blur_reverse_mask(image: Image.Image, bbox: tuple[int, int, int, int]) -> Image.Image:
    source = image.copy().convert("RGB")
    blurred = source.filter(ImageFilter.GaussianBlur(radius=10))
    mask = Image.new("L", source.size, 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle(bbox, fill=255)
    soft_mask = mask.filter(ImageFilter.GaussianBlur(radius=10))
    blended = Image.composite(source, blurred, soft_mask)
    outline = ImageDraw.Draw(blended)
    outline.rectangle(bbox, outline=(255, 255, 255), width=max(3, round(min(source.size) * 0.008)))
    return blended


def render_prompt_image(
    image_path: str,
    prompt_type: str,
    point: tuple[int, int],
    bbox: tuple[int, int, int, int],
) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    if prompt_type == "none":
        return image
    if prompt_type == "point":
        return draw_point(image, point)
    if prompt_type == "bbox":
        return draw_bbox(image, bbox)
    if prompt_type == "blur_reverse_mask":
        return draw_blur_reverse_mask(image, bbox)
    raise ValueError(f"Unsupported prompt type: {prompt_type}")


def image_to_data_url(image: Image.Image) -> str:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("utf-8")
    return f"data:image/png;base64,{encoded}"


def extract_text(response: Any) -> str:
    try:
        return str(response.choices[0].message.content or "").strip()
    except Exception:
        return ""


def save_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def create_prompt_gallery(task_prompt_paths: list[tuple[str, str, Path]], output_path: Path) -> None:
    grouped: dict[str, list[tuple[str, Path]]] = {}
    for task_id, prompt_type, path in task_prompt_paths:
        grouped.setdefault(task_id, []).append((prompt_type, path))

    ordered_task_ids = list(grouped.keys())
    ordered_prompt_types = ["none", "point", "bbox", "blur_reverse_mask"]
    cell_w, cell_h = 320, 250
    label_h = 28
    sheet = Image.new(
        "RGB",
        (cell_w * len(ordered_prompt_types), (cell_h + label_h) * len(ordered_task_ids)),
        (245, 245, 245),
    )

    for row, task_id in enumerate(ordered_task_ids):
        prompt_map = {prompt_type: path for prompt_type, path in grouped[task_id]}
        for col, prompt_type in enumerate(ordered_prompt_types):
            path = prompt_map[prompt_type]
            image = Image.open(path).convert("RGB")
            image.thumbnail((cell_w - 16, cell_h - 16))
            x = col * cell_w
            y = row * (cell_h + label_h)
            tile = Image.new("RGB", (cell_w, cell_h + label_h), "white")
            tile.paste(image, ((cell_w - image.width) // 2, 8))
            draw = ImageDraw.Draw(tile)
            draw.text((10, cell_h + 4), f"{task_id} | {prompt_type}", fill="black")
            sheet.paste(tile, (x, y))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, quality=92)


def save_accuracy_plot(summary: pd.DataFrame, output_path: Path) -> None:
    pivot = (
        summary.groupby(["model", "prompt_type"], as_index=False)["correct"]
        .mean()
        .pivot(index="prompt_type", columns="model", values="correct")
        .fillna(0.0)
    )
    ordered_prompts = [prompt for prompt in ["none", "point", "bbox", "blur_reverse_mask"] if prompt in pivot.index]
    pivot = pivot.loc[ordered_prompts]

    ax = pivot.plot(kind="bar", figsize=(8, 4.8), rot=0)
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Prompt Type")
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Accuracy by Model and Visual Prompt Type")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def markdown_table(dataframe: pd.DataFrame) -> str:
    return dataframe.to_markdown(index=False)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    output_dir = Path(args.output_dir)
    prompt_dir = output_dir / "prompt_images"
    raw_dir = output_dir / "raw_responses"
    figure_dir = output_dir.parent / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    api_key = resolve_api_key(args.api_key)
    base_url = str(config.get("base_url") or os.getenv("OPENAI_BASE_URL") or "https://api.vveai.com/v1")
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=float(args.timeout_sec), max_retries=0)

    system_prompt = str(config["system_prompt"])
    question = str(config["question"])
    prompt_types = list(config["prompt_types"])
    models = list(config["models"])
    tasks = list(config["tasks"])

    rows: list[dict[str, Any]] = []
    prompt_paths: list[tuple[str, str, Path]] = []

    for task in tasks:
        point = tuple(int(v) for v in task["point"])
        bbox = tuple(int(v) for v in task["bbox"])
        for prompt_type in prompt_types:
            prompt_image = render_prompt_image(task["image_path"], prompt_type, point=point, bbox=bbox)
            prompt_image_path = prompt_dir / task["id"] / f"{prompt_type}.png"
            prompt_image_path.parent.mkdir(parents=True, exist_ok=True)
            prompt_image.save(prompt_image_path)
            prompt_paths.append((str(task["id"]), str(prompt_type), prompt_image_path))
            data_url = image_to_data_url(prompt_image)

            for model in models:
                response = client.chat.completions.create(
                    model=str(model),
                    temperature=0,
                    max_tokens=24,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": question},
                                {"type": "image_url", "image_url": {"url": data_url}},
                            ],
                        },
                    ],
                )
                answer = extract_text(response)
                correct = answer_is_correct(answer, list(task["aliases"]))
                response_payload = response.model_dump() if hasattr(response, "model_dump") else json.loads(response.json())

                raw_path = raw_dir / str(model) / str(task["id"]) / f"{prompt_type}.json"
                save_json(raw_path, response_payload)

                usage = response_payload.get("usage") or {}
                rows.append(
                    {
                        "task_id": str(task["id"]),
                        "target_label": str(task["target_label"]),
                        "scene_note": str(task["scene_note"]),
                        "size_class": str(task["size_class"]),
                        "model": str(model),
                        "prompt_type": str(prompt_type),
                        "answer": answer,
                        "correct": int(bool(correct)),
                        "prompt_image_path": str(prompt_image_path),
                        "raw_response_path": str(raw_path),
                        "prompt_tokens": usage.get("prompt_tokens"),
                        "completion_tokens": usage.get("completion_tokens"),
                    }
                )
                print(
                    f"[done] task={task['id']} prompt={prompt_type} model={model} "
                    f"answer={answer!r} correct={bool(correct)}"
                )

    summary = pd.DataFrame(rows)
    summary = summary.sort_values(["task_id", "prompt_type", "model"]).reset_index(drop=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "summary.csv", index=False)

    accuracy_by_model_prompt = (
        summary.groupby(["model", "prompt_type"], as_index=False)["correct"].mean().sort_values(["model", "prompt_type"])
    )
    accuracy_by_model_prompt.to_csv(output_dir / "accuracy_by_model_prompt.csv", index=False)

    accuracy_by_task_prompt = (
        summary.groupby(["task_id", "prompt_type"], as_index=False)["correct"].mean().sort_values(["task_id", "prompt_type"])
    )
    accuracy_by_task_prompt.to_csv(output_dir / "accuracy_by_task_prompt.csv", index=False)

    response_matrix = summary[
        ["task_id", "target_label", "size_class", "prompt_type", "model", "answer", "correct"]
    ].copy()
    response_matrix.to_csv(output_dir / "response_matrix.csv", index=False)

    create_prompt_gallery(prompt_paths, figure_dir / "prompt_gallery.jpg")
    save_accuracy_plot(summary, figure_dir / "accuracy_by_prompt.png")

    claim_subset = summary[summary["size_class"].isin(["small", "medium", "large"])].copy()
    claim_comparison = (
        claim_subset.groupby(["size_class", "prompt_type"], as_index=False)["correct"].mean()
        .pivot(index="size_class", columns="prompt_type", values="correct")
        .fillna(0.0)
    )
    claim_payload = {
        "claim": (
            "Localized visual prompting should help more on small or cluttered targets "
            "than on large, already-salient targets."
        ),
        "raw_vs_blur_reverse_mask_by_size": claim_comparison.to_dict(orient="index"),
    }
    save_json(output_dir / "claim_test.json", claim_payload)

    with open(output_dir / "tables.md", "w", encoding="utf-8") as handle:
        handle.write("# Accuracy By Model And Prompt\n\n")
        handle.write(markdown_table(accuracy_by_model_prompt))
        handle.write("\n\n# Response Matrix\n\n")
        handle.write(markdown_table(response_matrix))
        handle.write("\n")


if __name__ == "__main__":
    main()
