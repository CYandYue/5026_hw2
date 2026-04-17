#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import nbformat as nbf
import pandas as pd


HYPOTHESES = [
    "Point and blur-reverse-mask prompts will outperform a bounding box on small cluttered targets because they localize the referent without enclosing much distracting context.",
    "Large salient objects will already be easy for both models, so the gain from visual prompting will be smaller on the blue recycling-bin task.",
    "chatgpt-4o-latest will be more robust than Qwen2.5-VL-32B-Instruct when no visual cue is provided, especially on the smallest target.",
]

CLAIM_TEXT = (
    "On the small cluttered target (condiment packets), prompt type matters more than model family: "
    "the point prompt and blur-reverse-mask both reach 100% accuracy across models, while the bounding box fails for both."
)

FAILURE_TAXONOMY = [
    (
        "Context contamination",
        "A bounding box pulls in nearby distractors and the model answers a semantically related but wrong object.",
        "Task 1 bbox: chatgpt-4o-latest -> 'Candy wrappers'; Qwen2.5-VL-32B-Instruct -> 'packets of coffee creamer'.",
    ),
    (
        "Category drift",
        "The model stays near the right region but shifts to the wrong fine-grained class.",
        "Task 2 bbox: chatgpt-4o-latest -> 'Red bowl' instead of the red plate.",
    ),
    (
        "Prompt artifact overfitting",
        "The model over-interprets the edited image and collapses the object into a different shape category.",
        "Task 3 blur-reverse-mask: Qwen2.5-VL-32B-Instruct -> 'blue cup' instead of the blue recycling bin.",
    ),
    (
        "Cue omission",
        "Without an explicit visual cue, the model defaults to the most salient object in the scene.",
        "Task 1 no prompt: Qwen2.5-VL-32B-Instruct -> 'stack of papers' instead of the condiment packets.",
    ),
]

ANALYSIS_TEXT = """This experiment tested whether visual prompting improves referent resolution for vision-language models, rather than treating VLMs as generic captioners. I compared two models, chatgpt-4o-latest and Qwen2.5-VL-32B-Instruct, on three grounded object-identification tasks using the same question template: identify the object referred to by a visual cue. The cue types were none, point, bounding box, and blur-reverse-mask. The tasks were intentionally chosen to vary target scale and clutter: small condiment packets on a desk, a medium-sized red plate on a crowded tabletop, and a large blue recycling bin under a desk.

The most useful result is that prompt type clearly mattered, but not all prompt types helped. On the smallest and most cluttered task, the point prompt and blur-reverse-mask both achieved perfect accuracy across the two models, while the bounding box failed for both of them. This supports the idea that a good visual prompt should disambiguate the target without importing too much surrounding context. The box around the condiment packets enclosed enough background that both models drifted toward related but incorrect categories such as candy wrappers or coffee creamer packets. In contrast, the point prompt gave a precise anchor, and the blur-reverse-mask suppressed distractors while preserving enough appearance detail to keep both models on target.

The model comparison is also instructive. chatgpt-4o-latest was stronger in the weak-prompt condition: it was still correct on all three no-prompt trials, while Qwen failed on the smallest task by answering with the dominant object in the scene, the stack of papers. That pattern suggests that the stronger model can sometimes infer the likely referent from scene salience alone. However, once an effective cue was added, the gap between models narrowed quickly. Both models reached 100% with the point prompt, which means prompt design dominated model family on this small benchmark.

The red-plate task shows that medium difficulty cases can already be nearly saturated. Both models were correct with no prompt, point, and blur-reverse-mask, while only chatgpt-4o-latest failed under the bounding-box condition by calling the plate a bowl. This is a useful reminder that a prompt is not automatically helpful just because it is explicit. A large box can change the effective task from pinpointing an object to summarizing a region, and the model may then regress to a nearby semantic category rather than the intended referent.

The blue recycling-bin task behaves differently and helps test scale effects. Here the object was large and visually salient, so no prompt, point, and bounding box were all highly successful. The only failure came from Qwen under blur-reverse-mask, where it answered blue cup. That supports the second hypothesis: when the object is already easy, extra prompting gives little benefit and may even introduce artifacts. In other words, stronger visual prompting is most valuable when ambiguity is high, not when the target already dominates the scene.

Overall, the study suggests three takeaways. First, visual prompting helps most on small cluttered targets where referent ambiguity is the actual bottleneck. Second, prompt type matters more than simply having a prompt: point and blur-reverse-mask were useful, but the bounding box was often the least reliable. Third, model strength mainly matters when the cue is weak or missing; once a clean cue is provided, the weaker model can close much of the gap. These results are small-scale, but they illustrate exactly why visual prompting should be studied as an interaction between scene difficulty, prompt geometry, and model family rather than as a single monolithic trick."""


def compact_accuracy_table(accuracy: pd.DataFrame) -> pd.DataFrame:
    pivot = accuracy.pivot(index="model", columns="prompt_type", values="correct").reset_index()
    ordered_columns = [
        column
        for column in ["model", "none", "point", "bbox", "blur_reverse_mask"]
        if column in pivot.columns
    ]
    pivot = pivot[ordered_columns]
    return pivot.round(3)


def response_matrix(summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    prompt_order = ["none", "point", "bbox", "blur_reverse_mask"]
    model_order = ["chatgpt-4o-latest", "Qwen2.5-VL-32B-Instruct"]
    model_labels = {
        "chatgpt-4o-latest": "gpt4o",
        "Qwen2.5-VL-32B-Instruct": "qwen25vl",
    }
    for task_id, group in summary.groupby("task_id"):
        row = {
            "task_id": task_id,
            "target_label": group["target_label"].iloc[0],
            "size_class": group["size_class"].iloc[0],
        }
        for model in model_order:
            for prompt_type in prompt_order:
                subset = group[(group["model"] == model) & (group["prompt_type"] == prompt_type)]
                if subset.empty:
                    continue
                answer = str(subset["answer"].iloc[0])
                correct = "OK" if int(subset["correct"].iloc[0]) == 1 else "ERR"
                key = f"{model_labels[model]}_{prompt_type}"
                row[key] = f"{correct}: {answer}"
        rows.append(row)
    return pd.DataFrame(rows)


def build_report_markdown(
    accuracy_table: pd.DataFrame,
    matrix_table: pd.DataFrame,
    claim_result_lines: list[str],
) -> str:
    setup = """# Assignment 2: Visual Prompting for VLMs

## Models Compared

- chatgpt-4o-latest
- Qwen2.5-VL-32B-Instruct

## Visual Prompt Types

- none
- point
- bbox
- blur_reverse_mask

## Image-Question Tasks

- Task 1: identify condiment packets in `/data/YueChang/Clio/cubicle/images/rgb_120.jpg`
- Task 2: identify a red plate in `/data/YueChang/Clio/cubicle/images/rgb_240.jpg`
- Task 3: identify the blue recycling bin in `/data/YueChang/Clio/cubicle/images/rgb_320.jpg`

## Prompt Gallery

![Prompt Gallery](figures/prompt_gallery.jpg)

## Accuracy Summary
"""
    hypotheses_md = "## Hypotheses\n\n" + "\n".join(f"- {item}" for item in HYPOTHESES)
    claim_md = "## Explicit Claim Test\n\n- Claim: " + CLAIM_TEXT + "\n" + "\n".join(
        f"- {line}" for line in claim_result_lines
    )
    failure_md = "## Failure Cases and Taxonomy\n\n" + "\n".join(
        f"- {name}: {description} Example: {example}" for name, description, example in FAILURE_TAXONOMY
    )
    analysis_md = "## 500-800 Word Analysis\n\n" + ANALYSIS_TEXT
    matrix_md = "## Comparison Matrix\n\n" + matrix_table.to_markdown(index=False)
    accuracy_md = accuracy_table.to_markdown(index=False) + "\n\n![Accuracy Plot](figures/accuracy_by_prompt.png)"
    return "\n\n".join([setup, accuracy_md, hypotheses_md, claim_md, matrix_md, failure_md, analysis_md]) + "\n"


def build_notebook(
    output_path: Path,
    accuracy_table: pd.DataFrame,
    matrix_table: pd.DataFrame,
    claim_result_lines: list[str],
) -> None:
    notebook = nbf.v4.new_notebook()
    notebook.cells = [
        nbf.v4.new_markdown_cell("# Assignment 2: Visual Prompting for VLMs"),
        nbf.v4.new_markdown_cell(
            "## Setup\n\n"
            "- Models: `chatgpt-4o-latest`, `Qwen2.5-VL-32B-Instruct`\n"
            "- Prompt types: `none`, `point`, `bbox`, `blur_reverse_mask`\n"
            "- Tasks: condiment packets, red plate, blue recycling bin\n"
            "- Images: `/data/YueChang/Clio/cubicle/images/rgb_120.jpg`, `rgb_240.jpg`, `rgb_320.jpg`"
        ),
        nbf.v4.new_markdown_cell("## Prompt Gallery\n\n![Prompt Gallery](figures/prompt_gallery.jpg)"),
        nbf.v4.new_markdown_cell("## Accuracy Summary\n\n" + accuracy_table.to_markdown(index=False)),
        nbf.v4.new_markdown_cell("## Comparison Matrix\n\n" + matrix_table.to_markdown(index=False)),
        nbf.v4.new_markdown_cell(
            "## Hypotheses\n\n" + "\n".join(f"- {item}" for item in HYPOTHESES)
        ),
        nbf.v4.new_markdown_cell(
            "## Explicit Claim Test\n\n- Claim: "
            + CLAIM_TEXT
            + "\n"
            + "\n".join(f"- {line}" for line in claim_result_lines)
        ),
        nbf.v4.new_markdown_cell(
            "## Failure Cases and Taxonomy\n\n"
            + "\n".join(
                f"- {name}: {description} Example: {example}"
                for name, description, example in FAILURE_TAXONOMY
            )
        ),
        nbf.v4.new_markdown_cell("## 500-800 Word Analysis\n\n" + ANALYSIS_TEXT),
        nbf.v4.new_code_cell(
            "import pandas as pd\n"
            "summary = pd.read_csv('results/summary.csv')\n"
            "summary[['task_id', 'prompt_type', 'model', 'answer', 'correct']]"
        ),
    ]
    output_path.write_text(nbf.writes(notebook), encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    summary = pd.read_csv(root / "results" / "summary.csv")
    accuracy = pd.read_csv(root / "results" / "accuracy_by_model_prompt.csv")

    accuracy_table = compact_accuracy_table(accuracy)
    matrix_table = response_matrix(summary)

    claim_lines = [
        "Result on Task 1: none = 0.5 average accuracy, point = 1.0, bbox = 0.0, blur_reverse_mask = 1.0.",
        "Interpretation: supported. On the hardest task, point and blur-reverse-mask were perfect across both models, while the bounding box failed for both.",
        "Secondary observation: the large-object task was already easy with none, point, and bbox, so extra prompting provided little gain there.",
    ]

    report_markdown = build_report_markdown(accuracy_table, matrix_table, claim_lines)
    (root / "report.md").write_text(report_markdown, encoding="utf-8")
    build_notebook(root / "assignment2_visual_prompting.ipynb", accuracy_table, matrix_table, claim_lines)


if __name__ == "__main__":
    main()
