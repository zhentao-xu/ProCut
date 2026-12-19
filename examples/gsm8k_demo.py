"""Small local model adapter and prompt-keyed replay for the GSM8K tutorial."""

import hashlib
import itertools
import json
import re
from pathlib import Path

from procut.utils import invoke_llm

DATA = Path(__file__).resolve().parent / "data"
MODEL = "qwen2.5:3b"
OPTIONS = {"temperature": 0, "seed": 42, "num_predict": 256}


def canonical(prompt):
    # Masked units leave empty paragraphs. Use the same spacing after pruning.
    return re.sub(r"\n{2,}", "\n\n", prompt.strip())


def prompt_id(prompt):
    return hashlib.sha256(canonical(prompt).encode()).hexdigest()


def local_answer(prompt, endpoint=None, model=MODEL):
    """Call Ollama using ProCut's regular provider interface."""
    kwargs = dict(OPTIONS)
    if endpoint:
        kwargs["api_base"] = endpoint
    return invoke_llm(
        lm_id=f"ollama/{model}",
        messages=[{"role": "user", "content": canonical(prompt)}],
        additional_kwargs=kwargs,
    )


def replay_answers():
    recording = json.loads((DATA / "gsm8k_replay.json").read_text(encoding="utf-8"))

    def answer(prompt):
        try:
            return recording["answers"][prompt_id(prompt)]
        except KeyError:
            raise ValueError("Unrecorded prompt. Use live mode for edited templates or questions.") from None

    return answer


def record(bundle, masks, rows, constants, endpoint="http://127.0.0.1:11434"):
    """Regenerate the fixture for the tutorial with a local Ollama model."""
    from procut.evaluator import DEFAULT_ANSWER_PARSER
    from procut.models import PromptMaskScorerFactoryColumnMaskValue as Mask

    answers = {}
    for bits in itertools.product((0, 1), repeat=masks.count(Mask.CALCULATE_CONTRIBUTION)):
        switches = iter(bits)
        template = "\n\n".join(
            unit.template
            for unit, mask in zip(bundle, masks, strict=True)
            if mask == Mask.USE or (mask == Mask.CALCULATE_CONTRIBUTION and next(switches))
        )
        for row in rows:
            prompt = template.format(question=row["question"], **constants)
            parsed = DEFAULT_ANSWER_PARSER.parse_answer(local_answer(prompt, endpoint))
            # All five targets are integers. Keep numeric predictions only.
            answers[prompt_id(prompt)] = parsed if re.fullmatch(r"-?\d+", parsed) else ""
    recording = {"model": MODEL, "options": OPTIONS, "answers": answers}
    (DATA / "gsm8k_replay.json").write_text(json.dumps(recording, indent=2) + "\n", encoding="utf-8")


def show_attribution(labels, scores, estimator):
    """Plot signed scores with the threshold used by the tutorial."""
    import matplotlib.pyplot as plt

    navy, teal, orange = "#152D46", "#087B72", "#BD4B22"
    fig, ax = plt.subplots(figsize=(9, 3.3), dpi=120)
    fig.subplots_adjust(left=0.21, right=0.84, top=0.74, bottom=0.15)
    fig.text(0.02, 0.89, "Which segments help?", fontsize=17, weight="bold", color=navy)
    method = "Leave-one-out" if estimator == "LeaveOneOut" else estimator
    fig.text(
        0.02, 0.79, f"{method} attribution  ·  Keep positive scores, remove the rest", color="#46617B", fontsize=10
    )
    scale = max(max(map(abs, scores)), 0.01)
    ax.set_xlim(min(min(scores) - 0.24 * scale, -0.25 * scale), max(max(scores) + 0.24 * scale, 0.3 * scale))
    ax.axvline(0, color="#9CAEBE", lw=1)
    for i, score in enumerate(scores):
        color = teal if score > 0 else orange
        ax.barh(i, score, height=0.45, color=color)
        if score == 0:
            ax.scatter(0, i, s=40, color=color)
        ax.annotate(
            f"{score:+.2f}",
            (score, i),
            xytext=(7 if score >= 0 else -7, 0),
            textcoords="offset points",
            va="center",
            ha="right" if score < 0 else "left",
            color=color,
            weight="bold",
            fontsize=10,
        )
        ax.text(
            1.03,
            i,
            "KEEP" if score > 0 else "REMOVE",
            transform=ax.get_yaxis_transform(),
            va="center",
            color=color,
            weight="bold",
            fontsize=9,
        )
    ax.set_yticks(range(len(labels)), labels, color=navy, fontsize=11)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_xticks([0], ["0"], color="#46617B")
    ax.tick_params(length=0, pad=10)
    ax.spines[:].set_visible(False)
    plt.show()
    plt.close(fig)


def compare_runs(before, after, size_before, size_after):
    """Show prompt length and per-question correctness on the same rows."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    navy, teal = "#152D46", "#087B72"
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 2.9), dpi=120, gridspec_kw={"width_ratios": [1.1, 1]})
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.22, top=0.68, wspace=0.23)
    fig.text(0.02, 0.86, "Before and after pruning", color=navy, fontsize=17, weight="bold")
    for ax, title in [(left, "Template characters"), (right, "Exact match by question")]:
        ax.set_title(title, loc="left", fontsize=11, color=navy, weight="bold", pad=10)
        ax.spines[:].set_visible(False)
        ax.set_ylim(1.5, -0.5)
        ax.tick_params(length=0, pad=8)
    left.set_xlim(0, max(size_before, size_after) * 1.24)
    left.set_xticks([])
    left.set_yticks([0, 1], ["Original", "Compressed"], color=navy)
    left.barh([0, 1], [size_before, size_after], height=0.42, color=["#577692", teal])
    for y, width in enumerate([size_before, size_after]):
        left.annotate(str(width), (width, y), xytext=(5, 0), textcoords="offset points", va="center", color=navy)
    ids = before.config.question_ids
    right.set_xlim(-0.5, len(ids) + 1.0)
    right.set_xticks(range(len(ids)), [f"Q{i + 1}" for i in range(len(ids))], color="#46617B", fontsize=9)
    right.set_yticks([])
    for y, run in enumerate([before, after]):
        for x, idx in enumerate(ids):
            ok = run.correctness[idx]
            right.add_patch(
                FancyBboxPatch(
                    (x - 0.39, y - 0.29),
                    0.78,
                    0.58,
                    boxstyle="round,pad=0.02,rounding_size=0.09",
                    facecolor="#DBF2EC" if ok else "#FCE7DD",
                    edgecolor="none",
                )
            )
            right.text(
                x,
                y,
                "✓" if ok else "×",
                ha="center",
                va="center",
                fontsize=15,
                weight="bold",
                color=teal if ok else "#A8411D",
            )
        right.text(len(ids) - 0.28, y, f"{run.accuracy:.0%}", color=navy, weight="bold", va="center", fontsize=11)
    plt.show()
    plt.close(fig)
