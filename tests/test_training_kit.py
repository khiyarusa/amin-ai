from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_persona_dataset_is_valid() -> None:
    path = ROOT / "data/curated/amin_persona_fa.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) >= 25
    for row in rows:
        messages = row["messages"]
        assert [m["role"] for m in messages] == ["user", "assistant"]
        assert all(m["content"].strip() for m in messages)
        assert row["meta"]["license"] == "project-owned"


def test_persona_does_not_exactly_repeat_eval() -> None:
    import sys

    sys.path.insert(0, str(ROOT))
    from training.scripts.prepare_sft import load_eval_prompts, normalize

    persona = [
        json.loads(line)
        for line in (ROOT / "data/curated/amin_persona_fa.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    eval_prompts, _ = load_eval_prompts(ROOT / "eval/persian_eval.jsonl")
    eval_set = set(eval_prompts)
    for row in persona:
        assert normalize(row["messages"][0]["content"]) not in eval_set


def test_colab_notebook_is_valid_and_safe() -> None:
    path = ROOT / "training/notebooks/amin_qlora_colab.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert len(notebook["cells"]) >= 15
    text = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    assert "T4 GPU" in text
    assert "drive.mount" in text
    assert "train_qlora.py" in text
    assert "export_gguf.sh" in text
    # Never embed credentials or ask the user to paste them into the notebook.
    assert not re.search(r"(sk-[A-Za-z0-9]{10,}|hf_[A-Za-z0-9]{10,})", text)
    assert "password" not in text.lower()


def test_training_requirements_do_not_pin_torch() -> None:
    text = (ROOT / "training/requirements-colab.txt").read_text(encoding="utf-8")
    lines = [line.strip().lower() for line in text.splitlines() if line.strip() and not line.startswith("#")]
    assert not any(line.startswith("torch") for line in lines)
    assert "bitsandbytes" in text
    assert "peft" in text


def test_training_scripts_compile() -> None:
    import py_compile

    for relative in (
        "training/scripts/fetch_public_fa.py",
        "training/scripts/prepare_sft.py",
        "training/scripts/train_qlora.py",
        "training/scripts/merge_adapter.py",
    ):
        py_compile.compile(str(ROOT / relative), doraise=True)


def test_training_readme_does_not_claim_a_run() -> None:
    text = (ROOT / "training/README.md").read_text(encoding="utf-8")
    assert "no training has been run" in text.lower()
    assert "QLoRA" in text
    assert "Apache-2.0" in text
