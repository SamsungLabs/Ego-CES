"""Loaders for shared Ego-CES baseline prompts."""
from __future__ import annotations

from pathlib import Path

_PROMPTS_DIR = Path(__file__).resolve().parent


def _parse_sections(path: Path) -> dict[str, str]:
    """Parse ``[SECTION]`` blocks from a prompt text file."""
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]") and len(stripped) > 2:
            current = stripped[1:-1].strip()
            sections[current] = []
        elif current is not None:
            sections[current].append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def load_vlm_prompts(path: Path | None = None) -> tuple[str, str]:
    """Return ``(system_instruction, user_template)`` from ``vlm_shared.txt``."""
    secs = _parse_sections(path or (_PROMPTS_DIR / "vlm_shared.txt"))
    return secs["SYSTEM"], secs["USER"]


def load_embedding_prompts(path: Path | None = None) -> tuple[str, str]:
    """Return ``(conditioned_template, unconditioned_prompt)`` from ``embedding_shared.txt``."""
    secs = _parse_sections(path or (_PROMPTS_DIR / "embedding_shared.txt"))
    return secs["CONDITIONED"], secs["UNCONDITIONED"]
