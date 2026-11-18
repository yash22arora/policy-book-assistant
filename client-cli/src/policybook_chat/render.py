"""Pure formatting helpers (no I/O), so they're easy to test."""

from __future__ import annotations

import json
from pathlib import Path

from rich.markup import escape

BANNER = """\
██████╗  ██████╗ ██╗     ██╗ ██████╗██╗   ██╗    ██████╗  ██████╗  ██████╗ ██╗  ██╗
██╔══██╗██╔═══██╗██║     ██║██╔════╝╚██╗ ██╔╝    ██╔══██╗██╔═══██╗██╔═══██╗██║ ██╔╝
██████╔╝██║   ██║██║     ██║██║      ╚████╔╝     ██████╔╝██║   ██║██║   ██║█████╔╝
██╔═══╝ ██║   ██║██║     ██║██║       ╚██╔╝      ██╔══██╗██║   ██║██║   ██║██╔═██╗
██║     ╚██████╔╝███████╗██║╚██████╗   ██║       ██████╔╝╚██████╔╝╚██████╔╝██║  ██╗
╚═╝      ╚═════╝ ╚══════╝╚═╝ ╚═════╝   ╚═╝       ╚═════╝  ╚═════╝  ╚═════╝ ╚═╝  ╚═╝"""
BANNER_WIDTH = max(len(line) for line in BANNER.splitlines())
COMPACT_BANNER = "▌ POLICY BOOK"

BADGES = {
    "answered": ("ANSWERED", "black on #7fd88f"),
    "not_in_corpus": ("NOT IN THE POLICY BOOK", "black on #e5c07b"),
    "not_permitted": ("NOT PERMITTED", "white on #d0555b"),
}

ROLES = ("public", "ops", "legal")
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

HELP = (
    "[b]Ask anything[/b] about the policy book and press Enter.\n"
    "[b]/role[/b] public|ops|legal   who is asking (decides what they may see)\n"
    "[b]/date[/b] YYYY-MM-DD         the question's as-of date ([b]/date off[/b] to clear)\n"
    "[b]/clear[/b]   [b]/help[/b]   [b]/quit[/b]"
)


def banner_for(width: int) -> str:
    return BANNER if width >= BANNER_WIDTH + 4 else COMPACT_BANNER


def badge(status: str) -> str:
    label, style = BADGES.get(status, (status.upper(), "black on white"))
    return f"[{style}] {label} [/]"


def load_titles(manifest: Path | None) -> dict[str, str]:
    """doc_id -> title from a corpus manifest, so citations show a readable name. Empty if not found."""
    if not manifest or not manifest.is_file():
        return {}
    titles = {}
    for line in manifest.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            titles[row["doc_id"]] = row.get("title", row["doc_id"])
    return titles


def citations_markup(citations: list[dict], titles: dict[str, str]) -> str:
    if not citations:
        return ""
    lines = ["[dim]Sources[/dim]"]
    for i, c in enumerate(citations, start=1):
        title = escape(titles.get(c["doc_id"], c["doc_id"]))
        section = escape(c["section"].split("#", 1)[-1])
        lines.append(f"[b]\\[{i}][/b] {title} [dim]· {section}[/dim]")
        lines.append(f"    [italic]“{escape(c['quote'].strip())}”[/italic]")
    return "\n".join(lines)


def reveal_steps(text: str, words_per_tick: int = 2) -> list[str]:
    """Prefixes of `text`, a couple of words at a time: the progressive reveal is display only (the
    service has already returned the full, checked answer)."""
    words = text.split(" ")
    return [" ".join(words[: i + words_per_tick]) for i in range(0, len(words), words_per_tick)] or [""]
