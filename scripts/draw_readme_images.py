"""
Draw the README images from real searches, in a light and a dark version.

    python -m scripts.draw_readme_images

The banner shows sample_repo's files as tiny code maps and highlights what search found.
The terminal image holds the exact output of the command printed at its top.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
from html import escape
from pathlib import Path

from src.week2_standard_rag.embedder import LocalEmbedder
from src.week4_hybrid_github.github_loader import load_documents_from_local
from src.week4_hybrid_github.hybrid_retriever import HybridRetriever

OUT = Path("docs/assets")
QUESTION = "wait longer after each failed attempt"
COMMAND = ["-m", "src.week4_hybrid_github.app", "--local-dir", "src",
           "-q", "turn camelCase names into words", "--top-k", "2"]
THEMES = {
    "light": {"ink": "#1f2328", "muted": "#59636e", "code": "#c4cad1", "panel": "#f6f8fa",
              "edge": "#d1d9e0", "mark": "#ffd84d", "on_mark": "#4d3800"},
    "dark": {"ink": "#f0f6fc", "muted": "#9198a1", "code": "#4a525c", "panel": "#151b23",
             "edge": "#3d444d", "mark": "#f2c230", "on_mark": "#332500"},
}
SANS = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,'SF Mono',Menlo,Consolas,'Liberation Mono',monospace"


def text(x: float, y: float, content: str, size: int, fill: str, **more: str) -> str:
    extra = "".join(f' {name.replace("_", "-")}="{value}"' for name, value in more.items())
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}"{extra}>{escape(content)}</text>'


def svg(width: int, height: int, title: str, parts: list[str]) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
            f'width="{width}" height="{height}" role="img" font-family="{escape(SANS)}">'
            f"<title>{escape(title)}</title>" + "\n".join(parts) + "</svg>\n")


def code_map(path: Path, hits: list[dict], x: int, y: int, colors: dict) -> list[str]:
    """One file, a stroke per word, with the lines search found highlighted."""
    step, char, width = 2.7, 1.9, 236
    lines = path.read_text(encoding="utf-8").splitlines()
    height = len(lines) * step + 20
    parts = [
        text(x, y - 12, path.name, 17, colors["muted"], font_family=escape(MONO)),
        f'<rect x="{x}" y="{y}" width="{width}" height="{height:.1f}" rx="8" '
        f'fill="{colors["panel"]}" stroke="{colors["edge"]}"/>',
    ]
    plain, marked = [], []
    for number, line in enumerate(lines, start=1):
        found = any(hit["start_line"] <= number <= hit["end_line"] for hit in hits)
        for word in re.finditer(r"\S+", line):
            left, right = (min(x + 12 + i * char, x + width - 12) for i in word.span())
            stroke = f"M{left:.1f} {y + 10 + (number - 0.5) * step:.1f}H{right - 0.6:.1f}"
            (marked if found else plain).append(stroke)
    for hit in hits:
        top = y + 10 + (hit["start_line"] - 1) * step
        tall = (hit["end_line"] - hit["start_line"] + 1) * step
        middle = top + tall / 2
        parts += [
            f'<rect x="{x + 1}" y="{top:.1f}" width="{width - 2}" height="{tall - 0.8:.1f}" '
            f'fill="{colors["mark"]}"/>',
            f'<circle cx="{x + width}" cy="{middle:.1f}" r="13" fill="{colors["mark"]}"/>',
            text(x + width, round(middle + 5.5, 1), str(hit["rank"]), 16, colors["on_mark"],
                 text_anchor="middle", font_weight="700"),
        ]
    for strokes, color in ((plain, colors["code"]), (marked, colors["on_mark"])):
        parts.append(f'<path d="{"".join(strokes)}" stroke="{color}" stroke-width="1.5"/>')
    return parts


def banner(hits: list[dict], colors: dict) -> str:
    parts = [
        text(40, 62, "Agentic Code Retrieval System", 24, colors["muted"], font_weight="600"),
        text(40, 144, "“Wait longer after", 54, colors["ink"], font_weight="700"),
        text(40, 208, "each failed attempt”", 54, colors["ink"], font_weight="700"),
    ]
    for hit in hits:
        y = 296 + (hit["rank"] - 1) * 56
        parts += [
            f'<circle cx="54" cy="{y - 6}" r="14" fill="{colors["mark"]}"/>',
            text(54, y, str(hit["rank"]), 17, colors["on_mark"], text_anchor="middle",
                 font_weight="700"),
            text(84, y, hit["scope_path"], 21, colors["ink"], font_family=escape(MONO)),
            text(420, y, hit["line_reference"], 17, colors["muted"], font_family=escape(MONO)),
        ]
    for name, x in (("utils.py", 700), ("connection.py", 984)):
        mine = [hit for hit in hits if hit["line_reference"].startswith(name)]
        parts += code_map(Path("sample_repo") / name, mine, x, 52, colors)
    return svg(1280, 470, f'Search results for "{QUESTION}"', parts)


def terminal(command: str, output: str, colors: dict) -> str:
    lines = [f"$ {command}", *output.rstrip().splitlines()]
    height = len(lines) * 21 + 44
    parts = [f'<rect x="1" y="1" width="998" height="{height - 2}" rx="10" '
             f'fill="{colors["panel"]}" stroke="{colors["edge"]}"/>',
             f'<g font-family="{escape(MONO)}">']
    for i, line in enumerate(lines):
        title = i == 0 or re.match(r"\s+\[\d+\]", line)
        color = colors["ink"] if title or line.startswith("      ") else colors["muted"]
        # SVG drops repeated spaces, but keeps non-breaking ones.
        parts.append(text(24, 36 + i * 21, line.replace(" ", "\u00a0"), 14, color,
                          font_weight="700" if title else "400"))
    return svg(1000, height, f"Output of {command}", [*parts, "</g>"])


def main() -> None:
    retriever = HybridRetriever(load_documents_from_local(Path("sample_repo")),
                                embedder=LocalEmbedder())
    hits = retriever.retrieve_with_references(QUESTION, top_k=3)
    for hit in hits:
        start, end = hit["line_reference"].rsplit(":", 1)[1].split("-")
        hit["start_line"], hit["end_line"] = int(start), int(end)

    no_key = {**os.environ, "OPENAI_API_KEY": ""}  # Always the free local model
    done = subprocess.run([sys.executable, "-W", "ignore", *COMMAND], capture_output=True,
                          text=True, check=True, env=no_key)
    command = shlex.join(["python", *COMMAND])

    OUT.mkdir(parents=True, exist_ok=True)
    for theme, colors in THEMES.items():
        (OUT / f"hero-{theme}.svg").write_text(banner(hits, colors), encoding="utf-8")
        (OUT / f"terminal-{theme}.svg").write_text(
            terminal(command, done.stdout, colors), encoding="utf-8")
    print(f"4 images saved to {OUT}")


if __name__ == "__main__":
    main()
