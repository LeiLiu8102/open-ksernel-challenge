#!/usr/bin/env python3
"""Read a bounded, current workflow brief without loading historical logs.

    python3 tools/workflow_context.py
    python3 tools/workflow_context.py muse_bf16_proj
    python3 tools/workflow_context.py muse_bf16_proj --entry H27
    python3 tools/workflow_context.py muse_bf16_proj --learning 'shared-memory'

This command is local and read-only. Historical sections are returned only on
request; experiment interpretation and direction selection remain the agent's job.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import sys


REPO = Path(__file__).resolve().parents[1]
PROBLEMS = (
    "muse_bf16_proj",
    "muse_attention_decode",
    "muse_moe_w4a16",
    "muse_decode_layer",
    "muse_prefill_layer",
)
DEFAULT_LIMIT = 18000


@dataclass(frozen=True)
class Section:
    title: str
    text: str
    line: int


def sections(text):
    """Split level-two Markdown sections, ignoring headings inside fences."""
    lines = text.splitlines(keepends=True)
    starts = []
    fence = None
    for index, line in enumerate(lines):
        fenced = re.match(r"^\s{0,3}(`{3,}|~{3,})", line)
        if fenced:
            marker = fenced.group(1)
            if fence is None:
                fence = marker
            elif marker[0] == fence[0] and len(marker) >= len(fence):
                fence = None
            continue
        match = re.match(r"^##\s+(.+?)\s*#*\s*$", line) if fence is None else None
        if match:
            starts.append((index, match.group(1)))
    return [
        Section(title, "".join(lines[start:end]).rstrip(), start + 1)
        for (start, title), end in zip(
            starts, [item[0] for item in starts[1:]] + [len(lines)]
        )
    ]


def read_source(root, relative, *, optional=False):
    """Read a declared repository source, rejecting paths escaping the root."""
    root = Path(root).resolve()
    declared = root / relative
    resolved = declared.resolve()
    try:
        resolved.relative_to(root)
    except ValueError:
        raise ValueError(f"source escaped repository: {relative}") from None
    if not resolved.exists() and optional:
        return None
    if not resolved.is_file():
        raise ValueError(f"missing or non-file source: {relative}")
    return resolved.read_text(encoding="utf-8")


def _backlog(text):
    return next((s for s in sections(text) if re.match(r"Backlog\b", s.title, re.I)), None)


def _entries(text):
    return [s for s in sections(text) if re.match(r"[HES]\d+\b", s.title)]


def _relevant_learning(section, problem):
    if problem is None:
        return True
    tags = re.match(r"\[([^]]+)\]", section.title)
    if not tags:
        return False
    return bool({problem, "all", "workflow"} & {t.strip() for t in tags.group(1).split(",")})


def _status(root, problem, sources):
    relative = "docs/STATUS.md"
    text = read_source(root, relative, optional=True)
    if text is None:
        relative = "AGENTS.md"
        text = read_source(root, relative)
    sources.append(relative)
    rows, active = [], False
    for line in text.splitlines():
        if re.match(r"^\s*\|\s*problem\s*\|", line, re.I):
            active = True
            rows.append(line)
        elif active and line.lstrip().startswith("|"):
            if problem is None or "---" in line or problem in line:
                rows.append(line)
        elif active:
            break
    preamble = text.split("\n##", 1)[0].strip()[:1200] + "\n\n" if relative == "docs/STATUS.md" else ""
    return f"Current status — {relative}\n" + preamble + ("\n".join(rows) if rows else "No problem status table found; inspect this source.")


def _bounded(text, limit, sources):
    if limit < 256:
        raise ValueError("--limit must be at least 256 characters")
    if len(text) <= limit:
        return text
    suffix = ("\n\n[Truncated at --limit; retrieve one --entry or --learning, or raise --limit. "
              "Sources: " + ", ".join(dict.fromkeys(sources)) + "]")
    if len(suffix) >= limit:
        suffix = "\n\n[Truncated; raise --limit or retrieve a single --entry/--learning. Sources are named above.]"
    return text[:limit - len(suffix)].rstrip() + suffix


def build_context(root=REPO, problem=None, *, entry=None, learning=None, limit=DEFAULT_LIMIT):
    """Build the CLI's output; accepts a fixture root for hermetic tests."""
    if problem is not None and problem not in PROBLEMS:
        raise ValueError(f"unknown problem: {problem}; choose from {', '.join(PROBLEMS)}")
    if entry and not problem:
        raise ValueError("--entry requires a problem")
    if entry and not re.fullmatch(r"[HES]\d+", entry):
        raise ValueError("--entry must be an exact H/E/S identifier, e.g. H24")
    if entry and learning:
        raise ValueError("use one of --entry or --learning")
    if learning is not None and not learning.strip():
        raise ValueError("--learning must be a nonempty title or keyword")

    sources, parts = [], []
    if entry:
        relative = f"{problem}/EXPERIMENTS.md"
        sources.append(relative)
        found = [s for s in _entries(read_source(root, relative))
                 if re.match(rf"{re.escape(entry)}\b", s.title)]
        if len(found) != 1:
            raise ValueError(f"expected one {entry} section in {relative}; found {len(found)}")
        parts.append(f"Source: {relative}:{found[0].line}\n\n{found[0].text}")
    elif learning:
        sources.append("LEARNINGS.md")
        candidates = [s for s in sections(read_source(root, "LEARNINGS.md"))
                      if _relevant_learning(s, problem)]
        query = learning.casefold()
        exact = [s for s in candidates if s.title.casefold() == query]
        found = exact or [s for s in candidates if query in s.title.casefold() or query in s.text.casefold()]
        if not found:
            raise ValueError(f"no relevant learning matches {learning!r}")
        parts.extend(f"Source: LEARNINGS.md:{s.line}\n\n{s.text}" for s in found)
    else:
        parts.append("Local workflow brief. Status is dated; Backlog is the owner's working list. Historical entries below are an index only.")
        parts.append(_status(root, problem, sources))
        for name in (problem,) if problem else PROBLEMS:
            relative = f"{name}/EXPERIMENTS.md"
            sources.append(relative)
            text = read_source(root, relative)
            backlog = _backlog(text)
            parts.append(f"Problem: {name}\nSource: {relative}" + (f":{backlog.line}" if backlog else ""))
            if backlog is None:
                parts.append("No current Backlog section found. Inspect the source before planning.")
            elif problem:
                parts.append(backlog.text)
            else:
                # An overview shows only the current state paragraph; closed
                # historical experiments and the long backlog stay on demand.
                paragraphs = re.split(r"\n\s*\n", backlog.text, maxsplit=2)
                summary = paragraphs[1] if len(paragraphs) > 1 else "No state paragraph found."
                parts.append(summary[:1400] + (" [State paragraph shortened; select this problem.]" if len(summary) > 1400 else ""))
            recent = _entries(text)[-(6 if problem else 3):]
            parts.append("Last entries in log order (retrieve with --entry):\n" +
                         "\n".join(f"- {s.title} ({relative}:{s.line})" for s in reversed(recent)))
        if problem:
            sources.append("LEARNINGS.md")
            relevant = [s for s in sections(read_source(root, "LEARNINGS.md"))
                        if _relevant_learning(s, problem)]
            parts.append("Relevant learning index (retrieve with --learning):\n" +
                         "\n".join(f"- {s.title} (LEARNINGS.md:{s.line})" for s in relevant))
        parts.append("Read the selected problem's TASK.md and AGENTS.md before kernel work. "
                     "Retrieve evidence by ID/title; full historical logs are not required startup context.")
    return _bounded("\n\n".join(parts) + "\n", limit, sources)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("problem", nargs="?", choices=PROBLEMS)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--entry", help="return one exact experiment section, e.g. H27 (requires problem)")
    group.add_argument("--learning", help="retrieve relevant learning sections by title or keyword")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="maximum output characters (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        output = build_context(REPO, args.problem, entry=args.entry, learning=args.learning, limit=args.limit)
    except (ValueError, OSError, UnicodeError) as exc:
        parser.exit(2, f"context error: {exc}\n")
    sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
