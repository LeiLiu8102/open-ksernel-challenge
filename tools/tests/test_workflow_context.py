"""Hermetic navigation checks; no H100, CUDA imports, or judge access."""

import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from tools import workflow_context as context


class WorkflowContextTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.problem = context.PROBLEMS[0]
        self.write("AGENTS.md", "# Rules\n\n| Problem | Judge best |\n|---|---|\n" +
                   "\n".join(f"| {p} | old-status |" for p in context.PROBLEMS) + "\n")
        for problem in context.PROBLEMS:
            self.write(f"{problem}/EXPERIMENTS.md", f"# Log\n\nOBSOLETE five-check policy\n\n"
                       f"## Backlog (current)\n\nCurrent state for {problem}.\n\n"
                       "- Open: investigate useful uncertainty.\n- Closed: old topology.\n\n"
                       "## H01 — Old experiment\n\nHistorical body never loaded by default.\n\n"
                       "## E01 — Official check\n\nJudge history.\n\n"
                       "## H10 — Production gate\n\n- Result: failed at 10 us.\n\n"
                       "## H11 — New proposal\n\n- Result: pending.\n")
        self.write("LEARNINGS.md", "# Learnings\n\nOld general intro.\n\n"
                   f"## [{self.problem}] 2026-10-25 — Shared-memory cost\n\n"
                   "Exact evidence H10: barriers cost 10 us.\n\n"
                   "## [muse_attention_decode] 2026-10-25 — Attention only\n\n"
                   "Unrelated sensitive detail.\n\n"
                   "## [all, workflow] 2026-10-25 — Isolation\n\nKeep GPU lock alive.\n")

    def write(self, relative, text):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")

    def test_overview_uses_only_current_paragraphs_and_heading_index(self):
        result = context.build_context(self.root)
        for problem in context.PROBLEMS:
            self.assertIn(f"Current state for {problem}.", result)
        self.assertNotIn("OBSOLETE", result)
        self.assertNotIn("Historical body", result)
        self.assertNotIn("Open: investigate", result)
        self.assertIn("H11 — New proposal", result)
        self.assertNotIn("Exact evidence", result)

    def test_selected_problem_has_backlog_and_relevant_learning_titles(self):
        result = context.build_context(self.root, self.problem)
        self.assertIn("Open: investigate", result)
        self.assertIn("Shared-memory cost", result)
        self.assertIn("Isolation", result)
        self.assertNotIn("Attention only", result)
        self.assertNotIn("Exact evidence", result)
        self.assertNotIn("Current state for muse_attention_decode", result)

    def test_exact_entry_does_not_match_prefix_or_neighbor(self):
        result = context.build_context(self.root, self.problem, entry="H10")
        self.assertIn("Result: failed at 10 us", result)
        self.assertNotIn("H01", result)
        self.assertNotIn("H11", result)
        self.assertNotIn("Current state", result)
        with self.assertRaisesRegex(ValueError, "found 0"):
            context.build_context(self.root, self.problem, entry="H1")

    def test_duplicate_entry_fails_instead_of_silently_picking_one(self):
        path = self.root / self.problem / "EXPERIMENTS.md"
        path.write_text(path.read_text() + "\n## H10 — Duplicate\n\nWrong.\n")
        with self.assertRaisesRegex(ValueError, "found 2"):
            context.build_context(self.root, self.problem, entry="H10")

    def test_learning_keyword_retrieves_full_evidence(self):
        result = context.build_context(self.root, self.problem, learning="shared-memory")
        self.assertIn("Exact evidence H10", result)
        self.assertNotIn("Keep GPU lock", result)
        self.assertNotIn("Unrelated sensitive detail", result)
        with self.assertRaisesRegex(ValueError, "no relevant learning"):
            context.build_context(self.root, self.problem, learning="Attention only")

    def test_exact_learning_title_preferred(self):
        title = f"[{self.problem}] 2026-10-25 — Shared-memory cost"
        result = context.build_context(self.root, self.problem, learning=title)
        self.assertEqual(result.count("Source: LEARNINGS.md:"), 1)

    def test_status_prefers_new_status_document(self):
        self.write("docs/STATUS.md", "# Current\n\n| Problem | Judge best |\n|---|---|\n"
                   f"| {self.problem} | new-status |\n")
        result = context.build_context(self.root, self.problem)
        self.assertIn("docs/STATUS.md", result)
        self.assertIn("new-status", result)
        self.assertNotIn("old-status", result)

    def test_limit_is_hard_bound_and_explains_retrieval(self):
        result = context.build_context(self.root, self.problem, limit=400)
        self.assertLessEqual(len(result), 400)
        self.assertIn("Truncated", result)
        self.assertIn("--entry", result)
        self.assertIn("EXPERIMENTS.md", result)
        with self.assertRaisesRegex(ValueError, "at least 256"):
            context.build_context(self.root, limit=12)

    def test_unknown_problem_and_invalid_lookup_are_rejected(self):
        for kwargs in ({"problem": "../escape"}, {"entry": "H10"},
                       {"problem": self.problem, "entry": "H10/../../AGENTS.md"},
                       {"problem": self.problem, "learning": "  "},
                       {"problem": self.problem, "entry": "H10", "learning": "cost"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                context.build_context(self.root, **kwargs)

    def test_symlink_escape_is_rejected(self):
        with tempfile.TemporaryDirectory() as outside:
            source = self.root / self.problem / "EXPERIMENTS.md"
            source.unlink()
            other = Path(outside) / "log.md"
            other.write_text("Secret")
            source.symlink_to(other)
            with self.assertRaisesRegex(ValueError, "escaped repository"):
                context.build_context(self.root, self.problem)

    def test_fenced_headings_are_not_sections_and_text_is_preserved(self):
        text = "intro\n\n## H01 — Real\n\n```markdown\n## H02 — Fake\n```\n\nbody\n\n## H03 — Next\nend\n"
        found = context.sections(text)
        self.assertEqual([s.title for s in found], ["H01 — Real", "H03 — Next"])
        self.assertIn("## H02 — Fake", found[0].text)
        self.assertEqual(found[0].line, 3)

    def test_cli_errors_are_concise_and_do_not_show_traceback(self):
        output = io.StringIO()
        with mock.patch.object(context, "REPO", self.root), contextlib.redirect_stderr(output):
            with self.assertRaises(SystemExit) as raised:
                context.main([self.problem, "--entry", "H99"])
        self.assertEqual(raised.exception.code, 2)
        self.assertIn("context error", output.getvalue())
        self.assertNotIn("Traceback", output.getvalue())

    def test_missing_backlog_does_not_fall_back_to_historical_intro(self):
        self.write(f"{self.problem}/EXPERIMENTS.md", "# Obsolete instructions\n\n## H01 — Old\nhistory\n")
        result = context.build_context(self.root, self.problem)
        self.assertIn("No current Backlog", result)
        self.assertNotIn("Obsolete instructions", result)


if __name__ == "__main__":
    unittest.main()
