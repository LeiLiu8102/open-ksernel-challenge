import contextlib
import datetime
import hashlib
import io
import json
import os
import subprocess
import tempfile
import time
import types
import unittest
from unittest import mock

from tools import okc_archive, okc_submit


PROBLEM = "muse_bf16_proj"


class SubmitWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.repo = os.path.realpath(self.tempdir.name)
        self.pdir = os.path.join(self.repo, PROBLEM)
        self.common_dir = os.path.join(self.repo, "git-common")
        os.makedirs(os.path.join(self.pdir, "dev", "versions"))
        os.makedirs(self.common_dir)
        self.source = os.path.join(self.pdir, "submission.py")
        self.code = f"# okc: problem={PROBLEM}\n\ndef custom_kernel():\n    pass\n".encode()
        with open(self.source, "wb") as out:
            out.write(self.code)
        self.experiments = os.path.join(self.pdir, "EXPERIMENTS.md")
        self.repo_patch = mock.patch.object(okc_submit, "REPO", self.repo)
        self.repo_patch.start()
        self.addCleanup(self.repo_patch.stop)

    def write_experiments(self, text):
        with open(self.experiments, "w", encoding="utf-8") as out:
            out.write(text)

    @staticmethod
    def args(entry="E01", file="submission.py", mode="check"):
        return types.SimpleNamespace(
            problem=PROBLEM,
            mode=mode,
            entry=entry,
            file=file,
            force=False,
        )

    @staticmethod
    def successful_git_result():
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    @staticmethod
    def git_commit_sequence(commit_returncode=0):
        return [
            types.SimpleNamespace(returncode=0, stdout="", stderr=""),  # add
            types.SimpleNamespace(returncode=1, stdout="", stderr=""),  # staged diff exists
            types.SimpleNamespace(
                returncode=commit_returncode,
                stdout="",
                stderr="commit failed" if commit_returncode else "",
            ),
        ]

    def test_snapshot_rejects_symlink_without_touching_target(self):
        victim = os.path.join(self.repo, "victim.py")
        with open(victim, "wb") as out:
            out.write(b"do not change\n")
        snapshot = os.path.join(self.pdir, "dev", "versions", "E01.py")
        os.symlink(victim, snapshot)

        with self.assertRaises(SystemExit):
            okc_submit._publish_snapshot(self.pdir, "E01", self.code)

        with open(victim, "rb") as src:
            self.assertEqual(src.read(), b"do not change\n")
        self.assertTrue(os.path.islink(snapshot))

    def test_identical_snapshot_is_not_rewritten(self):
        snapshot = os.path.join(self.pdir, "dev", "versions", "E01.py")
        with open(snapshot, "wb") as out:
            out.write(self.code)
        old_ns = 1_600_000_000_123_456_789
        os.utime(snapshot, ns=(old_ns, old_ns))
        before = os.stat(snapshot)

        okc_submit._publish_snapshot(self.pdir, "E01", self.code)

        after = os.stat(snapshot)
        self.assertEqual(after.st_ino, before.st_ino)
        self.assertEqual(after.st_mtime_ns, before.st_mtime_ns)

    def test_snapshot_publish_failure_leaves_no_partial_final_file(self):
        snapshot = os.path.join(self.pdir, "dev", "versions", "E01.py")

        with mock.patch.object(okc_submit.os, "link", side_effect=OSError("injected publish failure")):
            with self.assertRaises(OSError):
                okc_submit._publish_snapshot(self.pdir, "E01", self.code)

        self.assertFalse(os.path.lexists(snapshot))
        self.assertEqual(os.listdir(os.path.dirname(snapshot)), [])

    def test_concurrent_snapshot_publish_never_replaces_the_winner(self):
        snapshot = os.path.join(self.pdir, "dev", "versions", "E01.py")
        competing = b"# okc: problem=muse_bf16_proj\n# competing writer\n"

        def publish_competing_file(_source, destination):
            with open(destination, "wb") as out:
                out.write(competing)
            raise FileExistsError(destination)

        with mock.patch.object(okc_submit.os, "link", side_effect=publish_competing_file):
            with self.assertRaises(SystemExit):
                okc_submit._publish_snapshot(self.pdir, "E01", self.code)

        with open(snapshot, "rb") as src:
            self.assertEqual(src.read(), competing)

    def test_pending_marker_must_belong_to_requested_entry(self):
        self.write_experiments(
            "## E01 — finalized\n\n"
            "- Result: 1.10x.\n\n"
            "## E02 — pending work\n\n"
            "- Result: pending.\n"
        )

        with self.assertRaises(SystemExit):
            okc_submit._validate_source(self.args(entry="E01"))

    def test_source_must_stay_inside_problem_directory(self):
        outside = os.path.join(self.repo, "outside.py")
        with open(outside, "wb") as out:
            out.write(self.code)
        self.write_experiments("## E01 — pending work\n\n- Result: pending.\n")

        with self.assertRaises(SystemExit):
            okc_submit._validate_source(self.args(file="../outside.py"))

    def test_both_canceled_spellings_are_terminal_for_in_flight_budget(self):
        self.write_experiments(
            "## ECancelUS — pending work\n\n- Result: pending.\n\n"
            "## ECancelUK — pending work\n\n- Result: pending.\n"
        )
        cases = (("canceled", "ECancelUS"), ("cancelled", "ECancelUK"))

        for spelling, entry in cases:
            with self.subTest(status=spelling):
                calls = []

                def fake_okc_json(args, cwd=None):
                    calls.append((list(args), cwd))
                    if list(args) == ["jobs"]:
                        return [{
                            "problem": PROBLEM,
                            "job_id": f"old-{spelling}",
                            "status": spelling,
                            "submitted_at": time.time() - 3 * 86400,
                        }]
                    return {"job_id": f"new-{spelling}"}

                with mock.patch.object(okc_submit, "okc_json", side_effect=fake_okc_json), \
                     mock.patch.object(
                         okc_submit,
                         "_git_retry",
                         side_effect=self.git_commit_sequence(),
                     ), contextlib.redirect_stdout(io.StringIO()), \
                     contextlib.redirect_stderr(io.StringIO()):
                    result = okc_submit._submit_locked(self.args(entry=entry), self.common_dir)

                self.assertEqual(result, 0)
                sends = [args for args, _ in calls if args and args[0] == "check"]
                self.assertEqual(len(sends), 1)

    def test_daily_budget_matches_judge_check_limit(self):
        self.assertEqual((okc_submit.MAX_PER_DAY, okc_submit.MAX_IN_FLIGHT), (20, 1))

    def test_daily_budget_counts_other_problems_and_force_does_not_bypass(self):
        self.write_experiments("## E01 — pending work\n\n- Result: pending.\n")
        for force in (False, True):
            with self.subTest(force=force):
                args = self.args()
                args.force = force
                jobs = [{"problem": "muse_attention_decode", "job_id": f"other-done-{i}",
                         "status": "done", "submitted_at": time.time()}
                        for i in range(okc_submit.MAX_PER_DAY)]
                with mock.patch.object(okc_submit, "okc_json", return_value=jobs) as call:
                    with self.assertRaisesRegex(SystemExit, "project budget"):
                        okc_submit._submit_locked(args, self.common_dir)
                self.assertEqual(call.call_args_list, [mock.call(["jobs"])])
                self.assertEqual(os.listdir(os.path.join(self.pdir, "dev", "versions")), [])

    def test_in_flight_budget_counts_other_problem_from_prior_day(self):
        self.write_experiments("## E01 — pending work\n\n- Result: pending.\n")
        jobs = [{"problem": "muse_moe_w4a16", "job_id": "other-live", "status": "running",
                 "submitted_at": time.time() - 3 * 86400}]
        with mock.patch.object(okc_submit, "okc_json", return_value=jobs) as call:
            with self.assertRaisesRegex(SystemExit, "other-live"):
                okc_submit._submit_locked(self.args(), self.common_dir)
        self.assertEqual(call.call_args_list, [mock.call(["jobs"])])

    def test_daily_budget_uses_pt_midnight_instead_of_utc_midnight(self):
        today = datetime.date(2026, 10, 25)
        def job(hour, minute):
            dt = datetime.datetime(2026, 10, 26, hour, minute, tzinfo=datetime.timezone.utc)
            return {"submitted_at": dt.timestamp()}
        self.assertTrue(okc_submit._submitted_today(job(6, 59), today, okc_submit.PT))
        self.assertFalse(okc_submit._submitted_today(job(7, 0), today, okc_submit.PT))

    def test_other_problem_durable_intent_blocks_new_submission(self):
        intent = okc_submit._intent_path(self.common_dir, "muse_attention_decode")
        with open(intent, "w", encoding="utf-8") as out:
            json.dump({"problem": "muse_attention_decode", "entry": "E01"}, out)
        with mock.patch.object(okc_submit, "okc_json") as call:
            with self.assertRaisesRegex(SystemExit, "unresolved project submission intent"):
                okc_submit._submit_locked(self.args(), self.common_dir)
        call.assert_not_called()
        self.assertTrue(os.path.isfile(intent))

    def test_durable_intent_prevents_duplicate_after_acceptance_fault(self):
        self.write_experiments("## E01 — pending work\n\n- Result: pending.\n")
        state = {"accepted": False, "send_calls": 0}

        def fake_okc_json(args, cwd=None):
            args = list(args)
            if args == ["jobs"]:
                if not state["accepted"]:
                    return []
                return [{
                    "problem": PROBLEM,
                    "job_id": "accepted-job",
                    "status": "queued",
                    "mode": "check",
                    "submitted_at": time.time(),
                }]
            if args and args[0] == "check":
                state["send_calls"] += 1
                state["accepted"] = True
                raise RuntimeError("connection dropped after the judge accepted the job")
            self.fail(f"unexpected okc call: {args!r}")

        with mock.patch.object(okc_submit, "okc_json", side_effect=fake_okc_json), \
             mock.patch.object(okc_submit, "_git_retry", side_effect=self.git_commit_sequence()) as git_retry, \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(RuntimeError):
                okc_submit._submit_locked(self.args(), self.common_dir)

            intents = [name for name in os.listdir(self.common_dir) if name.endswith(".intent.json")]
            self.assertEqual(len(intents), 1, "the pre-send intent must survive an ambiguous send failure")

            result = okc_submit._submit_locked(self.args(), self.common_dir)

        self.assertEqual(result, 0)
        self.assertEqual(state["send_calls"], 1)
        self.assertEqual(git_retry.call_count, 3)
        self.assertEqual(git_retry.call_args_list[-1].args[0][0], "commit")
        ledger = os.path.join(self.pdir, "judge", "SUBMITTED.md")
        with open(ledger, encoding="utf-8") as src:
            self.assertIn("accepted-job", src.read())

    def test_scored_submit_recovers_server_run_mode_without_resending(self):
        self.write_experiments("## S01 — pending work\n\n- Result: pending.\n")
        state = {"accepted": False, "send_calls": 0}

        def fake_okc_json(args, cwd=None):
            args = list(args)
            if args == ["jobs"]:
                if not state["accepted"]:
                    return []
                return [{
                    "problem": PROBLEM,
                    "job_id": "accepted-score",
                    "status": "queued",
                    "mode": "run",
                    "submitted_at": time.time(),
                }]
            if args and args[0] == "submit":
                state["send_calls"] += 1
                state["accepted"] = True
                raise RuntimeError("connection dropped after scored job acceptance")
            self.fail(f"unexpected okc call: {args!r}")

        request = self.args(entry="S01", mode="submit")
        with mock.patch.object(okc_submit, "okc_json", side_effect=fake_okc_json), \
             mock.patch.object(okc_submit, "_git_retry", side_effect=self.git_commit_sequence()) as git_retry, \
             contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(RuntimeError):
                okc_submit._submit_locked(request, self.common_dir)
            result = okc_submit._submit_locked(request, self.common_dir)

        self.assertEqual(result, 0)
        self.assertEqual(state["send_calls"], 1)
        self.assertEqual(git_retry.call_count, 3)
        self.assertEqual(git_retry.call_args_list[-1].args[0][0], "commit")

    def test_commit_failure_retains_resolved_intent(self):
        self.write_experiments("## E01 — pending work\n\n- Result: pending.\n")
        snapshot = okc_submit._publish_snapshot(self.pdir, "E01", self.code)
        intent_file = okc_submit._intent_path(self.common_dir, PROBLEM)
        intent = {
            "version": okc_submit.INTENT_VERSION,
            "problem": PROBLEM,
            "entry": "E01",
            "mode": "check",
            "worktree_root": self.repo,
            "snapshot": os.path.relpath(snapshot, self.pdir),
            "sha256": hashlib.sha256(self.code).hexdigest(),
            "created_at": time.time(),
            "known_job_ids": [],
            "job_id": "accepted-job",
            "sent_pt": "2026-10-24 12:00 PDT",
        }
        okc_submit._write_intent(intent_file, intent)

        with mock.patch.object(
                okc_submit, "_git_retry", side_effect=self.git_commit_sequence(commit_returncode=1)
             ) as git_retry, contextlib.redirect_stdout(io.StringIO()), \
             contextlib.redirect_stderr(io.StringIO()):
            result = okc_submit._finish_intent(
                self.args(), intent, self.common_dir, intent_file
            )

        self.assertEqual(result, 1)
        self.assertEqual(git_retry.call_count, 3)
        self.assertTrue(os.path.exists(intent_file))

    def test_real_git_commit_and_post_commit_recovery(self):
        self.write_experiments("# experiments\n")
        unrelated = os.path.join(self.repo, "unrelated.txt")
        with open(unrelated, "w", encoding="utf-8") as out:
            out.write("base\n")

        def git(*args):
            return subprocess.run(
                ["git", *args],
                cwd=self.repo,
                check=True,
                capture_output=True,
                text=True,
            )

        git("init", "-q")
        git("config", "user.name", "OKC workflow test")
        git("config", "user.email", "okc-workflow-test@example.invalid")
        git("add", "--", os.path.relpath(self.experiments, self.repo), "unrelated.txt")
        git("commit", "-q", "-m", "base")

        self.write_experiments("# experiments\n\n## E01 — test\n\n- Result: pending.\n")
        snapshot = okc_submit._publish_snapshot(self.pdir, "E01", self.code)
        intent = {
            "problem": PROBLEM,
            "entry": "E01",
            "mode": "check",
            "job_id": "accepted-job",
            "snapshot": os.path.relpath(snapshot, self.pdir),
            "sha256": hashlib.sha256(self.code).hexdigest(),
            "sent_pt": "2026-10-24 12:00 PDT",
        }
        ledger = okc_submit._write_ledger(self.pdir, intent)

        # A path-limited submission commit must not absorb unrelated staged work.
        with open(unrelated, "a", encoding="utf-8") as out:
            out.write("keep staged\n")
        git("add", "--", "unrelated.txt")

        self.assertTrue(okc_submit._commit_submission(
            intent, snapshot, ledger, self.pdir, self.common_dir
        ))
        self.assertEqual(git("rev-list", "--count", "HEAD").stdout.strip(), "2")
        committed = set(git("show", "--pretty=format:", "--name-only", "HEAD").stdout.splitlines())
        self.assertEqual(committed, {
            os.path.relpath(snapshot, self.repo),
            os.path.relpath(ledger, self.repo),
            os.path.relpath(self.experiments, self.repo),
        })
        self.assertEqual(
            git("diff", "--cached", "--name-only").stdout.splitlines(),
            ["unrelated.txt"],
        )

        # Simulate a crash after Git committed but before the intent was removed.
        self.assertTrue(okc_submit._commit_submission(
            intent, snapshot, ledger, self.pdir, self.common_dir
        ))
        self.assertEqual(git("rev-list", "--count", "HEAD").stdout.strip(), "2")
        self.assertEqual(
            git("diff", "--cached", "--name-only").stdout.splitlines(),
            ["unrelated.txt"],
        )

    def test_recovery_rejects_missing_mode_and_jobs_outside_acceptance_window(self):
        created = 1_700_000_000.0
        cases = {
            "missing mode": {
                "problem": PROBLEM,
                "job_id": "missing-mode",
                "status": "queued",
                "submitted_at": created + 1,
            },
            "too late": {
                "problem": PROBLEM,
                "job_id": "too-late",
                "status": "queued",
                "mode": "check",
                "submitted_at": created + okc_submit.RECOVERY_ACCEPTANCE_WINDOW_SECONDS + 1,
            },
        }

        for label, job in cases.items():
            with self.subTest(label=label):
                intent = {
                    "version": okc_submit.INTENT_VERSION,
                    "problem": PROBLEM,
                    "entry": "E01",
                    "mode": "check",
                    "worktree_root": self.repo,
                    "created_at": created,
                    "known_job_ids": [],
                }
                with mock.patch.object(okc_submit, "okc_json", return_value=[job]), \
                     self.assertRaisesRegex(SystemExit, "found 0 possible new jobs"):
                    okc_submit._recover_intent(
                        self.args(),
                        intent,
                        self.common_dir,
                        os.path.join(self.common_dir, "unresolved.intent.json"),
                    )
                self.assertNotIn("job_id", intent)

    def test_shared_intent_must_be_recovered_from_originating_worktree(self):
        intent_file = okc_submit._intent_path(self.common_dir, PROBLEM)
        okc_submit._write_intent(intent_file, {
            "version": okc_submit.INTENT_VERSION,
            "problem": PROBLEM,
            "entry": "E01",
            "mode": "check",
            "worktree_root": self.repo,
            "created_at": time.time(),
            "known_job_ids": [],
        })
        other_worktree = os.path.join(self.repo, "other-worktree")
        os.mkdir(other_worktree)

        with mock.patch.object(okc_submit, "REPO", other_worktree), \
             mock.patch.object(okc_submit, "okc_json") as okc, \
             self.assertRaisesRegex(SystemExit, "originated in .*rerun the exact command"):
            okc_submit._submit_locked(self.args(), self.common_dir)

        okc.assert_not_called()
        self.assertTrue(os.path.exists(intent_file))


class ArchiveWorkflowTests(unittest.TestCase):
    def setUp(self):
        self.tempdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tempdir.cleanup)
        self.repo = os.path.realpath(self.tempdir.name)
        self.judge_dir = os.path.join(self.repo, PROBLEM, "judge")
        os.makedirs(self.judge_dir)
        self.repo_patch = mock.patch.object(okc_archive, "REPO", self.repo)
        self.repo_patch.start()
        self.addCleanup(self.repo_patch.stop)

    def run_archive_main(self, fake_okc_json, fake_subprocess=None):
        subprocess_effect = fake_subprocess or AssertionError("unexpected real CLI call")
        with mock.patch.object(okc_archive, "okc_json", side_effect=fake_okc_json), \
             mock.patch.object(okc_archive.sys, "argv", ["okc_archive.py"]), \
             mock.patch.object(
                 okc_archive.subprocess,
                 "run",
                 side_effect=subprocess_effect,
             ), \
             contextlib.redirect_stdout(io.StringIO()):
            okc_archive.main()

    def assert_unsafe_existing_archive_is_refetched(self, link_kind):
        job_id = f"job-{link_kind}"
        external = os.path.join(self.repo, f"external-{link_kind}.json")
        stale = {
            "id": job_id,
            "status": "failed",
            "result": {"status": "external-stale", "passed": False},
        }
        fresh = {
            "id": job_id,
            "status": "failed",
            "result": {"status": "refetched", "passed": False},
        }
        stale_bytes = (json.dumps(stale) + "\n").encode()
        with open(external, "wb") as out:
            out.write(stale_bytes)
        path = os.path.join(self.judge_dir, f"{job_id}.json")
        if link_kind == "symlink":
            os.symlink(external, path)
        elif link_kind == "hardlink":
            os.link(external, path)
        else:
            self.fail(f"unknown link kind: {link_kind}")

        jobs = [{
            "problem": PROBLEM,
            "job_id": job_id,
            "status": "failed",
            "mode": "check",
            "submitted_at": 0,
        }]
        status_calls = []

        def fake_okc_json(*args):
            if args == ("jobs",):
                return jobs
            if args == ("status", job_id):
                status_calls.append(args)
                return fresh
            self.fail(f"unexpected okc call: {args!r}")

        self.run_archive_main(fake_okc_json)

        self.assertEqual(status_calls, [("status", job_id)])
        with open(external, "rb") as src:
            self.assertEqual(src.read(), stale_bytes)
        self.assertFalse(os.path.islink(path))
        self.assertFalse(os.path.samefile(path, external))
        self.assertEqual(os.stat(path).st_nlink, 1)
        with open(path, encoding="utf-8") as src:
            self.assertEqual(json.load(src), fresh)
        with open(os.path.join(self.judge_dir, "INDEX.md"), encoding="utf-8") as src:
            index = src.read()
        self.assertIn("refetched", index)
        self.assertNotIn("external-stale", index)

    def test_invalid_mismatched_and_nonterminal_archives_are_refetched(self):
        job_id = "job-safe"
        jobs = [{
            "problem": PROBLEM,
            "job_id": job_id,
            "status": "failed",
            "mode": "check",
            "submitted_at": 0,
        }]
        terminal = {
            "id": job_id,
            "status": "failed",
            "mode": "check",
            "result": {"status": "failed", "passed": False},
        }
        payloads = {
            "malformed": "{",
            "non-object": "null",
            "mismatched-id": json.dumps({"id": "other-job", "status": "failed"}),
            "nonterminal": json.dumps({"id": job_id, "status": "running"}),
            "different-terminal": json.dumps({
                "id": job_id,
                "status": "done",
                "result": {"status": "done", "passed": True},
            }),
        }

        for label, payload in payloads.items():
            with self.subTest(label=label):
                path = os.path.join(self.judge_dir, f"{job_id}.json")
                with open(path, "w", encoding="utf-8") as out:
                    out.write(payload)
                status_calls = []

                def fake_okc_json(*args):
                    if args == ("jobs",):
                        return jobs
                    if args == ("status", job_id):
                        status_calls.append(args)
                        return terminal
                    self.fail(f"unexpected okc call: {args!r}")

                self.run_archive_main(fake_okc_json)

                self.assertEqual(status_calls, [("status", job_id)])
                with open(path, encoding="utf-8") as src:
                    self.assertEqual(json.load(src), terminal)

    def test_index_ignores_stale_archive_when_refetch_is_nonterminal(self):
        job_id = "job-status-race"
        path = os.path.join(self.judge_dir, f"{job_id}.json")
        with open(path, "w", encoding="utf-8") as out:
            json.dump({
                "id": job_id,
                "status": "done",
                "result": {"status": "done", "passed": True, "speedup": 99.0},
            }, out)
        jobs = [{
            "problem": PROBLEM,
            "job_id": job_id,
            "status": "failed",
            "mode": "check",
            "submitted_at": 0,
        }]

        def fake_okc_json(*args):
            if args == ("jobs",):
                return jobs
            if args == ("status", job_id):
                return {"id": job_id, "status": "running"}
            self.fail(f"unexpected okc call: {args!r}")

        self.run_archive_main(fake_okc_json)

        with open(os.path.join(self.judge_dir, "INDEX.md"), encoding="utf-8") as src:
            index = src.read()
        self.assertIn(f"| `{job_id}` | check |", index)
        self.assertIn("| failed |", index)
        self.assertNotIn("99.0000x", index)

    def test_profile_search_does_not_follow_problem_directory_symlink(self):
        external_context = tempfile.TemporaryDirectory()
        self.addCleanup(external_context.cleanup)
        external = external_context.name
        external_profiles = os.path.join(external, "profiles")
        os.mkdir(external_profiles)
        job_id = "job-profile-link"
        external_profile = os.path.join(external_profiles, f"leak-{job_id}.txt")
        with open(external_profile, "w", encoding="utf-8") as out:
            out.write("external data\n")

        problem_dir = os.path.join(self.repo, PROBLEM)
        os.mkdir(os.path.join(problem_dir, "dev"))
        os.symlink(external, os.path.join(problem_dir, "dev", "linked"), target_is_directory=True)
        with open(os.path.join(self.judge_dir, f"{job_id}.json"), "w", encoding="utf-8") as out:
            json.dump({
                "id": job_id,
                "status": "done",
                "result": {"status": "done", "passed": True},
            }, out)
        jobs = [{
            "problem": PROBLEM,
            "job_id": job_id,
            "status": "done",
            "mode": "check",
            "submitted_at": 0,
        }]

        def fake_okc_json(*args):
            if args == ("jobs",):
                return jobs
            self.fail(f"unexpected okc call: {args!r}")

        self.run_archive_main(fake_okc_json, fake_subprocess=lambda *_args, **_kwargs: None)

        self.assertFalse(os.path.exists(os.path.join(self.judge_dir, f"{job_id}.profile.txt")))
        with open(external_profile, encoding="utf-8") as src:
            self.assertEqual(src.read(), "external data\n")

    def test_preexisting_download_profile_directory_is_preserved(self):
        job_id = "job-profile-preserve"
        profile_dir = os.path.join(self.judge_dir, "profiles")
        os.mkdir(profile_dir)
        sentinel = os.path.join(profile_dir, "user-sentinel.txt")
        with open(sentinel, "w", encoding="utf-8") as out:
            out.write("keep\n")
        with open(os.path.join(self.judge_dir, f"{job_id}.json"), "w", encoding="utf-8") as out:
            json.dump({
                "id": job_id,
                "status": "done",
                "result": {"status": "done", "passed": True},
            }, out)
        jobs = [{
            "problem": PROBLEM,
            "job_id": job_id,
            "status": "done",
            "mode": "check",
            "submitted_at": 0,
        }]

        def fake_okc_json(*args):
            if args == ("jobs",):
                return jobs
            self.fail(f"unexpected okc call: {args!r}")

        def fake_subprocess(*_args, **_kwargs):
            generated = os.path.join(profile_dir, f"generated-{job_id}.txt")
            with open(generated, "w", encoding="utf-8") as out:
                out.write("profile\n")
            return None

        self.run_archive_main(fake_okc_json, fake_subprocess=fake_subprocess)

        with open(sentinel, encoding="utf-8") as src:
            self.assertEqual(src.read(), "keep\n")
        with open(os.path.join(self.judge_dir, f"{job_id}.profile.txt"), encoding="utf-8") as src:
            self.assertEqual(src.read(), "profile\n")

    def test_new_download_profile_cleanup_preserves_concurrent_files(self):
        job_id = "job-profile-concurrent"
        profile_dir = os.path.join(self.judge_dir, "profiles")
        sentinel = os.path.join(profile_dir, "concurrent-sentinel.txt")
        generated = os.path.join(profile_dir, f"generated-{job_id}.txt")
        with open(os.path.join(self.judge_dir, f"{job_id}.json"), "w", encoding="utf-8") as out:
            json.dump({
                "id": job_id,
                "status": "done",
                "result": {"status": "done", "passed": True},
            }, out)
        jobs = [{
            "problem": PROBLEM,
            "job_id": job_id,
            "status": "done",
            "mode": "check",
            "submitted_at": 0,
        }]

        def fake_okc_json(*args):
            if args == ("jobs",):
                return jobs
            self.fail(f"unexpected okc call: {args!r}")

        def fake_subprocess(*_args, **_kwargs):
            os.mkdir(profile_dir)
            with open(generated, "w", encoding="utf-8") as out:
                out.write("profile\n")
            with open(sentinel, "w", encoding="utf-8") as out:
                out.write("keep\n")
            return None

        self.run_archive_main(fake_okc_json, fake_subprocess=fake_subprocess)

        self.assertFalse(os.path.exists(generated))
        with open(sentinel, encoding="utf-8") as src:
            self.assertEqual(src.read(), "keep\n")
        with open(os.path.join(self.judge_dir, f"{job_id}.profile.txt"), encoding="utf-8") as src:
            self.assertEqual(src.read(), "profile\n")

    def test_canceled_status_spellings_are_equivalent(self):
        data = {"id": "job-safe", "status": "cancelled"}
        self.assertTrue(okc_archive._valid_archive_data(data, "job-safe", "canceled"))

    def test_symlinked_existing_archive_is_refetched_without_touching_target(self):
        self.assert_unsafe_existing_archive_is_refetched("symlink")

    def test_hardlinked_existing_archive_is_refetched_without_touching_target(self):
        self.assert_unsafe_existing_archive_is_refetched("hardlink")

    def test_symlinked_judge_directory_is_refused_without_external_changes(self):
        external_context = tempfile.TemporaryDirectory()
        self.addCleanup(external_context.cleanup)
        external = external_context.name
        profiles = os.path.join(external, "profiles")
        os.mkdir(profiles)
        keep = os.path.join(profiles, "keep.txt")
        with open(keep, "w", encoding="utf-8") as out:
            out.write("keep\n")

        os.rmdir(self.judge_dir)
        os.symlink(external, self.judge_dir, target_is_directory=True)
        jobs = [{
            "problem": PROBLEM,
            "job_id": "job-safe",
            "status": "done",
            "mode": "check",
            "submitted_at": 0,
        }]

        def fake_okc_json(*args):
            if args == ("jobs",):
                return jobs
            self.fail(f"symlinked judge path reached status lookup: {args!r}")

        with self.assertRaises(SystemExit):
            self.run_archive_main(fake_okc_json)

        self.assertTrue(os.path.exists(keep))
        self.assertEqual(os.listdir(external), ["profiles"])

    def test_atomic_archive_writer_refuses_preplanted_temp_symlink(self):
        victim = os.path.join(self.repo, "victim.txt")
        with open(victim, "w", encoding="utf-8") as out:
            out.write("keep\n")
        destination = os.path.join(self.judge_dir, "job-safe.json")
        timestamp = 123456789
        temporary = os.path.join(
            self.judge_dir,
            f".job-safe.json.tmp-{os.getpid()}-{timestamp}",
        )
        os.symlink(victim, temporary)

        with mock.patch.object(okc_archive.time, "time_ns", return_value=timestamp):
            with self.assertRaises(FileExistsError):
                okc_archive.atomic_json(destination, {"id": "job-safe"})

        with open(victim, encoding="utf-8") as src:
            self.assertEqual(src.read(), "keep\n")
        self.assertFalse(os.path.lexists(destination))

    def test_symlinked_download_profile_directory_is_refused(self):
        external_context = tempfile.TemporaryDirectory()
        self.addCleanup(external_context.cleanup)
        external = external_context.name
        keep = os.path.join(external, "keep.txt")
        with open(keep, "w", encoding="utf-8") as out:
            out.write("keep\n")
        os.symlink(external, os.path.join(self.judge_dir, "profiles"), target_is_directory=True)
        job_id = "job-safe"
        with open(os.path.join(self.judge_dir, f"{job_id}.json"), "w", encoding="utf-8") as out:
            json.dump({
                "id": job_id,
                "status": "done",
                "result": {"status": "done", "passed": True},
            }, out)
        jobs = [{
            "problem": PROBLEM,
            "job_id": job_id,
            "status": "done",
            "mode": "check",
            "submitted_at": 0,
        }]

        def fake_okc_json(*args):
            if args == ("jobs",):
                return jobs
            self.fail(f"symlinked profile path reached status lookup: {args!r}")

        with self.assertRaises(SystemExit):
            self.run_archive_main(fake_okc_json)

        with open(keep, encoding="utf-8") as src:
            self.assertEqual(src.read(), "keep\n")

    def test_unsafe_job_ids_are_filtered_from_all_archive_stages(self):
        unsafe = ["../escape", "../../outside", "/absolute", "nested/id", "bad id", "pipe|row"]
        jobs = [
            {
                "problem": PROBLEM,
                "job_id": job_id,
                "status": "done",
                "mode": "check",
                "submitted_at": 0,
            }
            for job_id in unsafe
        ]
        jobs.append({
            "problem": PROBLEM,
            "job_id": "safe_01",
            "status": "queued",
            "mode": "check",
            "submitted_at": 0,
        })

        def fake_okc_json(*args):
            if args == ("jobs",):
                return jobs
            self.fail(f"unsafe job reached status lookup: {args!r}")

        self.run_archive_main(fake_okc_json)

        index = os.path.join(self.judge_dir, "INDEX.md")
        with open(index, encoding="utf-8") as src:
            index_text = src.read()
        self.assertIn("safe_01", index_text)
        for job_id in unsafe:
            self.assertNotIn(job_id, index_text)
        self.assertFalse(os.path.exists(os.path.join(self.repo, "escape.json")))
        self.assertFalse(os.path.exists(os.path.join(self.repo, "outside.json")))


if __name__ == "__main__":
    unittest.main()
