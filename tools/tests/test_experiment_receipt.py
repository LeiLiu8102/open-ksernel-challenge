"""Receipt and inherited-lock regression checks; no GPU or network."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

H100 = Path(__file__).resolve().parents[1] / 'h100'
sys.path.insert(0, str(H100))
spec = importlib.util.spec_from_file_location('experiment', H100 / 'experiment.py')
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)


class ReceiptTests(unittest.TestCase):
    def test_child_exit_receipt_and_inherited_lock_descriptor(self):
        with tempfile.TemporaryDirectory() as temporary:
            previous = os.getcwd()
            try:
                os.chdir(temporary)
                with mock.patch.dict(os.environ, {'OKC_GPU_LOCKED': '1', 'OKC_GPU_LOCK_FD': '42'}), mock.patch.object(sys, 'argv', ['experiment.py', 'test-H01', '--', 'python', '-c', 'exit(3)']), mock.patch.object(experiment, '_run_child', return_value=3) as run:
                    self.assertEqual(experiment.main(), 3)
                    self.assertEqual(run.call_args.args[0], ['python', '-c', 'exit(3)'])
                    self.assertEqual(run.call_args.args[2], 42)
                receipt = json.loads(Path('h100_out/workflow/test-H01/execution.json').read_text())
                self.assertEqual(receipt['returncode'], 3)
                self.assertGreaterEqual(receipt['locked_seconds'], 0)
                self.assertGreaterEqual(receipt['released_at'], receipt['acquired_at'])
            finally:
                os.chdir(previous)

    def test_refuses_unlocked_entry(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch.object(sys, 'argv', ['experiment.py', 'test-H01', '--', 'python']):
            with self.assertRaises(SystemExit) as caught:
                experiment.main()
            self.assertEqual(caught.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
