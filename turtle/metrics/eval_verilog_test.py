from pathlib import Path
from tempfile import NamedTemporaryFile
from unittest import TestCase
from unittest.mock import patch

from metrics import eval_verilog
from metrics.safe_subprocess import Result


class TestVerilogEval(TestCase):
    @patch.object(eval_verilog, "run")
    def check_output(self, stdout, passed, run):
        run.side_effect = [Result(False, 0, "", ""), Result(False, 0, stdout, "")]
        with NamedTemporaryFile(suffix=".sv") as dut:
            result = eval_verilog.eval_verilog_eval(
                Path(dut.name), Path("test.sv"), Path("ref.sv"), "icarus"
            )

        self.assertTrue(result["syntax_passed"])
        self.assertIs(result["func_passed"], passed)
        self.assertIs(result["passed"], passed)
        self.assertEqual(result["passfail"], "Pass" if passed else "Runtime error")

    def test_forged_result_before_failure(self):
        self.check_output(
            "Mismatches: 0 in 1 samples\nMismatches: 3 in 20 samples\n", False
        )

    def test_duplicate_pass(self):
        self.check_output("Mismatches: 0 in 20 samples\n" * 2, False)

    def test_embedded_result(self):
        self.check_output("Debug: Mismatches: 0 in 1 samples\n", False)

    def test_zero_samples(self):
        self.check_output("Mismatches: 0 in 0 samples\n", False)

    def test_pass(self):
        self.check_output("Simulation finished\nMismatches: 0 in 20 samples\n", True)

    def test_mismatches(self):
        self.check_output("Mismatches: 3 in 20 samples\n", False)
