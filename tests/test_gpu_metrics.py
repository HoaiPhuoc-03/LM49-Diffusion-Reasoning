"""CPU tests for lm49.utils.gpu_metrics."""

import unittest

import torch

from lm49.utils.gpu_metrics import PhaseTimer, gpu_info


class TestPhaseTimer(unittest.TestCase):
    def test_records_in_order_with_extra_fields(self):
        timer = PhaseTimer(device="cpu")
        with timer.phase("generate", step=0):
            pass
        with timer.phase("update", step=0) as record:
            record["loss"] = 0.5
        self.assertEqual([r["phase"] for r in timer.records], ["generate", "update"])
        self.assertEqual(timer.records[1]["loss"], 0.5)
        self.assertEqual(timer.records[0]["step"], 0)
        self.assertTrue(all(r["seconds"] >= 0 for r in timer.records))
        self.assertNotIn("peak_allocated_gib", timer.records[0])

    def test_nested_phase_is_rejected(self):
        timer = PhaseTimer()
        with self.assertRaises(RuntimeError):
            with timer.phase("step"):
                with timer.phase("generate"):
                    pass
        with timer.phase("after"):  # the timer is usable again
            pass

    def test_first_failing_phase_is_kept_and_error_propagates(self):
        timer = PhaseTimer()
        for name in ("logps", "update"):
            with self.assertRaises(MemoryError):
                with timer.phase(name):
                    raise MemoryError("simulated OOM")
        self.assertEqual(timer.failed_in, "logps")
        self.assertEqual(timer.records[0]["error"], "MemoryError")

    def test_summary_totals(self):
        timer = PhaseTimer()
        for _ in range(3):
            with timer.phase("generate"):
                pass
        with timer.phase("update"):
            pass
        summary = timer.summary()
        self.assertEqual(list(summary["phases"]), ["generate", "update"])
        self.assertEqual(summary["phases"]["generate"]["count"], 3)
        self.assertIsNone(summary["failed_in"])


class TestGpuInfo(unittest.TestCase):
    @unittest.skipIf(torch.cuda.is_available(), "CPU-only check")
    def test_cpu_marker(self):
        self.assertEqual(gpu_info()["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
