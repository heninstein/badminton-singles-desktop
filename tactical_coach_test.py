"""Public regression tests for the tactical evidence and demo report."""
import json
import unittest
from pathlib import Path

from auto_report import add_report
from tactical_coach import flight_evidence


class TacticalReportTests(unittest.TestCase):
    def test_synthetic_report_has_two_sides_and_action_evidence(self):
        sample = Path(__file__).resolve().parent / "sample" / "synthetic.json"
        data = add_report(json.loads(sample.read_text(encoding="utf8")))
        self.assertTrue(data["synthetic"])
        self.assertEqual(len(data["coaching"]), 2)
        self.assertEqual(sum(len(r["shots"]) for r in data["report"]), 8)
        self.assertTrue(all("action_basis" in h for r in data["report"] for h in r["shots"]))
        self.assertTrue(all(p["examples"] and p["replies"] for p in data["coaching"]))

    def test_visibility_gap_cannot_become_flight_evidence(self):
        a = {"t": 0.0, "player": 0, "pixel": [10, 30]}
        b = {"t": 1.0, "player": 1, "pixel": [20, 30]}
        times = [i/50 for i in range(51) if i <= 17 or i >= 32]
        ball = [[t, 10, 10, .9] for t in times]
        self.assertIsNone(flight_evidence(ball, times, a, b, 30, 100))

    def test_positions_mode_omits_coaching(self):
        self.assertIsNone(add_report({"profile": "positions", "segments": []})["coaching"])


if __name__ == "__main__":
    unittest.main()

