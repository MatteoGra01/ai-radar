import unittest

from radar.pipeline import is_new_model, model_line


class NewModelTest(unittest.TestCase):
    CUT, TODAY = "2026-11-20", "2026-11-30"

    def test_released_recently_and_first_seen_today(self):
        e = {"released": "2026-11-25", "first_seen": "2026-11-30", "kind": "open", "name": "X"}
        self.assertTrue(is_new_model(e, self.CUT, self.TODAY))

    def test_released_before_cutoff(self):
        e = {"released": "2026-11-18", "first_seen": "2026-11-30", "kind": "closed", "name": "X"}
        self.assertFalse(is_new_model(e, self.CUT, self.TODAY))

    def test_already_presented_on_a_previous_day(self):
        # uscito dopo la soglia, ma già comparso (e quindi già presentato come novità) ieri: oggi è solo citato
        e = {"released": "2026-11-25", "first_seen": "2026-11-26", "kind": "closed", "name": "X"}
        self.assertFalse(is_new_model(e, self.CUT, self.TODAY))
        line = model_line(e, self.CUT, self.TODAY)
        self.assertNotIn("NUOVO", line)
        self.assertIn("già presentato come novità il 2026-11-26", line)

    def test_without_first_seen_uses_release_date(self):
        self.assertTrue(is_new_model({"released": "2026-11-25"}, self.CUT, self.TODAY))
        self.assertFalse(is_new_model({"released": "2026-11-01"}, self.CUT, self.TODAY))


if __name__ == "__main__":
    unittest.main()
