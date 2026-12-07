"""Normal and boundary tests for expense_analysis.py. Run: python -m unittest -v"""
import unittest
import pandas as pd
from expense_analysis import clean_expenses, category_totals

class TestExpenseCleaning(unittest.TestCase):
    def setUp(self):
        self.valid = pd.DataFrame({
            "date": ["2026-02-01", "2026-02-02"],
            "category": ["Food", "Transport"],
            "description": ["Meal", "Bus"],
            "amount": [100.0, 50.0],
            "payment_method": ["Cash", "UPI"],
        })

    def test_normal_data_is_preserved(self):
        result = clean_expenses(self.valid)
        self.assertEqual(len(result), 2)
        self.assertAlmostEqual(result["amount"].sum(), 150.0)

    def test_duplicate_rows_are_removed(self):
        result = clean_expenses(pd.concat([self.valid, self.valid.iloc[[0]]], ignore_index=True))
        self.assertEqual(len(result), 2)

    def test_missing_values_are_filled(self):
        data = self.valid.copy()
        data.loc[0, "category"] = None
        data.loc[1, "amount"] = None
        result = clean_expenses(data)
        self.assertEqual(result.loc[0, "category"], "Uncategorized")
        self.assertFalse(result["amount"].isna().any())

    def test_invalid_date_is_dropped(self):
        data = self.valid.copy()
        data.loc[0, "date"] = "not-a-date"
        result = clean_expenses(data)
        self.assertEqual(len(result), 1)

    def test_zero_or_negative_amount_is_dropped(self):
        data = self.valid.copy()
        data.loc[0, "amount"] = 0
        data.loc[1, "amount"] = -10
        self.assertTrue(clean_expenses(data).empty)

    def test_empty_dataset_boundary(self):
        empty = self.valid.iloc[0:0]
        result = clean_expenses(empty)
        self.assertTrue(result.empty)
        self.assertTrue(category_totals(result).empty)

    def test_missing_required_column_raises_error(self):
        with self.assertRaises(ValueError):
            clean_expenses(self.valid.drop(columns=["amount"]))

if __name__ == "__main__":
    unittest.main()
