import unittest

import pandas as pd

from inference.predict_freight import predict_freight_cost
from inference.predict_invoice_flag import EXPECTED_FEATURES, predict_invoice_flag


class TestFreightInference(unittest.TestCase):
    def test_predict_freight_basic(self):
        result = predict_freight_cost({"Dollars": [10500, 200]})
        self.assertIn("Predicted_Freight", result.columns)
        self.assertEqual(len(result), 2)
        self.assertGreater(result["Predicted_Freight"].iloc[0], result["Predicted_Freight"].iloc[1])

    def test_predict_freight_rejects_missing_and_negative(self):
        with self.assertRaises(ValueError):
            predict_freight_cost({"Amount": [1000]})
        with self.assertRaises(ValueError):
            predict_freight_cost({"Dollars": [-10]})
        with self.assertRaises(ValueError):
            predict_freight_cost({"Dollars": [None]})
        with self.assertRaises(ValueError):
            predict_freight_cost({"Dollars": [float("inf")]})
        with self.assertRaises(ValueError):
            predict_freight_cost({"Dollars": ["invalid"]})


class TestInvoiceFlagInference(unittest.TestCase):
    def _base_sample(self):
        return {
            "invoice_quantity": [100],
            "invoice_dollars": [10500.0],
            "Freight": [58.0],
            "total_item_quantity": [100],
            "total_item_dollars": [10500.0],
            "avg_receiving_delay": [5.0],
        }

    def test_normal_invoice(self):
        res = predict_invoice_flag(self._base_sample())
        row = res.iloc[0]
        self.assertEqual(int(row["Predicted_Flag"]), 0)
        self.assertEqual(int(row["Rule_Flag"]), 0)
        self.assertEqual(float(row["Dollar_Mismatch"]), 0.0)
        self.assertGreaterEqual(float(row["Risk_Probability"]), 0.0)
        self.assertLessEqual(float(row["Risk_Probability"]), 1.0)

    def test_dollar_mismatch_is_flagged(self):
        sample = self._base_sample()
        sample["total_item_dollars"] = [8000.0]
        res = predict_invoice_flag(sample)
        row = res.iloc[0]
        self.assertEqual(float(row["Dollar_Mismatch"]), 2500.0)
        self.assertEqual(int(row["Rule_Flag"]), 1)
        self.assertEqual(int(row["Predicted_Flag"]), 1)

    def test_high_receiving_delay_is_flagged(self):
        sample = self._base_sample()
        sample["avg_receiving_delay"] = [12.0]
        res = predict_invoice_flag(sample)
        row = res.iloc[0]
        self.assertEqual(int(row["Rule_Flag"]), 1)
        self.assertEqual(int(row["Predicted_Flag"]), 1)

    def test_quantity_mismatch_is_flagged(self):
        sample = self._base_sample()
        sample["invoice_quantity"] = [101]
        res = predict_invoice_flag(sample)
        row = res.iloc[0]
        self.assertEqual(float(row["Quantity_Mismatch"]), 1.0)
        self.assertEqual(int(row["Freight_Flag"]), 0)
        self.assertEqual(int(row["Rule_Flag"]), 1)
        self.assertEqual(int(row["Predicted_Flag"]), 1)

    def test_freight_anomaly_is_flagged(self):
        extreme = self._base_sample()
        extreme["Freight"] = [398000.0]
        res_extreme = predict_invoice_flag(extreme)
        row_extreme = res_extreme.iloc[0]
        self.assertEqual(int(row_extreme["Freight_Flag"]), 1)
        self.assertEqual(int(row_extreme["Rule_Flag"]), 1)
        self.assertEqual(int(row_extreme["Predicted_Flag"]), 1)

        moderate = self._base_sample()
        moderate["Freight"] = [700.0]
        res_moderate = predict_invoice_flag(moderate)
        self.assertEqual(int(res_moderate["Freight_Flag"].iloc[0]), 1)
        self.assertEqual(int(res_moderate["Predicted_Flag"].iloc[0]), 1)

        zero_inv_nonzero_freight = self._base_sample()
        zero_inv_nonzero_freight["invoice_dollars"] = [0.0]
        zero_inv_nonzero_freight["total_item_dollars"] = [0.0]
        zero_inv_nonzero_freight["Freight"] = [58.0]
        self.assertEqual(int(predict_invoice_flag(zero_inv_nonzero_freight)["Freight_Flag"].iloc[0]), 1)

        zero_all = self._base_sample()
        zero_all["invoice_dollars"] = [0.0]
        zero_all["total_item_dollars"] = [0.0]
        zero_all["Freight"] = [0.0]
        self.assertEqual(int(predict_invoice_flag(zero_all)["Freight_Flag"].iloc[0]), 0)

    def test_freight_fallback_when_freight_model_missing(self):
        sample = self._base_sample()
        sample["Freight"] = [398000.0]
        res = predict_invoice_flag(sample, freight_model_path=None)
        self.assertEqual(int(res["Freight_Flag"].iloc[0]), 1)
        self.assertEqual(int(res["Predicted_Flag"].iloc[0]), 1)

    def test_column_order_invariance(self):
        sample = self._base_sample()
        df_ordered = pd.DataFrame(sample)[EXPECTED_FEATURES]
        df_reversed = pd.DataFrame(sample)[list(reversed(EXPECTED_FEATURES))]

        res1 = predict_invoice_flag(df_ordered)
        res2 = predict_invoice_flag(df_reversed)

        self.assertEqual(int(res1["Predicted_Flag"].iloc[0]), int(res2["Predicted_Flag"].iloc[0]))
        self.assertAlmostEqual(
            float(res1["Risk_Probability"].iloc[0]),
            float(res2["Risk_Probability"].iloc[0]),
            places=6,
        )

    def test_rejects_missing_and_invalid_values(self):
        sample = self._base_sample()
        del sample["total_item_dollars"]
        with self.assertRaises(ValueError):
            predict_invoice_flag(sample)

        neg_sample = self._base_sample()
        neg_sample["invoice_dollars"] = [-1.0]
        with self.assertRaises(ValueError):
            predict_invoice_flag(neg_sample)

    def test_float_rounding_at_threshold_boundary(self):
        sample = self._base_sample()
        # 105.1 - 100.1 == 5.000000000000014 in IEEE-754 float; should stay within $5.00 rule
        sample["invoice_dollars"] = [105.1]
        sample["total_item_dollars"] = [100.1]
        res = predict_invoice_flag(sample)
        self.assertEqual(float(res["Dollar_Mismatch"].iloc[0]), 5.0)
        self.assertEqual(int(res["Rule_Flag"].iloc[0]), 0)


if __name__ == "__main__":
    unittest.main()
