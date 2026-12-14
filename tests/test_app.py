import unittest

from streamlit.testing.v1 import AppTest


class TestStreamlitApp(unittest.TestCase):
    def test_freight_prediction_tab(self):
        at = AppTest.from_file("app.py").run()
        self.assertFalse(at.exception)

        at.number_input(key="freight_dollars").set_value(10500.0)
        at.button(key="predict_freight_btn").click().run()

        self.assertFalse(at.exception)
        self.assertTrue(any("57.67" in msg.value for msg in at.success))

    def test_invoice_risk_normal_and_mismatch_and_delay(self):
        at = AppTest.from_file("app.py").run()
        self.assertFalse(at.exception)

        # Default balanced sample should appear normal
        at.button(key="predict_risk_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Invoice appears normal" in msg.value for msg in at.success))

        # Dollar mismatch ($10,500 invoice vs $8,000 received) must trigger High Risk
        at.number_input(key="total_item_dollars").set_value(8000.0)
        at.button(key="predict_risk_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("High Risk Invoice" in msg.value for msg in at.error))

        # Restore dollar match, increase receiving delay > 10 days -> High Risk
        at.number_input(key="total_item_dollars").set_value(10500.0)
        at.number_input(key="receiving_delay").set_value(14.0)
        at.button(key="predict_risk_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("High Risk Invoice" in msg.value for msg in at.error))

    def test_threshold_boundaries_and_zero_dollar_warning(self):
        at = AppTest.from_file("app.py").run()
        self.assertFalse(at.exception)

        # Exact boundary ($5.00 diff with IEEE-754 float inputs, 10.0d delay) -> Normal
        at.number_input(key="invoice_dollars").set_value(105.10)
        at.number_input(key="total_item_dollars").set_value(100.10)
        at.number_input(key="receiving_delay").set_value(10.0)
        at.button(key="predict_risk_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("Invoice appears normal" in msg.value for msg in at.success))

        # $5.01 diff -> High Risk
        at.number_input(key="invoice_dollars").set_value(105.11)
        at.button(key="predict_risk_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("High Risk Invoice" in msg.value for msg in at.error))

        # Positive quantity with $0.00 dollars -> warning banner
        at.number_input(key="invoice_quantity").set_value(50)
        at.number_input(key="invoice_dollars").set_value(0.0)
        at.number_input(key="total_item_dollars").set_value(0.0)
        at.button(key="predict_risk_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("dollar value is $0.00" in w.value for w in at.warning))

    def test_quantity_mismatch_and_freight_anomaly_trigger_high_risk(self):
        at = AppTest.from_file("app.py").run()
        self.assertFalse(at.exception)

        # Quantity mismatch only (101 vs 100) -> High Risk
        at.number_input(key="invoice_quantity").set_value(101)
        at.button(key="predict_risk_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("High Risk Invoice" in msg.value for msg in at.error))
        self.assertTrue(any("quantity mismatch" in md.value.lower() for md in at.markdown))

        # Freight anomaly + quantity mismatch (user reported scenario) -> High Risk with both triggers
        at.number_input(key="freight").set_value(398000.0)
        at.number_input(key="receiving_delay").set_value(8.5)
        at.button(key="predict_risk_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(any("High Risk Invoice" in msg.value for msg in at.error))
        self.assertTrue(any("freight cost" in md.value.lower() for md in at.markdown))
        self.assertTrue(any("quantity mismatch" in md.value.lower() for md in at.markdown))


if __name__ == "__main__":
    unittest.main()
