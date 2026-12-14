import numpy as np
import plotly.express as px
import streamlit as st

from inference.predict_freight import predict_freight_cost
from inference.predict_invoice_flag import (
    DOLLAR_MISMATCH_THRESHOLD,
    QUANTITY_MISMATCH_THRESHOLD,
    RECEIVING_DELAY_THRESHOLD,
    get_feature_importances,
    predict_invoice_flag,
)

st.set_page_config(
    page_title="Vendor Invoice Intelligent Portal",
    page_icon="📦",
    layout="wide",
)

st.title("Vendor Invoice Intelligent Portal")
st.markdown(
    """
    Analyze vendor invoices using trained machine learning models and accounting reconciliation checks.

    - **Freight Cost Prediction:** Estimates expected freight cost from invoice dollar value.
    - **Invoice Risk Detection:** Combines Random Forest risk scoring with deterministic PO-reconciliation checks.
    """
)

tab1, tab2 = st.tabs(["Freight Cost Prediction", "Invoice Risk Detection"])


# -----------------------------
# Tab 1: Freight Cost Prediction
# -----------------------------
with tab1:
    st.header("Freight Cost Prediction")

    col_input, col_chart = st.columns([1, 2])

    with col_input:
        dollars = st.number_input(
            "Invoice Dollars ($)",
            min_value=1.0,
            value=10000.0,
            step=500.0,
            key="freight_dollars",
        )
        predict_freight_clicked = st.button(
            "Predict Freight Cost",
            key="predict_freight_btn",
            type="primary",
        )

    if predict_freight_clicked:
        result = predict_freight_cost({"Dollars": [dollars]})
        predicted = float(result["Predicted_Freight"].iloc[0])
        freight_pct = (predicted / dollars) * 100.0

        with col_input:
            st.success(f"Predicted Freight Cost: ${predicted:,.2f}")
            m1, m2 = st.columns(2)
            m1.metric("Estimated Freight", f"${predicted:,.2f}")
            m2.metric("Freight % of Invoice", f"{freight_pct:.2f}%")

        with col_chart:
            max_dollars = max(dollars * 1.5, 50000.0)
            curve_x = np.linspace(1.0, max_dollars, 50)
            curve_df = predict_freight_cost({"Dollars": curve_x})

            fig = px.line(
                curve_df,
                x="Dollars",
                y="Predicted_Freight",
                title="Predicted Freight vs. Invoice Dollars",
                labels={
                    "Dollars": "Invoice Dollars ($)",
                    "Predicted_Freight": "Predicted Freight ($)",
                },
            )
            fig.add_scatter(
                x=[dollars],
                y=[predicted],
                mode="markers",
                marker={"size": 12, "color": "crimson"},
                name="Selected Invoice",
            )
            st.plotly_chart(fig, width="stretch")


# -----------------------------
# Tab 2: Invoice Risk Detection
# -----------------------------
with tab2:
    st.header("Invoice Risk Detection")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Invoice Details")
        invoice_quantity = st.number_input(
            "Invoice Quantity",
            min_value=0,
            value=100,
            key="invoice_quantity",
        )
        invoice_dollars = st.number_input(
            "Invoice Dollars ($)",
            min_value=0.0,
            value=10500.0,
            step=100.0,
            key="invoice_dollars",
        )
        freight = st.number_input(
            "Freight ($)",
            min_value=0.0,
            value=58.0,
            step=10.0,
            key="freight",
        )

    with col2:
        st.subheader("PO & Receiving Details")
        total_item_quantity = st.number_input(
            "Total Item Quantity",
            min_value=0,
            value=100,
            key="total_item_qty",
        )
        total_item_dollars = st.number_input(
            "Total Item Dollars ($)",
            min_value=0.0,
            value=10500.0,
            step=100.0,
            key="total_item_dollars",
            help="Sum of received purchase-order item dollars for this PO.",
        )
        avg_receiving_delay = st.number_input(
            "Avg Receiving Delay (days)",
            min_value=0.0,
            value=5.0,
            step=0.5,
            key="receiving_delay",
        )

    if st.button("Predict Invoice Risk", key="predict_risk_btn", type="primary"):
        if (invoice_quantity > 0 and invoice_dollars == 0) or (
            total_item_quantity > 0 and total_item_dollars == 0
        ):
            st.warning(
                "Quantity is positive while dollar value is $0.00. Verify amounts before submitting."
            )

        input_data = {
            "invoice_quantity": [invoice_quantity],
            "invoice_dollars": [invoice_dollars],
            "Freight": [freight],
            "total_item_quantity": [total_item_quantity],
            "total_item_dollars": [total_item_dollars],
            "avg_receiving_delay": [avg_receiving_delay],
        }

        result = predict_invoice_flag(input_data)
        row = result.iloc[0]

        prediction = int(row["Predicted_Flag"])
        ml_flag = int(row["ML_Predicted_Flag"])
        rule_flag = int(row["Rule_Flag"])
        freight_flag = int(row["Freight_Flag"])
        risk_prob = float(row["Risk_Probability"])
        dollar_mismatch = float(row["Dollar_Mismatch"])
        qty_mismatch = float(row["Quantity_Mismatch"])
        expected_freight = float(row["Expected_Freight"])

        if prediction == 1:
            st.error("⚠️ High Risk Invoice")
        else:
            st.success("✅ Invoice appears normal")

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("ML Risk Probability", f"{risk_prob * 100:.1f}%")
        m2.metric(
            "Dollar Mismatch",
            f"${dollar_mismatch:,.2f}",
            delta="Exceeds $5 rule" if dollar_mismatch > DOLLAR_MISMATCH_THRESHOLD else "Within $5",
            delta_color="inverse" if dollar_mismatch > DOLLAR_MISMATCH_THRESHOLD else "normal",
        )
        m3.metric(
            "Receiving Delay",
            f"{avg_receiving_delay:.1f} days",
            delta="Exceeds 10d rule" if avg_receiving_delay > RECEIVING_DELAY_THRESHOLD else "Within 10d",
            delta_color="inverse" if avg_receiving_delay > RECEIVING_DELAY_THRESHOLD else "normal",
        )
        qty_count = int(qty_mismatch)
        m4.metric(
            "Quantity Mismatch",
            f"{qty_count} {'unit' if qty_count == 1 else 'units'}",
            delta="Mismatch detected" if qty_mismatch > QUANTITY_MISMATCH_THRESHOLD else "Exact match",
            delta_color="inverse" if qty_mismatch > QUANTITY_MISMATCH_THRESHOLD else "normal",
        )
        m5.metric(
            "Freight Cost",
            f"${freight:,.2f}",
            delta=f"Expected ${expected_freight:,.2f} (anomalous)" if freight_flag == 1 else f"Expected ${expected_freight:,.2f}",
            delta_color="inverse" if freight_flag == 1 else "normal",
        )

        reasons = []
        if dollar_mismatch > DOLLAR_MISMATCH_THRESHOLD:
            reasons.append(
                f"Invoice vs. PO item dollar difference (${dollar_mismatch:,.2f}) exceeds the ${DOLLAR_MISMATCH_THRESHOLD:.0f} threshold."
            )
        if qty_mismatch > QUANTITY_MISMATCH_THRESHOLD:
            unit_label = "unit" if qty_count == 1 else "units"
            reasons.append(
                f"Invoice vs. PO item quantity mismatch ({qty_count} {unit_label}) exceeds the {QUANTITY_MISMATCH_THRESHOLD}-unit tolerance."
            )
        if avg_receiving_delay > RECEIVING_DELAY_THRESHOLD:
            reasons.append(
                f"Average receiving delay ({avg_receiving_delay:.1f} days) exceeds the {RECEIVING_DELAY_THRESHOLD:.0f}-day threshold."
            )
        if freight_flag == 1:
            reasons.append(
                f"Freight cost (${freight:,.2f}) is anomalous relative to invoice value (${invoice_dollars:,.2f}) and expected freight (${expected_freight:,.2f})."
            )
        if ml_flag == 1:
            reasons.append(
                f"Random Forest classifier flagged multivariate risk (probability {risk_prob * 100:.1f}%)."
            )

        if reasons:
            st.markdown("**Risk Triggers:**")
            for reason in reasons:
                st.markdown(f"- {reason}")
        elif rule_flag == 0 and ml_flag == 0:
            st.info("Both deterministic reconciliation rules and the ML classifier indicate normal risk.")

        importances_df = get_feature_importances()
        if not importances_df.empty:
            fig_imp = px.bar(
                importances_df,
                x="importance",
                y="feature",
                orientation="h",
                title="Random Forest Global Feature Importances",
                labels={"importance": "Importance", "feature": "Feature"},
            )
            st.plotly_chart(fig_imp, width="stretch")

        st.caption(
            "Note: Rule checks enforce exact accounting tolerances (|$difference| > $5, quantity mismatch > 0, "
            "receiving delay > 10 days, or anomalous freight vs. expected/invoice value), "
            "while the Random Forest classifier provides multivariate risk scoring trained on historical proxy labels."
        )
