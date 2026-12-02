import streamlit as st
import pandas as pd

from src.models.gaussian import estimate_probability


st.set_page_config(
    page_title="Prediction Market Research Lab",
    layout="wide"
)

st.title("AI-Based Prediction Market Analysis")
st.subheader("Decision Making under Uncertainty")

st.info(
    "Research prototype using hypothetical inputs. "
    "No live trading or wallet connections."
)

st.sidebar.header("Model Parameters")

opening_price = st.sidebar.number_input(
    "Opening BTC Price",
    min_value=1.0,
    value=90000.0
)

current_price = st.sidebar.number_input(
    "Current BTC Price",
    min_value=1.0,
    value=90010.0
)

volatility = st.sidebar.slider(
    "One-second price change std. (USD)",
    min_value=0.1,
    max_value=20.0,
    value=5.0
)

remaining_time = st.sidebar.slider(
    "Remaining Time (seconds)",
    min_value=1,
    max_value=300,
    value=120
)

result = estimate_probability(
    opening_price,
    current_price,
    volatility,
    remaining_time
)

st.header("Probability Estimation")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Estimated P(Up)",
    f"{result['up']:.2%}"
)

col2.metric(
    "Estimated P(Down)",
    f"{result['down']:.2%}"
)

col3.metric(
    "Price Difference",
    f"${current_price - opening_price:.2f}"
)

chart_data = pd.DataFrame({
    "Outcome": ["Up", "Down"],
    "Probability": [
        result["up"],
        result["down"]
    ]
}).set_index("Outcome")

st.bar_chart(chart_data)

st.header("Model Assumptions")

st.markdown("""
- Gaussian price increments
- Constant short-term volatility
- Independent increments
- Zero expected price drift
- Terminal spot price as a simplified outcome definition
""")

st.warning(
    "These are model-based estimates, not verified "
    "true probabilities or investment recommendations."
)
