import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

st.set_page_config(page_title="Electricity Bill Predictor", page_icon="⚡", layout="wide")

DATA_PATH = Path(__file__).parent / "data" / "electricity_data.csv"

class SimpleLinearRegression:
    def fit(self, X, y):
        x_arr = np.asarray(X).ravel()
        y_arr = np.asarray(y).ravel()
        slope, intercept = np.polyfit(x_arr, y_arr, 1)
        self.coef_ = np.array([slope])
        self.intercept_ = float(intercept)
        return self

    def predict(self, X):
        x_arr = np.asarray(X).ravel()
        return self.coef_[0] * x_arr + self.intercept_

@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def train_model(data):
    rng = np.random.RandomState(1)
    indices = rng.permutation(len(data))
    test_size = int(len(data) * 0.2)
    test_idx, train_idx = indices[:test_size], indices[test_size:]

    X_train = data[["Units"]].iloc[train_idx]
    y_train = data["Bill"].iloc[train_idx]
    X_test = data[["Units"]].iloc[test_idx]
    y_test = data["Bill"].iloc[test_idx]

    model = SimpleLinearRegression()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    y_true = y_test.to_numpy()

    ss_res = np.sum((y_true - predictions) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    metrics = {
        "mae": float(np.mean(np.abs(y_true - predictions))),
        "rmse": float(np.sqrt(np.mean((y_true - predictions) ** 2))),
        "r2": float(1 - (ss_res / ss_tot)) if ss_tot != 0 else 1.0,
    }
    return model, X_test, y_test, predictions, metrics

st.title("⚡ Electricity Bill Prediction")
st.caption("Linear Regression model based on the dataset in ML_Foundation_Ash.ipynb")

data = load_data()
model, X_test, y_test, test_predictions, metrics = train_model(data)

with st.sidebar:
    st.header("Prediction settings")
    st.write("Enter electricity consumption in units (kWh).")
    units = st.number_input("Units consumed", min_value=0.0, max_value=100000.0,
                            value=250.0, step=10.0)
    predict_button = st.button("Predict bill", type="primary", use_container_width=True)

predicted_bill = float(model.predict(pd.DataFrame({"Units": [units]}))[0])

if predict_button:
    st.session_state["last_prediction"] = (units, predicted_bill)

col1, col2, col3 = st.columns(3)
col1.metric("Estimated bill", f"₹{predicted_bill:,.2f}")
col2.metric("Model R² (test set)", f"{metrics['r2']:.3f}")
col3.metric("Mean absolute error", f"₹{metrics['mae']:,.2f}")

st.info(
    "This is an educational estimate from the supplied sample data, not an official tariff calculator. "
    "The notebook contains only Units and Bill columns; it does not contain month, year, tariff slab, "
    "fixed charges, taxes, or customer-specific details."
)

tab1, tab2, tab3 = st.tabs(["Predict", "2027 month-wise planner", "Dataset & model"])

with tab1:
    st.subheader("Bill estimate for entered consumption")
    st.write(f"For **{units:,.0f} units**, the model estimates **₹{predicted_bill:,.2f}**.")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(data["Units"], data["Bill"], label="Training dataset")
    line_x = np.linspace(data["Units"].min(), max(data["Units"].max(), units), 150)
    line_y = model.predict(pd.DataFrame({"Units": line_x}))
    ax.plot(line_x, line_y, label="Linear Regression")
    ax.scatter([units], [predicted_bill], marker="X", s=120, label="Your estimate")
    ax.set_xlabel("Units consumed")
    ax.set_ylabel("Electricity bill (₹)")
    ax.set_title("Units consumed vs predicted bill")
    ax.grid(alpha=0.25)
    ax.legend()
    st.pyplot(fig)
    plt.close(fig)

with tab2:
    st.subheader("2027 monthly bill estimates")
    st.write("Enter an expected units value for each month. The same trained model estimates each bill.")
    months = ["January", "February", "March", "April", "May", "June",
              "July", "August", "September", "October", "November", "December"]
    default_units = [100, 120, 150, 125, 200, 90, 250, 140, 150, 130, 150, 170]
    inputs = {}
    cols = st.columns(3)
    for i, month in enumerate(months):
        with cols[i % 3]:
            inputs[month] = st.number_input(
                f"{month} units", min_value=0.0, max_value=100000.0,
                value=float(default_units[i]), step=10.0, key=f"month_{month}"
            )
    monthly = pd.DataFrame({"Month": months, "Units": [inputs[m] for m in months]})
    monthly["Predicted Bill (₹)"] = model.predict(monthly[["Units"]]).round(2)
    st.dataframe(monthly, use_container_width=True, hide_index=True)
    st.metric("Estimated 2027 annual total", f"₹{monthly['Predicted Bill (₹)'].sum():,.2f}")
    st.download_button(
        "Download monthly estimates as CSV",
        monthly.to_csv(index=False).encode("utf-8"),
        file_name="2027_monthly_electricity_estimates.csv",
        mime="text/csv"
    )

with tab3:
    st.subheader("Source dataset")
    st.dataframe(data, use_container_width=True, hide_index=True)
    st.subheader("Test-set evaluation")
    m1, m2, m3 = st.columns(3)
    m1.metric("MAE", f"₹{metrics['mae']:,.2f}")
    m2.metric("RMSE", f"₹{metrics['rmse']:,.2f}")
    m3.metric("R²", f"{metrics['r2']:.3f}")
    results = pd.DataFrame({
        "Actual bill (₹)": y_test.to_numpy(),
        "Predicted bill (₹)": np.round(test_predictions, 2)
    })
    st.dataframe(results, use_container_width=True, hide_index=True)
    st.caption(f"Model equation: Bill = {model.coef_[0]:.4f} × Units + {model.intercept_:.4f}")

st.divider()
st.caption("Built with Streamlit, pandas, and matplotlib.")