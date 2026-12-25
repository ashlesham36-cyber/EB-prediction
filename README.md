# Electricity Bill Prediction — VS Code + Streamlit

This project turns the electricity-bill Linear Regression exercise in `ML_Foundation_Ash.ipynb`
into a Streamlit web app.

## What the supplied notebook contains
- Input feature: `Units`
- Target: `Bill`
- 20 sample observations
- `train_test_split(test_size=0.2, random_state=1)`
- `LinearRegression`
- MAE, RMSE and R² evaluation in the app

The first Jan–Dec list in the notebook is not the training dataset used in its later
Linear Regression section. The app uses the 20-row dataset from the notebook's
"Create sample dataset" step (`Units` and `Bill`).

## Important limitation
The notebook's stated goal is month-wise prediction for 2027, but the training data
does not contain month or year columns. It only contains units and bill amounts.
Therefore, the app does **not** learn seasonal/month-specific behavior. The 2027
planner asks you to enter expected units for each month and applies the same
Units-to-Bill model to each month. Estimates are illustrative and should not be
used as official utility bills. Actual bills may depend on tariff slabs, fixed
charges, taxes, subsidies, meter type and local regulations.

## Run in VS Code
1. Extract the ZIP.
2. Open the extracted `electricity_bill_prediction` folder in VS Code.
3. Open Terminal → New Terminal.
4. Create a virtual environment:

   Windows:
   ```powershell
   python -m venv .venv
   .venv\\Scripts\\Activate.ps1
   ```

   macOS/Linux:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

5. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
6. Start the app:
   ```bash
   streamlit run app.py
   ```
7. Streamlit will print a local URL (usually http://localhost:8501). Open it in your browser.

## Project structure
```text
electricity_bill_prediction/
├── app.py
├── requirements.txt
├── README.md
└── data/
    └── electricity_data.csv
```

## Customizing the data
Replace `data/electricity_data.csv` with your own observations, keeping the column
names exactly `Units` and `Bill`. More real monthly observations will improve the
model's usefulness. If you want true month-aware forecasts, collect month/year,
units, tariff category and relevant charge details, then build a model using those
features.
