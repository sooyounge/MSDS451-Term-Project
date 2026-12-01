#!/usr/bin/env python3
"""MSDS 451 final-project ML overlay; run from Final_Project/."""

# Models use observed monthly ETF history, not synthetic Monte Carlo paths.
# Signals are formed at month-end and traded at the next session close.

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)

# --- Dataset and Features ---
import numpy as np
import pandas as pd
from pathlib import Path

prices = pd.read_csv(
    "data/processed/adjusted_prices_aligned.csv",
    parse_dates=["Date"]
).set_index("Date").sort_index()

# October 2026 is incomplete, so exclude it from monthly observations.
last_month = prices.index.max().to_period("M")
complete = prices.loc[prices.index.to_period("M") < last_month]
monthly = complete.resample("ME").last()

spy_daily = prices["SPY"].pct_change()
vol_21d = spy_daily.rolling(21).std() * np.sqrt(252)
sma_200d = prices["SPY"].rolling(200).mean()

features = pd.DataFrame(index=monthly.index)

features["SPY_Return_1M"] = monthly["SPY"].pct_change(1)
features["SPY_Return_3M"] = monthly["SPY"].pct_change(3)
features["SPY_Return_6M"] = monthly["SPY"].pct_change(6)

features["SPY_Volatility_21D"] = (
    vol_21d.loc[complete.index].resample("ME").last()
)
features["SPY_vs_SMA200"] = (
    (prices["SPY"] / sma_200d - 1)
    .loc[complete.index].resample("ME").last()
)

features["IEF_minus_SPY_3M"] = (
    monthly["IEF"].pct_change(3) - monthly["SPY"].pct_change(3)
)
features["GLD_minus_SPY_3M"] = (
    monthly["GLD"].pct_change(3) - monthly["SPY"].pct_change(3)
)

# Target: SPY drops more than 3% during the following month.
next_month_return = monthly["SPY"].shift(-1) / monthly["SPY"] - 1
features["Target_Next_Month_Drop3pct"] = (
    (next_month_return < -0.03)
    .where(next_month_return.notna())
)

ml_data = features.dropna().copy()
ml_data["Target_Next_Month_Drop3pct"] = (
    ml_data["Target_Next_Month_Drop3pct"].astype(int)
)

output = Path("data/processed/ml_monthly_features_labels.csv")
ml_data.to_csv(output, index_label="Date")

print("ML dataset shape:", ml_data.shape)
print("First observation:", ml_data.index.min().date())
print("Last observation:", ml_data.index.max().date())
print("Missing values:", ml_data.isna().sum().sum())
print("Downside events:", ml_data["Target_Next_Month_Drop3pct"].sum())
print("Dataset saved:", output.exists())

print(ml_data.head().to_string())


# --- Logistic Regression Walk-forward ---
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
)

target_col = "Target_Next_Month_Drop3pct"
feature_cols = [col for col in ml_data.columns if col != target_col]

test_start = pd.Timestamp("2016-01-01")
predictions = []

for test_date in ml_data.index[ml_data.index >= test_start]:

    # Only use earlier months for training.
    train = ml_data.loc[ml_data.index < test_date]
    test = ml_data.loc[[test_date]]

    X_train = train[feature_cols]
    y_train = train[target_col]

    X_test = test[feature_cols]

    # Scaling is fitted only on training observations.
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=4512026
        )
    )

    model.fit(X_train, y_train)

    risk_probability = model.predict_proba(X_test)[0, 1]

    predictions.append({
        "Date": test_date,
        "Actual": int(test[target_col].iloc[0]),
        "PredictedProbability": risk_probability,
        "PredictedClass": int(risk_probability > 0.60),
        "TrainingObservations": len(train)
    })

logistic_results = pd.DataFrame(predictions).set_index("Date")

y_true = logistic_results["Actual"]
y_pred = logistic_results["PredictedClass"]
y_prob = logistic_results["PredictedProbability"]

print("Walk-forward observations:", len(logistic_results))
print("Actual downside events:", int(y_true.sum()))
print("Predicted downside events:", int(y_pred.sum()))

print("ROC-AUC:", round(roc_auc_score(y_true, y_prob), 4))
print("Precision:", round(precision_score(y_true, y_pred, zero_division=0), 4))
print("Recall:", round(recall_score(y_true, y_pred, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_true, y_pred, zero_division=0), 4))
print("Brier Score:", round(brier_score_loss(y_true, y_prob), 4))

output_path = Path("outputs/tables/ml_logistic_walk_forward.csv")
output_path.parent.mkdir(parents=True, exist_ok=True)

logistic_results.to_csv(output_path, index_label="Date")

print("Results saved:", output_path.exists())

print(logistic_results.head().to_string())


# --- XGBoost Walk-forward ---
from xgboost import XGBClassifier
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
)
from pathlib import Path
import pandas as pd

xgb_predictions = []

for test_date in logistic_results.index:

    train = ml_data.loc[ml_data.index < test_date]
    test = ml_data.loc[[test_date]]

    X_train = train[feature_cols]
    y_train = train[target_col]
    X_test = test[feature_cols]

    # Calculate class imbalance using training data only.
    negative_count = (y_train == 0).sum()
    positive_count = (y_train == 1).sum()
    class_weight = negative_count / max(positive_count, 1)

    # Fixed model settings; no test-period tuning.
    model = XGBClassifier(
        n_estimators=100,
        max_depth=2,
        learning_rate=0.05,
        min_child_weight=5,
        subsample=0.9,
        colsample_bytree=1.0,
        reg_lambda=10,
        scale_pos_weight=class_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=4512026,
        n_jobs=1
    )

    model.fit(X_train, y_train)

    probability = float(
        model.predict_proba(X_test)[0, 1]
    )

    xgb_predictions.append({
        "Date": test_date,
        "Actual": int(test[target_col].iloc[0]),
        "PredictedProbability": probability,
        "PredictedClass": int(probability > 0.60),
        "TrainingObservations": len(train)
    })

xgb_results = pd.DataFrame(
    xgb_predictions
).set_index("Date")

def evaluate_model(results, name):
    actual = results["Actual"]
    predicted = results["PredictedClass"]
    probability = results["PredictedProbability"]

    return {
        "Model": name,
        "Observations": len(results),
        "PredictedEvents": int(predicted.sum()),
        "ROC_AUC": roc_auc_score(actual, probability),
        "Precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "Recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "F1": f1_score(
            actual, predicted, zero_division=0
        ),
        "Brier": brier_score_loss(actual, probability)
    }

assert xgb_results.index.equals(logistic_results.index)
assert (
    xgb_results["Actual"].to_numpy()
    == logistic_results["Actual"].to_numpy()
).all()

comparison = pd.DataFrame([
    evaluate_model(logistic_results, "Logistic Regression"),
    evaluate_model(xgb_results, "XGBoost")
])

output_dir = Path("outputs/tables")
output_dir.mkdir(parents=True, exist_ok=True)

xgb_results.to_csv(
    output_dir / "ml_xgboost_walk_forward.csv",
    index_label="Date"
)

comparison.to_csv(
    output_dir / "ml_model_comparison.csv",
    index=False
)

print("XGBoost observations:", len(xgb_results))
print("Results saved:", True)
print("Model comparison:")
print(comparison.round(4).to_string(index=False))


# --- Baseline Backtest ---
# Run the unchanged Checkpoint C backtest and load the portfolio functions.
import runpy

base_run = runpy.run_path('code/Checkpoint_C_Performance_Evaluation.py')
prices = base_run['prices']
hist_targets = base_run['hist_targets']
historical = base_run['historical']
price_fee_stream = base_run['price_fee_stream']
gross_stream = base_run['gross_stream']
subset_stats = base_run['subset_stats']
BASE_TRADING_BPS = base_run['BASE_TRADING_BPS']
BASE_MANAGEMENT_FEE = base_run['BASE_MANAGEMENT_FEE']


# --- ML Portfolio Comparison ---
import numpy as np
import pandas as pd
from pathlib import Path

assert logistic_results.index.equals(xgb_results.index)

EVAL_START = "2016-01-01"
EVAL_END = "2026-09-30"
RISK_THRESHOLD = 0.60

def make_ml_trade_targets(predictions):
    """Apply the ML risk signal to existing monthly trade targets."""

    risk_signals = predictions["PredictedProbability"].gt(
        RISK_THRESHOLD
    ).copy()

    risk_signals.index = risk_signals.index.to_period("M")

    adjusted_targets = {}

    for trade_index, original_weights in hist_targets.items():
        weights = original_weights.copy()

        # Signal is formed at the previous session's close.
        signal_month = prices.index[
            trade_index - 1
        ].to_period("M")

        if bool(risk_signals.get(signal_month, False)):
            reduction = 0.50 * weights[:3].sum()
            weights[:3] *= 0.50

            # Transfer removed equity exposure into SHY.
            weights[5] += reduction

        assert np.isclose(weights.sum(), 1.0)
        assert (weights >= 0).all()

        adjusted_targets[trade_index] = weights

    return adjusted_targets

logistic_targets = make_ml_trade_targets(logistic_results)
xgb_targets = make_ml_trade_targets(xgb_results)

strategies = {
    "Momentum baseline": historical,
    "Logistic overlay": price_fee_stream(
        gross_stream(prices, logistic_targets, "2005-10-03"),
        trade_bps=BASE_TRADING_BPS,
        management_annual=BASE_MANAGEMENT_FEE
    ),
    "XGBoost overlay": price_fee_stream(
        gross_stream(prices, xgb_targets, "2005-10-03"),
        trade_bps=BASE_TRADING_BPS,
        management_annual=BASE_MANAGEMENT_FEE
    )
}

# Compare on a common period. End at September 2026
# because October is only partially observed.
performance_rows = []

for name, portfolio in strategies.items():
    test_period = portfolio.loc[EVAL_START:EVAL_END]
    result = subset_stats(test_period)

    performance_rows.append({
        "Strategy": name,
        "Net CAGR": result["CAGR"],
        "SPY CAGR": result["SPYCAGR"],
        "Annual Volatility": result["AnnualVolatility"],
        "Sharpe": result["Sharpe0pctRF"],
        "Max Drawdown": result["MaxDrawdown"],
        "Alpha": result["AnnualizedAlpha0pctRF"],
        "Beta": result["BetaToSPY"]
    })

ml_portfolio_comparison = pd.DataFrame(performance_rows)

output_path = Path(
    "outputs/tables/ml_portfolio_backtest_comparison.csv"
)
output_path.parent.mkdir(parents=True, exist_ok=True)
ml_portfolio_comparison.to_csv(output_path, index=False)

display_results = ml_portfolio_comparison.copy()

for column in [
    "Net CAGR", "SPY CAGR", "Annual Volatility",
    "Max Drawdown", "Alpha"
]:
    display_results[column] = (
        display_results[column] * 100
    ).round(2)

display_results[["Sharpe", "Beta"]] = (
    display_results[["Sharpe", "Beta"]].round(3)
)

print("Evaluation period:", EVAL_START, "to", EVAL_END)
print("Results saved:", output_path.exists())
print("All strategies use the same trading and fee assumptions.")
print(display_results.to_string(index=False))


# --- Cumulative Performance ---
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

start = "2016-01-01"
end = "2026-09-30"

equity_curves = pd.DataFrame()

for name, portfolio in strategies.items():
    period = portfolio.loc[start:end]

    # Start each strategy with $1 at the evaluation beginning.
    equity_curves[name] = (
        1 + period["NetDailyReturn"]
    ).cumprod()

# Include the SPY buy-and-hold benchmark.
spy_period = historical.loc[start:end]

equity_curves["SPY buy-and-hold"] = (
    1 + spy_period["SPYDailyReturn"]
).cumprod()

fig, ax = plt.subplots(figsize=(11, 6))

for column in equity_curves.columns:
    ax.plot(
        equity_curves.index,
        equity_curves[column],
        label=column,
        linewidth=1.8
    )

ax.set_title(
    "Momentum vs. ML Risk Overlay vs. SPY (2016–2026)"
)
ax.set_xlabel("Date")
ax.set_ylabel("Portfolio Value (Initial $1)")
ax.legend()
ax.grid(alpha=0.3)

fig.tight_layout()

output_path = Path(
    "outputs/figures/ml_portfolio_equity_curves.png"
)
output_path.parent.mkdir(parents=True, exist_ok=True)

fig.savefig(output_path, dpi=180)
plt.close(fig)

print("Figure saved:", output_path.exists())
print("Ending portfolio values:")
print(equity_curves.tail(1).round(4).to_string())


assert len(ml_data) == 252 and len(logistic_results) == 128
assert logistic_results.index.equals(xgb_results.index)
assert np.allclose(
    ml_portfolio_comparison['SPY CAGR'].to_numpy(),
    ml_portfolio_comparison['SPY CAGR'].iloc[0],
)
assert Path('outputs/figures/ml_portfolio_equity_curves.png').exists()
print('All ML overlay checks passed.')

# --- Reproducibility summary ---
import sklearn
import xgboost

summary_lines = [
    'MSDS 451 — ML Risk Overlay',
    f'scikit-learn: {sklearn.__version__} | XGBoost: {xgboost.__version__}',
    f'Monthly training observations: {len(ml_data)}',
    f'Walk-forward predictions: {len(logistic_results)}',
    'Observed-price evaluation: 2016-01 through 2026-09',
    '',
    'Model metrics:',
    comparison.round(4).to_string(index=False),
    '',
    'Portfolio metrics (percent columns are decimal fractions):',
    ml_portfolio_comparison.round(6).to_string(index=False),
    '',
    'All ML overlay checks passed.',
]
summary_text = '\n'.join(summary_lines) + '\n'
log_file = Path('outputs/text/ML_Overlay_Execution_Summary.txt')
log_file.parent.mkdir(parents=True, exist_ok=True)
log_file.write_text(summary_text, encoding='utf-8')
print('ML output summary saved:', log_file.exists())
print('All ML overlay checks passed.')
