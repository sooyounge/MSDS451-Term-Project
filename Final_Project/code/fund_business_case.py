"""Examine whether the proposed ETF strategy could support a fund business.

MSDS 451 final project, supplemental financial-modeling analysis.

This script reads the validated Checkpoint C result tables. It does not
re-estimate backtests, modify observations, or assert that illustrative costs
are actual fund expenses. The break-even calculations use *management-fee
revenue only*, so potential incentive-fee revenue is not assumed in advance.

Run from any working directory:
    python code/fund_business_case.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent.parent
TABLE_DIR = PROJECT_DIR / "outputs" / "tables"
TEXT_DIR = PROJECT_DIR / "outputs" / "text"

# Startup investment of $50,000 to $100,000 appears in the assignment.
# Annual fixed overhead and the amortization horizon are illustrative
# financial scenarios, NOT independently verified business quotes.
STARTUP_COSTS_USD = (50_000, 100_000)
ANNUAL_OVERHEAD_USD = (50_000, 100_000)
MANAGEMENT_FEE_RATES = (0.0025, 0.01, 0.02)
STARTUP_RECOVERY_YEARS = 5



def read_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the canonical Checkpoint C output tables."""
    historical = pd.read_csv(TABLE_DIR / "historical_performance_alpha_beta.csv")
    fees = pd.read_csv(TABLE_DIR / "fee_scenario_summary.csv")
    simulated = pd.read_csv(TABLE_DIR / "monte_carlo_long_horizon_paths.csv")

    assert len(historical) == 1, "Expected the PA3 full-period summary."
    assert len(fees) == 7, "Expected seven previously tested fee assumptions."
    assert len(simulated) == 160, "Expected 160 Monte Carlo scenarios."
    assert simulated["Scenario"].is_unique
    assert not fees.isna().any().any()
    return historical, fees, simulated



def calculate_break_even() -> pd.DataFrame:
    """Find AUM needed to recover fixed costs using management fees only.

    AUM * annual fee rate = annual overhead + startup cost / payback years.
    Incentive fees, variable expenses, market movements, and taxes are
    excluded, so this is a simplified minimum-revenue hurdle.
    """
    rows = []
    for annual_cost in ANNUAL_OVERHEAD_USD:
        for startup_cost in STARTUP_COSTS_USD:
            annual_startup_recovery = startup_cost / STARTUP_RECOVERY_YEARS
            required_revenue = annual_cost + annual_startup_recovery
            for fee_rate in MANAGEMENT_FEE_RATES:
                rows.append(
                    {
                        "AnnualOverheadUSD_assumed": annual_cost,
                        "StartupUSD_assumed": startup_cost,
                        "StartupRecoveryYears_assumed": STARTUP_RECOVERY_YEARS,
                        "ManagementFeeRate": fee_rate,
                        "AnnualRevenueTargetUSD": required_revenue,
                        "BreakEvenAUM_USD": required_revenue / fee_rate,
                    }
                )
    return pd.DataFrame(rows)



def build_fee_tradeoffs(fees: pd.DataFrame, simulated: pd.DataFrame) -> pd.DataFrame:
    """Compare investor net outcomes with the same simulated SPY benchmark.

    Percentages reflect conditional outcomes over the archived 160 paths, not
    future market probabilities. No AUM or investor demand is estimated here.
    """
    spy_median = simulated["SPYCAGR"].median()
    comparisons = fees.copy()
    comparisons["SPYMedianCAGR"] = spy_median
    comparisons["MedianCAGRGapVsSPY"] = comparisons["MedianCAGR"] - spy_median
    comparisons["Scenarios"] = len(simulated)
    return comparisons



def write_summary(
    historical: pd.DataFrame,
    tradeoffs: pd.DataFrame,
    break_even: pd.DataFrame,
) -> str:
    """Describe the assumptions and reproducible management recommendation."""
    full = historical.iloc[0]
    base = tradeoffs.loc[
        tradeoffs["FeeScenario"] == "Base 0.25% management"
    ].iloc[0]
    high = tradeoffs.loc[
        tradeoffs["FeeScenario"] == "2% management"
    ].iloc[0]

    lines = [
        "MSDS 451 FINAL PROJECT — FUND VIABILITY SCENARIOS",
        "Supplementary modeling exercise; not investment or business advice.",
        "",
        "OBSERVED HISTORICAL BACKTEST (Checkpoint C / PA3)",
        f"  Strategy after modeled costs, CAGR: {full['CAGR']:.2%}",
        f"  SPY buy-and-hold, same period CAGR: {full['SPYCAGR']:.2%}",
        f"  Strategy annual volatility: {full['AnnualVolatility']:.2%}",
        f"  Strategy maximum drawdown: {full['MaxDrawdown']:.2%}",
        "",
        "HYPOTHETICAL MARKET PATHS (160 Checkpoint C Monte Carlo scenarios)",
        f"  Base 0.25% management fee, median investor CAGR: {base['MedianCAGR']:.2%}",
        f"  Base fee, share of paths beating SPY: {base['ProbBeatSPY']:.1%}",
        f"  2% management fee, median investor CAGR: {high['MedianCAGR']:.2%}",
        f"  2% management fee, share of paths beating SPY: {high['ProbBeatSPY']:.1%}",
        "  These are conditional simulation frequencies, not forecast probabilities.",
        "",
        "FIRM CASH-FLOW HURDLE — ASSUMED, NOT OBSERVED OPERATING COSTS",
        "  Startup costs: $50k or $100k (course assignment illustration).",
        "  Annual overhead: $50k or $100k (hypothetical, for sensitivity only).",
        "  Startup capital recovered in five years, straight line (assumption).",
        "  AUM x annual management fee = overhead + startup/5.",
        "  Excludes variable operating costs, taxes, market moves and incentive fees.",
    ]
    for fee in MANAGEMENT_FEE_RATES:
        subset = break_even.loc[break_even["ManagementFeeRate"] == fee]
        lo = subset["BreakEvenAUM_USD"].min()
        hi = subset["BreakEvenAUM_USD"].max()
        lines.append(f"  Fee {fee:.2%}: required AUM ${lo / 1e6:.1f}m to ${hi / 1e6:.1f}m")

    lines.extend(
        [
            "",
            "RECOMMENDATION",
            "  Do not recommend launching a high-fee fund based on these results.",
            "  The tested strategy improves some risk metrics but underperformed",
            "  SPY on full-sample CAGR and most generated paths. Higher fees",
            "  further reduce investor returns. Treat it as a research prototype",
            "  pending independent validation, operating-cost quotes and client demand.",
            "  No outside capital was committed or marketed in this project.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Recreate both tables and the text output from checkpoint results."""
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    TEXT_DIR.mkdir(parents=True, exist_ok=True)
    historical, fees, simulated = read_inputs()
    break_even = calculate_break_even()
    tradeoffs = build_fee_tradeoffs(fees, simulated)

    assert abs(historical.loc[0, "CAGR"] - 0.092078) < 0.00001
    assert abs(simulated["CAGR"].median() - 0.050065) < 0.00001
    assert abs(tradeoffs.loc[0, "ProbBeatSPY"] - 0.33125) < 1e-7

    break_even.to_csv(TABLE_DIR / "fund_break_even_scenarios.csv", index=False)
    tradeoffs.to_csv(TABLE_DIR / "investor_fee_tradeoffs.csv", index=False)
    summary = write_summary(historical, tradeoffs, break_even)
    (TEXT_DIR / "fund_viability_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print("Financial-modeling checks passed.")


if __name__ == "__main__":
    main()
