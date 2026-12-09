import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

input_file = Path("data/processed/week6/cash_flow_forecast_30_60_90.csv")
output_file = Path("reports/week6/figures/InvoiceIQ_Week6_Cash_Flow_Forecast.png")

df = pd.read_csv(input_file)

scenario_order = ["WORST_CASE", "BASE_CASE", "BEST_CASE"]
horizons = [30, 60, 90]

fig, axes = plt.subplots(1, 3, figsize=(19, 6))

for ax, horizon in zip(axes, horizons):
    subset = df[df["horizon_days"] == horizon].copy()

    pivot = subset.pivot(
        index="currency",
        columns="scenario",
        values="expected_collection_amount"
    )

    pivot = pivot[scenario_order] / 1_000_000

    pivot.plot(
        kind="bar",
        ax=ax,
        width=0.78
    )

    ax.set_title(f"{horizon}-Day Forecast")
    ax.set_xlabel("Currency")
    ax.set_ylabel("Expected Collection (Millions)")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(
        ["Worst Case", "Base Case", "Best Case"],
        title="Scenario"
    )

fig.suptitle(
    "InvoiceIQ - Cash Flow Forecast by Currency and Scenario",
    fontsize=15,
    fontweight="bold"
)

fig.text(
    0.5,
    0.01,
    "Snapshot: 01 Mar 2026 | Currency amounts are shown separately, not converted.",
    ha="center",
    fontsize=9
)

plt.tight_layout(rect=[0, 0.04, 1, 0.93])

output_file.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output_file, dpi=200, bbox_inches="tight")
plt.close(fig)

print("FORECAST CHART CREATED SUCCESSFULLY")
print("Saved at:", output_file.resolve())
print("File size (KB):", round(output_file.stat().st_size / 1024, 2))
