import pandas as pd

df = pd.read_csv("report/data/eval_results.csv")

# Normalize by max possible advantage per scenario
max_adv = {"Grocery": 1.0, "Island": 100.0, "Trade": 1.0}
df["norm_advantage"] = df.apply(lambda r: (r["advantage"] or 0) / max_adv[r["scenario"]], axis=1)

# Per scenario breakdown for baseline
print("=== BASELINE per scenario (normalized) ===")
baseline = df[df["config"] == "baseline"]
for s in ["Grocery", "Island", "Trade"]:
    rows = baseline[baseline["scenario"] == s]
    raw = rows["advantage"].mean()
    norm = rows["norm_advantage"].mean()
    agr = rows["agreement"].mean()
    print(f"  {s:10s}  raw_adv={raw:.3f}  norm={norm:.1%}  agreement={agr:.0%}")

print()
print("=== ALL CONFIGS normalized (advantage as % of max possible) ===")
summary = df.groupby("config").agg(
    norm_advantage=("norm_advantage", "mean"),
    agreement=("agreement", "mean"),
    raw_advantage=("advantage", "mean"),
).sort_values("norm_advantage", ascending=False)

pd.set_option("display.float_format", "{:.4f}".format)
print(summary.head(20).to_string())

print()
print("=== PER SCENARIO x CONFIG (normalized advantage %) ===")
pivot = df.pivot_table(index="config", columns="scenario", values="norm_advantage", aggfunc="mean")
pivot["mean"] = pivot.mean(axis=1)
pivot = pivot.sort_values("mean", ascending=False)
pd.set_option("display.float_format", "{:.1%}".format)
print(pivot.head(15).to_string())
