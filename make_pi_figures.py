import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = "/home/iot/edge_intelligence"
CSV = f"{BASE}/results/edge_inference_results.csv"
OUT = f"{BASE}/results/figures"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(CSV)

# 1. Fused anomaly-score distribution
if "fused_score" in df:
    plt.figure(figsize=(9, 5))
    plt.hist(df["fused_score"].dropna(), bins=40)
    plt.xlabel("Fused anomaly score")
    plt.ylabel("Number of windows")
    plt.title("Edge AI - Anomaly Score Distribution")
    plt.tight_layout()
    plt.savefig(f"{OUT}/01_anomaly_distribution.png", dpi=160)
    plt.close()

# 2. Fault predictions
if "fault_prediction" in df:
    counts = df["fault_prediction"].value_counts().sort_index()
    plt.figure(figsize=(7, 5))
    plt.bar(["Normal" if i == 0 else "Fault risk" for i in counts.index], counts.values)
    plt.ylabel("Number of windows")
    plt.title("Edge AI - Fault Prediction Counts")
    plt.tight_layout()
    plt.savefig(f"{OUT}/02_fault_counts.png", dpi=160)
    plt.close()

# 3. Predicted RUL distribution
if "predicted_RUL" in df:
    plt.figure(figsize=(9, 5))
    plt.hist(df["predicted_RUL"].dropna(), bins=40)
    plt.xlabel("Predicted RUL (cycles)")
    plt.ylabel("Number of windows")
    plt.title("Edge AI - Predicted RUL Distribution")
    plt.tight_layout()
    plt.savefig(f"{OUT}/03_rul_distribution.png", dpi=160)
    plt.close()

# 4. Fused score over cycle, for a selected engine
if {"cycle", "fused_score"}.issubset(df.columns):
    engine = df["engine_id"].iloc[0] if "engine_id" in df else None
    d = df[df["engine_id"] == engine] if engine is not None else df
    d = d.sort_values("cycle")
    plt.figure(figsize=(10, 5))
    plt.plot(d["cycle"], d["fused_score"], linewidth=1.2)
    plt.xlabel("Cycle")
    plt.ylabel("Fused anomaly score")
    plt.title(f"Edge AI - Fused Score by Cycle" + (f" (Engine {engine})" if engine is not None else ""))
    plt.tight_layout()
    plt.savefig(f"{OUT}/04_fused_score_by_cycle.png", dpi=160)
    plt.close()

print("Figures saved:", OUT)
for name in sorted(os.listdir(OUT)):
    if name.endswith(".png"):
        print(name)
