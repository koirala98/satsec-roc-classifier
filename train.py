import numpy as np, json, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, auc, classification_report
from sklearn.ensemble import RandomForestClassifier

rng = np.random.default_rng(42)

def synth(n=5000, attack_rate=0.1):
    # features: [velocity, altitude, dV, dAlt]
    v = 7.66 + 0.02 * rng.normal(size=n)
    a = 400.0 + 0.8 * rng.normal(size=n)
    dv = np.r_[0, np.abs(np.diff(v))]
    da = np.r_[0, np.abs(np.diff(a))]
    X = np.c_[v, a, dv, da]
    y = rng.random(n) < attack_rate
    # inject anomalies on y==1
    X[y,2] += 0.2 + 0.3*rng.random(np.sum(y))   # big dV
    X[y,3] += 5.0 + 8.0*rng.random(np.sum(y))   # big dAlt
    return X, y.astype(int)

X, y = synth()
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(Xtr, ytr)

probs = clf.predict_proba(Xte)[:,1]
fpr, tpr, thr = roc_curve(yte, probs)
roc_auc = auc(fpr, tpr)

print("AUC:", roc_auc)
print(classification_report(yte, (probs>0.5).astype(int)))

# Save metrics
import os, json
os.makedirs("out", exist_ok=True)
with open("out/metrics.json","w") as f:
    json.dump({"auc": float(roc_auc)}, f, indent=2)

# Plot ROC
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC — Anomaly Classifier")
plt.legend(loc="lower right")
plt.tight_layout()
plt.savefig("out/roc.png")
