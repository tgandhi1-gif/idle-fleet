"""Where Trucks Go to Wait - find idle hotspots in GPS pings."""
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

rng = np.random.default_rng(9)
depots = np.array([[0.2, 0.3], [0.7, 0.6], [0.5, 0.1]])

pings = []
for _ in range(6000):
    if rng.random() < 0.45:
        d = depots[rng.integers(len(depots))]
        pings.append(d + rng.normal(0, 0.01, 2))
    else:
        pings.append(rng.random(2))
pings = np.array(pings)

db = DBSCAN(eps=0.02, min_samples=40).fit(pings)
labels = db.labels_
idle = labels >= 0
idle_hours = idle.sum() * (8 / 6000) * 100

print(f"Idle clusters found: {labels.max() + 1}")
print(f"Estimated idle hours locked in those lots: {idle_hours:,.0f}")

os.makedirs("outputs", exist_ok=True)
plt.figure(figsize=(7, 7))
plt.scatter(pings[~idle, 0], pings[~idle, 1], s=4, color="#cfc4ba", label="moving")
plt.scatter(pings[idle, 0], pings[idle, 1], s=8, color="#ff6a3d", label="idle hotspot")
plt.legend()
plt.title("Where the fleet actually waits")
plt.tight_layout()
plt.savefig("outputs/idle_fleet.png", dpi=120)
print("Saved outputs/idle_fleet.png")
