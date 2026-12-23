"""Create synthetic batch records with known (planted) causes of rejects."""
import os
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 2000
temp = rng.normal(200, 8, n).round(1)
pressure = rng.normal(50, 5, n).round(1)
speed = rng.normal(100, 10, n).round(1)
lot = rng.choice(["L1", "L2", "L3", "L4"], n, p=[.3, .3, .2, .2])
# Trap: Ravi usually gets lot L3, so he only LOOKS guilty
operator = np.where(
    lot == "L3",
    rng.choice(["Ravi", "Asha", "Imran", "Neha"], n, p=[.7, .1, .1, .1]),
    rng.choice(["Ravi", "Asha", "Imran", "Neha"], n, p=[.1, .3, .3, .3]))
units = rng.integers(300, 800, n)

logit = (-3.8
         + 0.8 * (temp > 208)                        # cause 1: high temperature
         + 0.7 * (lot == "L3")                       # cause 2: bad material lot
         + 0.9 * ((pressure < 46) & (speed > 105))   # cause 3: interaction
         + rng.normal(0, 0.2, n))                    # unexplained noise
rejects = rng.binomial(units, 1 / (1 + np.exp(-logit)))

os.makedirs("data", exist_ok=True)
pd.DataFrame(dict(temperature=temp, pressure=pressure, speed=speed,
                  operator=operator, lot=lot, units=units,
                  rejects=rejects)).to_csv("data/batches.csv", index=False)
print("Saved data/batches.csv")
