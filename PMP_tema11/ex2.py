import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pymc as pm
import arviz as az

def hdi(x, prob=0.95):
    x = np.sort(x)
    m = int(prob * len(x))
    i = np.argmin(x[m:] - x[:len(x) - m])
    return x[i], x[i + m]

# citire date
df = pd.read_csv("traffic.csv")
t = df["minute"].values
y = df["nb. of cars"].values

# a) grafic date observate
plt.figure(figsize=(10, 4))
plt.plot(t, y, color="gray", linewidth=0.8)
plt.title("Trafic observat (4:00 - 24:00)")
plt.xlabel("Minute de la 4:00")
plt.ylabel("Masini / minut")
plt.savefig("ex2_trafic.png")
plt.show()

# a) model PyMC (prior exponential cu media = media datelor)
with pm.Model() as model:
    lam = pm.Exponential("lam", lam=1 / y.mean(), shape=5)

    tau1 = pm.DiscreteUniform("tau1", lower=155, upper=205)
    tau2 = pm.DiscreteUniform("tau2", lower=215, upper=265)
    tau3 = pm.DiscreteUniform("tau3", lower=695, upper=745)
    tau4 = pm.DiscreteUniform("tau4", lower=875, upper=925)

    lam_t = pm.Deterministic(
        "lam_t",
        pm.math.switch(
            t < tau1, lam[0],
            pm.math.switch(
                t < tau2, lam[1],
                pm.math.switch(
                    t < tau3, lam[2],
                    pm.math.switch(t < tau4, lam[3], lam[4])
                )
            )
        )
    )

    obs = pm.Poisson("obs", mu=lam_t, observed=y)

    idata = pm.sample(2000, tune=1000, chains=4, cores=1, random_seed=42)
    ppc = pm.sample_posterior_predictive(idata, random_seed=42)

print(az.summary(idata, var_names=["lam", "tau1", "tau2", "tau3", "tau4"], ci_prob=0.95))

# b) modurile pentru tau (in ore si minute) + mod, medie, HDI 95% pentru lambda
print("\nMomente de schimbare (mod):")
for i in range(1, 5):
    ts = idata.posterior[f"tau{i}"].values.flatten()
    vals, cnt = np.unique(ts, return_counts=True)
    mod_t = int(vals[np.argmax(cnt)])
    ora = 4 + mod_t // 60
    minut = mod_t % 60
    print(f"tau{i} = {mod_t} min -> {ora:02d}:{minut:02d}")

lam_s = idata.posterior["lam"].values.reshape(-1, 5)
print("\nRate lambda (mod, medie, HDI 95%):")
for j in range(5):
    cnt, edges = np.histogram(lam_s[:, j], bins=50)
    idx = np.argmax(cnt)
    mod_l = (edges[idx] + edges[idx + 1]) / 2
    lo, hi = hdi(lam_s[:, j])
    print(f"lam{j+1}: mod={mod_l:.2f}, medie={lam_s[:, j].mean():.2f}, HDI=[{lo:.2f}, {hi:.2f}]")

# c) probabilitatea sensului anticipat
cond = (
    (lam_s[:, 1] > lam_s[:, 0]) &
    (lam_s[:, 2] < lam_s[:, 1]) &
    (lam_s[:, 3] > lam_s[:, 2]) &
    (lam_s[:, 4] < lam_s[:, 3])
)
print(f"\nP(sens anticipat) = {cond.mean():.4f}")

# d) evolutia lambda(t) si banda HDI 95%
lam_t_s = idata.posterior["lam_t"].values.reshape(-1, len(t))
lam_t_med = lam_t_s.mean(axis=0)
lam_lo = [hdi(lam_t_s[:, k])[0] for k in range(len(t))]
lam_hi = [hdi(lam_t_s[:, k])[1] for k in range(len(t))]

plt.figure(figsize=(10, 4))
plt.plot(t, y, color="gray", alpha=0.4, linewidth=0.7, label="Date observate")
plt.plot(t, lam_t_med, color="red", linewidth=2, label="Media lambda(t)")
plt.fill_between(t, lam_lo, lam_hi, color="red", alpha=0.25, label="HDI 95%")
plt.title("Evolutia intensitatii traficului lambda(t)")
plt.xlabel("Minute de la 4:00")
plt.ylabel("Masini / minut")
plt.legend()
plt.savefig("ex2_lambda.png")
plt.show()

# e) predictie a posteriori vs date observate
y_pred = ppc.posterior_predictive["obs"].values.reshape(-1, len(t))
y_med = y_pred.mean(axis=0)
y_lo = np.percentile(y_pred, 2.5, axis=0)
y_hi = np.percentile(y_pred, 97.5, axis=0)

in_int = np.mean((y >= y_lo) & (y <= y_hi))
print(f"\nObservatii in intervalul predictiv 95%: {in_int*100:.2f}%")
print(f"Media obs={y.mean():.2f}, sim={y_pred.mean():.2f} | Std obs={y.std():.2f}, sim={y_pred.std():.2f}")

plt.figure(figsize=(10, 4))
plt.fill_between(t, y_lo, y_hi, color="teal", alpha=0.25, label="Interval predictiv 95%")
plt.plot(t, y, color="black", alpha=0.5, linewidth=0.7, label="Date observate")
plt.plot(t, y_med, color="teal", linestyle="--", label="Media predictiva")
plt.title("Predictie a posteriori vs date observate")
plt.xlabel("Minute de la 4:00")
plt.ylabel("Masini / minut")
plt.legend()
plt.savefig("ex2_predictiv.png")
plt.show()