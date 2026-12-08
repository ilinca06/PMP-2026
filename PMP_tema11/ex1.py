import numpy as np
import matplotlib.pyplot as plt
import pymc as pm
import arviz as az

def hdi(samples, prob=0.95):
    x = np.sort(samples)
    m = int(prob * len(x))
    i = np.argmin(x[m:] - x[:len(x) - m])
    return x[i], x[i + m]

# datele din tabel
n = np.array([100, 120, 150, 90, 200, 110, 130])
k = np.array([10, 15, 20, 5, 25, 12, 18])
frecvente = k / n

# a) modelul PyMC
with pm.Model() as model:
    p = pm.Beta("p", alpha=2, beta=2, shape=7)
    p_mean = pm.Deterministic("p_mean", pm.math.sum(p) / 7)
    p_w = pm.Deterministic("p_w", pm.math.sum(n * p) / np.sum(n))

    K = pm.Binomial("K", n=n, p=p, observed=k)
    idata = pm.sample(2000, tune=1000, chains=4, cores=1, random_seed=42)

# e) predictia posterioara pentru ziua 7 (index 6), cu 150 vizitatori noi
with model:
    k_nou = pm.Binomial("k_nou", n=150, p=p[6])
    ppc = pm.sample_posterior_predictive(idata, var_names=["k_nou"], random_seed=42)

print(az.summary(idata, var_names=["p", "p_mean", "p_w"], ci_prob=0.95))

# extragem esantioanele
p_s = idata.posterior["p"].values.reshape(-1, 7)
p_mean_s = idata.posterior["p_mean"].values.flatten()
p_w_s = idata.posterior["p_w"].values.flatten()
k_nou_s = ppc.posterior_predictive["k_nou"].values.flatten()

# b) si c) medii, HDI 95%, comparatie cu k/n si verificare exacta Beta-Binomial
print("\nZiua | k/n    | Media PyMC | Exact Beta | HDI 95%")
for i in range(7):
    med = np.mean(p_s[:, i])
    exact = (2 + k[i]) / (4 + n[i])
    lo, hi = hdi(p_s[:, i])
    print(f"  {i+1}  | {frecvente[i]:.4f} | {med:.4f}     | {exact:.4f}     | [{lo:.4f}, {hi:.4f}]")

lo_m, hi_m = hdi(p_mean_s)
lo_w, hi_w = hdi(p_w_s)
print(f"\np_mean: media = {np.mean(p_mean_s):.4f}, HDI 95% = [{lo_m:.4f}, {hi_m:.4f}]")
print(f"p_w:    media = {np.mean(p_w_s):.4f}, HDI 95% = [{lo_w:.4f}, {hi_w:.4f}]")

# c) probabilitatea ca ziua 4 (index 3) sa aiba cea mai mica rata
prob_z4_min = np.mean(np.argmin(p_s, axis=1) == 3)
print(f"\nP(ziua 4 cea mai mica rata) = {prob_z4_min:.4f}")

# e) probabilitatea de cel putin 20 achizitii
prob_20 = np.mean(k_nou_s >= 20)
lo_k, hi_k = hdi(k_nou_s)
print(f"\nPredictie ziua 7 (n=150): media = {np.mean(k_nou_s):.2f}, HDI 95% = [{lo_k}, {hi_k}]")
print(f"P(K_nou >= 20) = {prob_20:.4f}")

# Grafic 1 (b): distributiile a posteriori pentru p_1..p_7 si p_mean
fig, axes = plt.subplots(2, 4, figsize=(14, 6))
axes = axes.flatten()
for i in range(7):
    axes[i].hist(p_s[:, i], bins=35, density=True, alpha=0.7)
    axes[i].axvline(np.mean(p_s[:, i]), color="red", linestyle="--", label="media")
    axes[i].axvline(frecvente[i], color="orange", linestyle=":", label="k/n")
    axes[i].set_title(f"Ziua {i+1}")
    axes[i].legend(fontsize=8)

axes[7].hist(p_mean_s, bins=35, density=True, color="green", alpha=0.7)
axes[7].axvline(np.mean(p_mean_s), color="red", linestyle="--")
axes[7].set_title("p_mean")
plt.tight_layout()
plt.savefig("ex1_rate_zilnice.png", dpi=150)
plt.show()

# Grafic 2 (d): p_mean vs p_w
plt.figure(figsize=(8, 4))
plt.hist(p_mean_s, bins=40, density=True, alpha=0.5, label="p_mean")
plt.hist(p_w_s, bins=40, density=True, alpha=0.5, label="p_w (ponderat)")
plt.title("Comparatie p_mean vs p_w")
plt.xlabel("Rata de conversie")
plt.legend()
plt.tight_layout()
plt.savefig("ex1_pmean_pw.png", dpi=150)
plt.show()

# Grafic 3 (e): distributia predictiva pentru ziua 7
vals, cnt = np.unique(k_nou_s, return_counts=True)
plt.figure(figsize=(8, 4))
plt.bar(vals, cnt / len(k_nou_s), alpha=0.75)
plt.axvline(19.5, color="red", linestyle="--", label=f"K >= 20 ({prob_20*100:.1f}%)")
plt.title("Predictie achizitii pentru 150 vizitatori noi (ziua 7)")
plt.xlabel("Numar achizitii")
plt.ylabel("Probabilitate")
plt.legend()
plt.tight_layout()
plt.savefig("ex1_predictiv.png", dpi=150)
plt.show()