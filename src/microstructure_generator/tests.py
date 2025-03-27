from scipy.stats import norm, lognorm
import numpy as np
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 1)

mean = 0.07
std = 0.02
domain = [1.0, 1.0]
porosity = 0.3
t_s_v = np.prod(domain) * porosity

num_estimate = int(t_s_v / (np.pi * mean**2) * 2)

# Définition de l'axe des x en prenant en compte la moyenne et l'écart type
x = np.linspace(
    norm.ppf(0.01, loc=mean, scale=std), norm.ppf(0.99, loc=mean, scale=std), 100
)

# Génération de la distribution normale théorique avec loc et scale
ax.plot(x, norm.pdf(x, loc=mean, scale=std), "r-", lw=2, alpha=0.6, label="Normal PDF")

# Génération d'échantillons et histogramme
r = norm.rvs(loc=mean, scale=std, size=200 * num_estimate)

ax.hist(
    r, density=True, bins="auto", histtype="stepfilled", alpha=0.2, label="Empirical"
)

ax.set_xlim([x[0], x[-1]])
ax.legend(loc="best", frameon=False)
plt.show()
