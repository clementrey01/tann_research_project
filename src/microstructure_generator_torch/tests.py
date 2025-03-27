import torch
import matplotlib.pyplot as plt

fig, ax = plt.subplots(1, 1)

mean = 0.07
std = 0.02

# Scale parameter to get desired mean
# candidate_radii = torch.empty(num_estimate)
# candidate_radii.log_normal_(scale, sig)
# phi = torch.sqrt(torch.tensor(std**2) + torch.tensor(mean**2))
# mu = torch.log(torch.tensor(mean**2) / phi)
# sigma = torch.sqrt(torch.log(phi**2 / torch.tensor(mean**2)))
# samples = torch.distributions.LogNormal(mu, sigma).sample((10000000,))
# print(samples.mean())
# print(samples.std())
# samples = torch.empty(0, device="cpu")

# while samples.numel() < 10000000:
#     batch = torch.distributions.Normal(mean, std).sample((10000000,)).to("cpu")
#     valid = batch[(batch >= 0.02) & (batch <= 0.1)]
#     samples = torch.cat((samples, valid), dim=0)
# samples = samples[:10000000]
# print(samples.mean())
# print(samples.std())
# samples = torch.distributions.Uniform(0.05, 0.1).sample((10000000,)).to("cuda:0")
custom_radii = torch.tensor([0.03, 0.05, 0.08], device="cpu")
custom_probs = torch.tensor([0.25, 0.5, 0.25], device="cpu")

# Normalize probabilities to sum to 1 (just in case they don't already)
custom_probs /= custom_probs.sum()

# Generate indices from custom distribution
indices = torch.multinomial(custom_probs, 10000000, replacement=True)

# Sample corresponding radii using the indices
candidate_radii = custom_radii[indices]
# Définition de l'axe des x en prenant en compte la moyenne et l'écart type
x = torch.linspace(0.02, 0.15, 20, dtype=torch.float32)

# Génération de la distribution normale théorique avec loc et scale
# ax.plot(x, candidate_radii, "r-", lw=2, alpha=0.6, label="Normal PDF")

ax.hist(
    torch.Tensor.cpu(candidate_radii),
    density=True,
    bins="auto",
    histtype="stepfilled",
    alpha=0.2,
    label="Empirical",
)

ax.set_xlim([x[0], x[-1]])
ax.legend(loc="best", frameon=False)
plt.show()