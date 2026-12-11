# Gradient descent - Week 9 (Vieri Ocrospoma)
# Runs in Google Colab or any Python with numpy + matplotlib.
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"

# Data: days elapsed (x) vs cumulative Glassdoor job-alert emails (y), Nov 2026
x = np.array([5, 10, 20, 30], dtype=float)
y = np.array([45, 80, 161, 245], dtype=float)
m = len(x)
eta = 0.001  # learning rate


def J(theta):
    """Cost function J(theta) = 1/(2m) * sum((theta*x - y)^2)."""
    return ((theta * x - y) ** 2).sum() / (2 * m)


def gradient(theta):
    """dJ/dtheta = 1/m * sum((theta*x - y) * x)."""
    return ((theta * x - y) * x).mean()


# Gradient descent from w0 = 0
w = 0.0
path = [w]
for k in range(1, 8):
    g = gradient(w)
    w = w - eta * g
    path.append(w)
    if k <= 2:
        print(f"Iteration {k}: gradient = {g:.2f}, w{k} = {w:.3f}")

w1, w2 = path[1], path[2]
w_final = (x * y).sum() / (x * x).sum()
print(f"Final w = sum(xy)/sum(x^2) = {w_final:.3f}")
print(f"Prediction for 45 days: {45 * w_final:.0f} emails")

# Graph 1: cost function curve J(theta) and the steps toward the minimum
th = np.linspace(-0.5, 16.8, 400)
plt.figure(figsize=(8, 4.6))
plt.plot(th, [J(t) for t in th], color="black", lw=2, label="J(θ)")
steps = np.array(path)
plt.plot(steps, [J(t) for t in steps], "o-", color="#257de0", label="θ after each update (η = 0.001)")
for k in range(4):
    plt.annotate(f"θ{k} = {steps[k]:.2f}", (steps[k], J(steps[k])),
                 xytext=(6, 4), textcoords="offset points")
plt.axvline(w_final, color="gray", ls=":", label=f"minimum θ* = {w_final:.2f}")
plt.xlabel("θ (alert emails per day)")
plt.ylabel("Cost J(θ)")
plt.title("Cost function and gradient descent steps")
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("graph1_cost.png", dpi=300)
plt.show()

# Graph 2: data and prediction lines
xx = np.linspace(0, 35, 50)
plt.figure(figsize=(8, 4.6))
plt.plot(xx, w1 * xx, "--", color="#a9c8ee", lw=2, label=f"w1 = {w1:.3f} (iteration 1)")
plt.plot(xx, w2 * xx, "--", color="#5b9be3", lw=2, label=f"w2 = {w2:.3f} (iteration 2)")
plt.plot(xx, w_final * xx, color="#1a5cad", lw=2, label=f"final w = {w_final:.3f}")
plt.scatter(x, y, color="#f47230", zorder=3, label="My data")
plt.xlim(0, 35)
plt.ylim(0, 300)
plt.xlabel("Days elapsed in November 2026, x (days)")
plt.ylabel("Alert emails received, y")
plt.title("Data and prediction lines")
plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2, frameon=False)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("graph2_lines.png", dpi=300)
plt.show()
