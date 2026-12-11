# Gradient Descent – Week 9 (Pattern Machine Learning)

Gradient descent for the one-parameter model **ŷ = w·x**, applied to my own data.

## Data

Days elapsed in November 2026 (x) vs. cumulative Glassdoor job-alert emails received (y), counted from my Gmail inbox in 5-day blocks.

| x (days) | y (emails, cumulative) |
|---|---|
| 5 | 45 |
| 10 | 80 |
| 20 | 161 |
| 30 | 245 |

## Results (w₀ = 0, η = 0.001)

- w₁ = 2.899
- w₂ = 4.765
- Final w = Σxy / Σx² = 11,595 / 1,425 ≈ **8.137** alert emails per day
- Prediction for 45 days: ≈ 366 emails

## Graphs

![Cost function J(θ)](graph1_cost.png)

![Data and prediction lines](graph2_lines.png)

## How to run

Requires Python with `numpy` and `matplotlib` (works in Google Colab):

```bash
python graficos.py
```

It prints w₁, w₂, the final w and the prediction, and saves both graphs as PNG files.
