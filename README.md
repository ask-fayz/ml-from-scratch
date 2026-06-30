# ML From Scratch

Core machine learning algorithms implemented from scratch in **NumPy** — no scikit-learn, no shortcuts. Each implementation is checked against scikit-learn's version on a real dataset to prove it's correct.

The goal isn't to replace `sklearn`. It's to understand what happens *inside* `.fit()` — the loss functions, the gradients, the splitting criteria, the geometry — well enough to derive and debug them. If I can implement it, I understand it.

---

## Why this repo exists

It's easy to call `model.fit(X, y)` and get a number. It's much harder to write the gradient yourself and figure out why your loss isn't going down. This repo is the second thing. Every algorithm here is built up from the math, then validated against the reference implementation so the understanding is grounded, not assumed.

---

## What's implemented

| Algorithm | Module | From scratch | Verified vs. sklearn | Notebook |
|---|---|:---:|:---:|---|
| Linear Regression (closed-form + gradient descent) | `src/linear_regression.py` | ✅ | ✅ | [notebook](notebooks/linear_regression.ipynb) |
| Logistic Regression | `src/logistic_regression.py` | ✅ | ✅ | [notebook](notebooks/logistic_regression.ipynb) |
| K-Nearest Neighbors | `src/knn.py` | ⬜ | ⬜ | — |
| Decision Tree | `src/decision_tree.py` | ⬜ | ⬜ | — |
| K-Means | `src/kmeans.py` | ⬜ | ⬜ | — |
| PCA | `src/pca.py` | ⬜ | ⬜ | — |

> Status is updated as I work through the algorithms. ✅ = done and verified, ⬜ = planned.

---

## How correctness is verified

Each algorithm comes with a notebook that:

1. Trains **my implementation** and the **scikit-learn** equivalent on the same dataset.
2. Compares them on the metric that matters (MSE / accuracy / inertia / explained variance).
3. Visualizes the result — decision boundary, fitted line, cluster assignment, or learning curve.

The bar is simple: my version should match sklearn within a small tolerance. If it doesn't, the math is wrong and it gets fixed before the box is ticked.

---

## Repository structure

```
ml-from-scratch/
├── README.md
├── requirements.txt
├── src/                  # the implementations (importable, tested)
│   ├── linear_regression.py
│   ├── logistic_regression.py
│   ├── knn.py
│   └── ...
├── notebooks/            # one per algorithm: derivation, demo, sklearn comparison
│   ├── linear_regression.ipynb
│   └── ...
└── tests/                # sanity checks against sklearn on toy data
```

Each module is plain, dependency-light NumPy with a familiar `fit` / `predict` interface, so it reads the way sklearn does and can be dropped into a notebook in one line.

---

## Quick start

```bash
git clone https://github.com/<your-username>/ml-from-scratch.git
cd ml-from-scratch
pip install -r requirements.txt
```

```python
from src.linear_regression import LinearRegression

model = LinearRegression(method="gradient_descent", lr=0.01, n_iters=1000)
model.fit(X_train, y_train)
preds = model.predict(X_test)
```

Or open any notebook in `notebooks/` to see the algorithm, the math behind it, and the head-to-head comparison with scikit-learn.

---

## Tech stack

NumPy for the math, Matplotlib for the visualizations, scikit-learn **only** as a reference to check correctness against, Jupyter for the notebooks.

---

## What I learned

Short notes per algorithm on the thing that wasn't obvious until I implemented it — e.g. why the logistic-regression gradient looks almost identical to the linear one, why feature scaling makes or breaks gradient descent, what the decision-tree split criterion is actually optimizing. *(Filled in as each one lands.)*

---

## Roadmap

- [ ] Finish the six core algorithms above
- [ ] Add gradient descent variants (SGD, mini-batch) with a convergence comparison
- [ ] Add L1 / L2 regularization to the linear models
- [ ] Add a small gradient-boosted-trees loop to show how boosting builds on simple trees
- [ ] Unit tests for every module

---

## Notes & limitations

These are built for clarity and learning, not production speed — they favor readable math over vectorized performance, and they don't handle every edge case scikit-learn does. That's the intended trade-off: the point is to see the mechanism clearly.
