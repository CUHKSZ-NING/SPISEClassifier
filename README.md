# Sparse Projection Infinite Selection Ensemble (SPISE)

SPISE tackles binary classification when the positive class is underrepresented. It uses random sparse projections and feature selection to construct candidate subsets, ranks balanced subsets with a graph-based selection method, and aggregates the classifiers trained on the selected subsets.

**Paper** · [Sparse projection infinite selection ensemble for imbalanced classification](https://doi.org/10.1016/j.knosys.2022.110246) · *Knowledge-Based Systems*, 2023

## Installation

Install directly from GitHub.

```bash
python -m pip install 'spise-classifier[examples] @ git+https://github.com/CUHKSZ-NING/SPISEClassifier.git'
```

For a local checkout, run this command from the repository root.

```bash
python -m pip install '.[examples]'
```

## Quickstart

```python
import random

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from spise import SPISEClassifier

random.seed(7)
np.random.seed(7)

X, y = make_classification(
    n_samples=240, n_features=8, n_informative=5,
    weights=[0.75, 0.25], random_state=7,
)
X_train, X_test, y_train, _ = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=7,
)
model = SPISEClassifier(
    base_estimator=DecisionTreeClassifier(max_depth=4, random_state=7),
    n_estimators=3, n_subsets=2,
)
model.fit(X_train, y_train)

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)
print(predictions.shape, probabilities.shape)
```

Existing scripts can still use `from SPISEClassifier import SPISEClassifier`.

## Inputs and outputs

- `X` is a dense numeric array of shape `(n_samples, n_features)`. Use at least `n_entries` features.
- `y` is a one-dimensional array with `0` for the majority class and `1` for the minority class.
- `predict(X)` returns a one-dimensional array of class labels. `predict_proba(X)` returns an array of shape `(n_samples, 2)` with columns for classes `0` and `1`.
- `base_estimator` must implement `fit` and `predict_proba`. `n_estimators` controls the number of rounds, `n_subsets` the subsets selected per round, and `n_entries` the number of nonzero entries per projection column.

## Reproducing the paper

The repository includes the [classifier](SPISEClassifier.py) and [graph-based subset selection](infinite_selection.py). The paper documents the benchmark datasets and settings. The `requirements.txt` file records the legacy NumPy and SciPy pins. The installation commands above use the package's current dependencies.

## Citation

```bibtex
@article{ning2023spise,
  title = {Sparse projection infinite selection ensemble for imbalanced classification},
  author = {Ning, Zhihan and Jiang, Zhixing and Zhang, David},
  journal = {Knowledge-Based Systems},
  year = {2023},
  volume = {262},
  pages = {110246},
  doi = {10.1016/j.knosys.2022.110246}
}
```
