"""The SVM trainer (``training/docs/family-svm.md`` sections 3 to 7).

It standardizes the features with the training set's mean and scale, fits
scikit-learn's ``SVC`` (libsvm) with probability calibration, and takes the
fitted arrays into the library's ``SvmModel``. Every probability it reports
comes from the library's ``SvmClassifier`` built from those arrays, so the
metrics describe what inference computes.
"""

from __future__ import annotations

import json
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from wand_core import normalize
from wand_core.casing import camel_keys
from wand_core.classifiers.svm import (
    ARRAY_NAMES,
    ARRAYS_FILE,
    FAMILY,
    MODEL_FILE,
    MODEL_FORMAT_VERSION,
    SvmClassifier,
    SvmModel,
)
from wand_train.trainers.base import Hyperparameter, Trainer

PROBABILITY_FOLDS = 5
"""Internal to libsvm's probability calibration; fixed, not settable."""


class SvmTrainer(Trainer):
    """Trains a one-vs-one SVM with Platt scaling (family ``svm``)."""

    family = FAMILY
    hyperparameter_specs = (
        Hyperparameter("kernel", "choice", "rbf", choices=("rbf", "linear")),
        Hyperparameter("c", "float", 1.0, minimum=0.0001, maximum=10000.0),
        Hyperparameter(
            "gamma_scale", "float", 1.0, minimum=0.0001, maximum=1000.0
        ),
        Hyperparameter(
            "class_weight", "choice", "none", choices=("none", "balanced")
        ),
        Hyperparameter(
            "tolerance", "float", 0.001, minimum=0.000001, maximum=0.1
        ),
    )
    iteration_cap: ClassVar[int] = 1_000_000
    """Solver iterations per pairwise classifier; a test may lower it."""
    cache_megabytes: ClassVar[int] = 500

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        hyperparameters: dict[str, Any],
        seed: int,
    ) -> None:
        if len(self.labels) < 2:
            raise ValueError(
                "an SVM needs at least two labels in the training set "
                f"(got {len(self.labels)})"
            )
        features = np.asarray(features, dtype=float)
        feature_mean = features.mean(axis=0)
        feature_scale = features.std(axis=0)
        feature_scale[feature_scale == 0] = 1.0
        standardized = (features - feature_mean) / feature_scale
        gamma = hyperparameters["gamma_scale"] / features.shape[1]

        solver = self._fit_solver(
            standardized, np.asarray(labels), hyperparameters, gamma, seed
        )
        if tuple(str(label) for label in solver.classes_) != self.labels:
            raise RuntimeError(
                "the solver ordered the labels differently from the trainer"
            )
        self.solver = solver  # kept for inspection; never used to predict
        self.model = self._extract(solver, feature_mean, feature_scale)
        self.classifier = SvmClassifier(
            self.model,
            self.labels,
            normalize.settings()["points"],
        )
        self.training_count = len(features)
        iterations = np.asarray(solver.n_iter_)
        self.converged = bool((iterations < self.iteration_cap).all())

    def _fit_solver(
        self,
        standardized: np.ndarray,
        labels: np.ndarray,
        hyperparameters: dict[str, Any],
        gamma: float,
        seed: int,
    ):
        from sklearn.svm import SVC

        class_weight = hyperparameters["class_weight"]
        solver = SVC(
            kernel=hyperparameters["kernel"],
            C=hyperparameters["c"],
            gamma=gamma,
            class_weight=None if class_weight == "none" else class_weight,
            tol=hyperparameters["tolerance"],
            max_iter=self.iteration_cap,
            cache_size=self.cache_megabytes,
            random_state=seed,
            probability=True,
        )
        with _quiet_deprecations():
            solver.fit(standardized, labels)
        return solver

    def _extract(
        self,
        solver,
        feature_mean: np.ndarray,
        feature_scale: np.ndarray,
    ) -> SvmModel:
        """The library's model from the fitted solver, in libsvm's signs.

        For two labels scikit-learn negates its public ``dual_coef_`` and
        ``intercept_``; the private copies keep libsvm's signs, which the
        library's rule uses for any number of labels.
        """
        with _quiet_deprecations():
            pairwise_a = np.array(solver.probA_, dtype=float)
            pairwise_b = np.array(solver.probB_, dtype=float)
        return SvmModel(
            kernel=solver.kernel,
            gamma=float(solver.gamma),
            feature_mean=feature_mean,
            feature_scale=feature_scale,
            support_vectors=np.array(solver.support_vectors_, dtype=float),
            support_counts=np.array(solver.n_support_, dtype=np.int64),
            dual_coefficients=np.array(solver._dual_coef_, dtype=float),
            intercepts=np.array(solver._intercept_, dtype=float),
            pairwise_a=pairwise_a,
            pairwise_b=pairwise_b,
        )

    def predict_probabilities(self, features: np.ndarray) -> np.ndarray:
        return self.classifier.predict_probabilities(features)

    def extra_metrics(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        probabilities: np.ndarray,
    ) -> dict[str, float]:
        count = len(self.model.support_vectors)
        return {
            "support_vectors": float(count),
            "support_vector_share": count / self.training_count,
            "converged": 1.0 if self.converged else 0.0,
        }

    def write_model(self, folder: Path) -> None:
        model = self.model
        description = {
            "format_version": MODEL_FORMAT_VERSION,
            "kernel": model.kernel,
            "gamma": model.gamma,
        }
        (folder / MODEL_FILE).write_text(
            json.dumps(camel_keys(description), indent=2) + "\n",
            encoding="utf-8",
        )
        arrays = (
            model.feature_mean,
            model.feature_scale,
            model.support_vectors,
            model.support_counts,
            model.dual_coefficients,
            model.intercepts,
            model.pairwise_a,
            model.pairwise_b,
        )
        np.savez_compressed(
            folder / ARRAYS_FILE, **dict(zip(ARRAY_NAMES, arrays, strict=True))
        )


@contextmanager
def _quiet_deprecations() -> Iterator[None]:
    """Silence scikit-learn's FutureWarnings about ``probability=True``.

    scikit-learn 1.9 deprecated the option and 1.11 removes it, so
    wand-train requires a version below 1.11 (task TR-K2).
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=FutureWarning, module=r"sklearn\."
        )
        yield
