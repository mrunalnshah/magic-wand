"""The support vector machine family (``training/docs/family-svm.md`` 7).

A saved SVM is a folder with ``classifier.json``, ``model.json`` (the kernel
and gamma) and ``model.npz`` (plain numeric arrays). This module loads it and
predicts with numpy alone: it standardizes a gesture, computes the one-vs-one
decision values, turns each into a pairwise probability with its sigmoid and
combines them by pairwise coupling, as libsvm does. It never imports
scikit-learn and saves nothing; the trainer writes the files.
"""

from __future__ import annotations

import json
import math
import numbers
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wand_core.casing import snake_keys
from wand_core.classifiers.base import Classifier
from wand_core.classifiers.errors import (
    InvalidClassifierFileError,
    MissingClassifierFileError,
)
from wand_core.classifiers.files import ClassifierDescription
from wand_core.normalize import output_size

FAMILY = "svm"
MODEL_FILE = "model.json"
ARRAYS_FILE = "model.npz"
MODEL_FORMAT_VERSION = 1
ARRAY_NAMES = (
    "featureMean",
    "featureScale",
    "supportVectors",
    "supportCounts",
    "dualCoefficients",
    "intercepts",
    "pairwiseA",
    "pairwiseB",
)
KERNELS = ("rbf", "linear")
MIN_PROBABILITY = 1e-7
"""Pairwise probabilities are limited to this distance from 0 and 1."""


@dataclass(frozen=True, eq=False)
class SvmModel:
    """Everything an SVM needs to predict: the kernel, gamma and the arrays.

    The fields are the arrays of ``ARRAY_NAMES`` in snake case. Support
    vectors are standardized and grouped by label in label order.
    """

    kernel: str
    gamma: float
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    support_vectors: np.ndarray
    support_counts: np.ndarray
    dual_coefficients: np.ndarray
    intercepts: np.ndarray
    pairwise_a: np.ndarray
    pairwise_b: np.ndarray

    def check(self, label_count: int, feature_count: int) -> None:
        """Raise ``InvalidClassifierFileError`` if the model is not valid.

        ``label_count`` is k and ``feature_count`` the length of a normalized
        gesture.
        """
        check_settings(self.kernel, self.gamma)
        if label_count < 2:
            raise InvalidClassifierFileError(
                f"an SVM needs at least two labels (got {label_count})"
            )
        pairs = label_count * (label_count - 1) // 2
        counts = self.support_counts
        _check_shape("supportCounts", counts, (label_count,))
        if not np.issubdtype(counts.dtype, np.integer):
            raise InvalidClassifierFileError("supportCounts must hold integers")
        if (counts < 0).any():
            raise InvalidClassifierFileError(
                "supportCounts must not be negative"
            )
        vectors = self.support_vectors
        if vectors.ndim != 2:
            raise InvalidClassifierFileError(
                f"supportVectors must have 2 dimensions, has {vectors.ndim}"
            )
        total = int(counts.sum())
        if total != vectors.shape[0]:
            raise InvalidClassifierFileError(
                f"supportCounts add up to {total}, but supportVectors has "
                f"{vectors.shape[0]} rows"
            )
        expected = {
            "featureMean": (self.feature_mean, (feature_count,)),
            "featureScale": (self.feature_scale, (feature_count,)),
            "supportVectors": (vectors, (total, feature_count)),
            "dualCoefficients": (
                self.dual_coefficients,
                (label_count - 1, total),
            ),
            "intercepts": (self.intercepts, (pairs,)),
            "pairwiseA": (self.pairwise_a, (pairs,)),
            "pairwiseB": (self.pairwise_b, (pairs,)),
        }
        for name, (array, shape) in expected.items():
            _check_shape(name, array, shape)
            if not np.issubdtype(array.dtype, np.number):
                raise InvalidClassifierFileError(f"{name} must hold numbers")
            if not np.isfinite(array).all():
                raise InvalidClassifierFileError(
                    f"{name} must hold finite numbers"
                )
        if (self.feature_scale <= 0).any():
            raise InvalidClassifierFileError(
                "featureScale must be above 0 for every feature"
            )


def check_settings(kernel: object, gamma: object) -> None:
    """Raise ``InvalidClassifierFileError`` for a bad kernel or gamma."""
    if kernel not in KERNELS:
        raise InvalidClassifierFileError(
            f"unknown kernel {kernel!r} (expected one of {', '.join(KERNELS)})"
        )
    if (
        isinstance(gamma, bool)
        or not isinstance(gamma, numbers.Real)
        or not math.isfinite(gamma)
        or gamma <= 0
    ):
        raise InvalidClassifierFileError(
            f"gamma must be a number above 0 (got {gamma!r})"
        )


def _check_shape(name: str, array: np.ndarray, shape: tuple) -> None:
    if array.shape != shape:
        raise InvalidClassifierFileError(
            f"{name} has shape {array.shape}, expected {shape}"
        )


def pair_order(label_count: int) -> list[tuple[int, int]]:
    """The pairs (i, j), i < j, in the order of the pairwise arrays."""
    return [
        (first, second)
        for first in range(label_count)
        for second in range(first + 1, label_count)
    ]


def pairwise_probabilities(
    decision_values: np.ndarray, pairwise_a: np.ndarray, pairwise_b: np.ndarray
) -> np.ndarray:
    """Probability that the first label of each pair wins.

    It is 1 / (1 + exp(A * decision + B)), computed without overflow and
    limited to ``MIN_PROBABILITY`` from 0 and 1.
    """
    exponent = pairwise_a * decision_values + pairwise_b
    small = np.exp(-np.abs(exponent))
    probabilities = np.where(
        exponent >= 0, small / (1.0 + small), 1.0 / (1.0 + small)
    )
    return np.clip(probabilities, MIN_PROBABILITY, 1.0 - MIN_PROBABILITY)


def pairwise_coupling(pairwise: np.ndarray) -> np.ndarray:
    """One probability per label from a k x k matrix of pairwise ones.

    ``pairwise[i, j]`` is the probability that label i beats label j, and
    ``pairwise[j, i]`` is 1 minus it; the diagonal is not used. This is the
    second method of Wu, Lin and Weng (2004), step for step as libsvm's
    multiclass probability, so the result agrees with libsvm's.
    """
    rates = np.asarray(pairwise, dtype=float).tolist()
    count = len(rates)
    q_matrix = [[0.0] * count for _ in range(count)]
    probabilities = [1.0 / count] * count
    for row in range(count):
        for column in range(row):
            q_matrix[row][row] += rates[column][row] * rates[column][row]
            q_matrix[row][column] = q_matrix[column][row]
        for column in range(row + 1, count):
            q_matrix[row][row] += rates[column][row] * rates[column][row]
            q_matrix[row][column] = -rates[column][row] * rates[row][column]
    tolerance = 0.005 / count
    q_p = [0.0] * count
    for _ in range(max(100, count)):
        p_q_p = 0.0
        for row in range(count):
            q_p[row] = 0.0
            for column in range(count):
                q_p[row] += q_matrix[row][column] * probabilities[column]
            p_q_p += probabilities[row] * q_p[row]
        largest_error = max(abs(value - p_q_p) for value in q_p)
        if largest_error < tolerance:
            break
        for row in range(count):
            diagonal = q_matrix[row][row]
            diff = (-q_p[row] + p_q_p) / diagonal
            probabilities[row] += diff
            p_q_p = (
                (p_q_p + diff * (diff * diagonal + 2 * q_p[row]))
                / (1 + diff)
                / (1 + diff)
            )
            for column in range(count):
                q_p[column] = (q_p[column] + diff * q_matrix[row][column]) / (
                    1 + diff
                )
                probabilities[column] /= 1 + diff
    return np.array(probabilities)


class SvmClassifier(Classifier):
    """A one-vs-one SVM with Platt scaling and pairwise coupling.

    Each gesture is computed on its own, so a batch gives exactly the
    results of its gestures one at a time.
    """

    def __init__(
        self,
        model: SvmModel,
        labels,
        points: int,
        info: dict | None = None,
    ):
        super().__init__(labels, points, info or {})
        model.check(len(self.labels), output_size(points))
        self.model = model
        counts = model.support_counts.astype(int)
        starts = np.concatenate([[0], np.cumsum(counts)])
        self._slices = [
            slice(int(starts[label]), int(starts[label + 1]))
            for label in range(len(self.labels))
        ]
        self._pairs = pair_order(len(self.labels))

    def decision_values(self, gestures: np.ndarray) -> np.ndarray:
        """One row per gesture, one decision value per pair, in pair order.

        A positive value favors the first label of the pair.
        """
        batch = np.atleast_2d(np.asarray(gestures, dtype=float))
        if len(batch) == 0:
            return np.empty((0, len(self._pairs)))
        return np.vstack([self._decision_row(row) for row in batch])

    def predict_probabilities(self, gestures: np.ndarray) -> np.ndarray:
        batch = np.atleast_2d(np.asarray(gestures, dtype=float))
        if len(batch) == 0:
            return np.empty((0, len(self.labels)))
        return np.vstack(
            [self._probability_row(self._decision_row(row)) for row in batch]
        )

    def _kernel_row(self, gesture: np.ndarray) -> np.ndarray:
        model = self.model
        standardized = (gesture - model.feature_mean) / model.feature_scale
        if model.kernel == "linear":
            return model.support_vectors @ standardized
        differences = model.support_vectors - standardized
        distances = np.einsum("ij,ij->i", differences, differences)
        return np.exp(-model.gamma * distances)

    def _decision_row(self, gesture: np.ndarray) -> np.ndarray:
        kernel = self._kernel_row(gesture)
        coefficients = self.model.dual_coefficients
        values = np.empty(len(self._pairs))
        for number, (first, second) in enumerate(self._pairs):
            first_part = self._slices[first]
            second_part = self._slices[second]
            values[number] = (
                kernel[first_part] @ coefficients[second - 1, first_part]
                + kernel[second_part] @ coefficients[first, second_part]
                + self.model.intercepts[number]
            )
        return values

    def _probability_row(self, decisions: np.ndarray) -> np.ndarray:
        wins = pairwise_probabilities(
            decisions, self.model.pairwise_a, self.model.pairwise_b
        )
        matrix = np.zeros((len(self.labels), len(self.labels)))
        for number, (first, second) in enumerate(self._pairs):
            matrix[first, second] = wins[number]
            matrix[second, first] = 1.0 - wins[number]
        return pairwise_coupling(matrix)


def read_model(folder: str | Path) -> SvmModel:
    """Read ``model.json`` and ``model.npz`` from ``folder``.

    The arrays are read as they are; ``SvmModel.check`` validates them.
    """
    folder = Path(folder)
    model_path = folder / MODEL_FILE
    arrays_path = folder / ARRAYS_FILE
    for path in (model_path, arrays_path):
        if not path.is_file():
            raise MissingClassifierFileError(f"{path} does not exist")
    try:
        description = snake_keys(json.loads(model_path.read_text()))
    except (OSError, ValueError) as error:
        raise InvalidClassifierFileError(f"cannot read {model_path}: {error}")
    if not isinstance(description, dict):
        raise InvalidClassifierFileError(f"{model_path} is not a JSON object")
    version = description.get("format_version")
    if version != MODEL_FORMAT_VERSION:
        raise InvalidClassifierFileError(
            f"{model_path} has format version {version!r}; this library "
            f"reads version {MODEL_FORMAT_VERSION}"
        )
    for key in ("kernel", "gamma"):
        if key not in description:
            raise InvalidClassifierFileError(f"{model_path} lacks {key!r}")
    try:
        check_settings(description["kernel"], description["gamma"])
    except InvalidClassifierFileError as error:
        raise InvalidClassifierFileError(f"{model_path}: {error}") from None
    arrays = _read_arrays(arrays_path)
    return SvmModel(
        kernel=description["kernel"],
        gamma=description["gamma"],
        feature_mean=arrays["featureMean"],
        feature_scale=arrays["featureScale"],
        support_vectors=arrays["supportVectors"],
        support_counts=arrays["supportCounts"],
        dual_coefficients=arrays["dualCoefficients"],
        intercepts=arrays["intercepts"],
        pairwise_a=arrays["pairwiseA"],
        pairwise_b=arrays["pairwiseB"],
    )


def _read_arrays(path: Path) -> dict[str, np.ndarray]:
    try:
        with np.load(path, allow_pickle=False) as archive:
            missing = [name for name in ARRAY_NAMES if name not in archive]
            if missing:
                raise InvalidClassifierFileError(
                    f"{path} lacks the array(s) {', '.join(missing)}"
                )
            return {name: archive[name] for name in ARRAY_NAMES}
    except InvalidClassifierFileError:
        raise
    except (OSError, ValueError, zipfile.BadZipFile) as error:
        raise InvalidClassifierFileError(
            f"cannot read {path} as plain numeric arrays: {error}"
        )


def load_svm(folder: Path, description: ClassifierDescription) -> Classifier:
    """The loader registered for the family ``svm``."""
    model = read_model(folder)
    try:
        return SvmClassifier(
            model, description.labels, description.points, description.extra
        )
    except InvalidClassifierFileError as error:
        raise InvalidClassifierFileError(
            f"{Path(folder) / ARRAYS_FILE}: {error}"
        ) from None
