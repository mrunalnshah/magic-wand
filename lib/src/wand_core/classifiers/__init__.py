"""Classifier loading and prediction."""

from wand_core.classifiers.base import Classifier, Prediction
from wand_core.classifiers.errors import (
    ClassifierError,
    InvalidClassifierFileError,
    MissingClassifierFileError,
    MissingDependencyError,
    NormalizationMismatchError,
    UnknownFamilyError,
    UnsupportedFormatVersionError,
)

# Importing a family's module registers the family ("mlp", "svm",
# "logreg").
from wand_core.classifiers.logreg import LogregClassifier
from wand_core.classifiers.mlp import MlpClassifier
from wand_core.classifiers.registry import (
    load,
    register_family,
    registered_families,
    unregister_family,
)
from wand_core.classifiers.svm import SvmClassifier

__all__ = [
    "Classifier",
    "ClassifierError",
    "InvalidClassifierFileError",
    "LogregClassifier",
    "MlpClassifier",
    "MissingClassifierFileError",
    "MissingDependencyError",
    "NormalizationMismatchError",
    "Prediction",
    "SvmClassifier",
    "UnknownFamilyError",
    "UnsupportedFormatVersionError",
    "load",
    "register_family",
    "registered_families",
    "unregister_family",
]
