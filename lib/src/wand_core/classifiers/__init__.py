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
from wand_core.classifiers.registry import (
    load,
    register_family,
    registered_families,
    unregister_family,
)
from wand_core.classifiers.svm import FAMILY as _SVM_FAMILY
from wand_core.classifiers.svm import load_svm as _load_svm

# The built-in families register their loaders on import.
register_family(_SVM_FAMILY, _load_svm)

__all__ = [
    "Classifier",
    "ClassifierError",
    "InvalidClassifierFileError",
    "MissingClassifierFileError",
    "MissingDependencyError",
    "NormalizationMismatchError",
    "Prediction",
    "UnknownFamilyError",
    "UnsupportedFormatVersionError",
    "load",
    "register_family",
    "registered_families",
    "unregister_family",
]
