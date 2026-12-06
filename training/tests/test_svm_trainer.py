"""The SVM trainer (TR-K2)."""

import json
import tomllib
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning

from wand_core import classifiers
from wand_core.classifiers.svm import ARRAY_NAMES, SvmClassifier
from wand_core.normalize import output_size
from wand_core.testing.datasets import write_synthetic_dataset
from wand_train.cli import main
from wand_train.data import builder, gestureset
from wand_train.trainers.base import HyperparameterError
from wand_train.trainers.registry import (
    get_trainer,
    trainer_families,
    unregister_trainer,
)
from wand_train.trainers.svm import SvmTrainer

FEATURES = output_size()
LABELS = ("alohomora", "reparo", "silencio", "revelio")
TIMINGS = ("time_per_gesture_ms", "train_seconds")
REPOSITORY = Path(__file__).resolve().parents[2]


@dataclass
class ArraySet:
    """The parts of a gesture set that a trainer reads."""

    gestures: np.ndarray
    labels: np.ndarray

    def __len__(self):
        return len(self.gestures)

    @property
    def sample_ids(self):
        return np.array([f"s{index}" for index in range(len(self))])


def blobs(label_count, per_label, seed, spread=1.0):
    """Gaussian blobs with distinct means, one per label, in 190 numbers.

    The means come from a fixed generator, so every call with the same
    ``label_count`` draws around the same centers.
    """
    centers = np.random.default_rng(100).normal(
        scale=0.6, size=(label_count, FEATURES)
    )
    generator = np.random.default_rng(seed)
    gestures = np.vstack(
        [
            center + generator.normal(scale=spread, size=(per_label, FEATURES))
            for center in centers
        ]
    )
    labels = np.repeat(np.array(LABELS[:label_count]), per_label)
    return ArraySet(gestures, labels)


def train(training, evaluation, seed=7, **values):
    trainer = SvmTrainer()
    result = trainer.train(training, evaluation, values, seed=seed)
    return trainer, result


def solver_probabilities(trainer, gestures):
    model = trainer.model
    standardized = (gestures - model.feature_mean) / model.feature_scale
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        return trainer.solver.predict_proba(standardized)


# --- Hyperparameters ---------------------------------------------------------


def test_validation_fills_in_the_defaults():
    assert SvmTrainer().validate({}) == {
        "kernel": "rbf",
        "c": 1.0,
        "gamma_scale": 1.0,
        "class_weight": "none",
        "tolerance": 0.001,
    }


@pytest.mark.parametrize(
    "values, name",
    [
        ({"gamma": 0.1}, "gamma"),
        ({"c": "1"}, "c"),
        ({"c": 0}, "c"),
        ({"c": 20000}, "c"),
        ({"gamma_scale": 2000}, "gamma_scale"),
        ({"kernel": "poly"}, "kernel"),
        ({"class_weight": "auto"}, "class_weight"),
        ({"tolerance": 1}, "tolerance"),
    ],
)
def test_validation_rejects_bad_values_naming_them(values, name):
    with pytest.raises(HyperparameterError, match=f"'{name}'"):
        SvmTrainer().validate(values)


# --- Training ----------------------------------------------------------------


@pytest.mark.parametrize("kernel", ["rbf", "linear"])
def test_separated_labels_are_learned(kernel):
    trainer, result = train(
        blobs(3, 25, seed=1), blobs(3, 15, seed=2), kernel=kernel
    )
    assert result.metrics["accuracy"] >= 0.9
    assert isinstance(trainer.classifier, SvmClassifier)


@pytest.mark.parametrize("label_count", [2, 3, 4])
@pytest.mark.parametrize("kernel", ["rbf", "linear"])
def test_library_probabilities_equal_scikit_learn(label_count, kernel):
    evaluation = blobs(label_count, 10, seed=4, spread=2.0)
    trainer, _ = train(
        blobs(label_count, 20, seed=3, spread=2.0), evaluation, kernel=kernel
    )
    library = trainer.predict_probabilities(evaluation.gestures)
    expected = solver_probabilities(trainer, evaluation.gestures)
    np.testing.assert_allclose(library, expected, atol=1e-6, rtol=0)


def test_class_weights_reach_the_solver():
    trainer, _ = train(
        blobs(3, 20, seed=1), blobs(3, 5, seed=2), class_weight="balanced"
    )
    assert trainer.solver.class_weight == "balanced"
    trainer, _ = train(blobs(3, 20, seed=1), blobs(3, 5, seed=2))
    assert trainer.solver.class_weight is None


def test_gamma_is_gamma_scale_over_the_feature_count():
    trainer, _ = train(
        blobs(2, 20, seed=1), blobs(2, 5, seed=2), gamma_scale=3.8
    )
    assert trainer.model.gamma == pytest.approx(3.8 / FEATURES)


def test_scaling_comes_from_the_training_set_only():
    training = blobs(3, 20, seed=1)
    training.gestures[:, 5] = 2.5  # a constant feature
    trainer, _ = train(training, blobs(3, 5, seed=2))
    expected_scale = training.gestures.std(axis=0)
    expected_scale[5] = 1.0
    np.testing.assert_array_equal(
        trainer.model.feature_mean, training.gestures.mean(axis=0)
    )
    np.testing.assert_array_equal(trainer.model.feature_scale, expected_scale)
    assert trainer.model.feature_scale[5] == 1.0

    shifted = blobs(3, 5, seed=2)
    shifted.gestures += 10.0
    other, _ = train(training, shifted)
    np.testing.assert_array_equal(
        other.model.feature_mean, trainer.model.feature_mean
    )
    np.testing.assert_array_equal(
        other.model.feature_scale, trainer.model.feature_scale
    )


def test_the_same_seed_gives_the_same_model():
    first, first_result = train(blobs(3, 20, seed=1), blobs(3, 10, seed=2))
    second, second_result = train(blobs(3, 20, seed=1), blobs(3, 10, seed=2))
    for name, value in first_result.metrics.items():
        if name not in TIMINGS:
            assert second_result.metrics[name] == value, name
    for field in (
        "feature_mean",
        "feature_scale",
        "support_vectors",
        "support_counts",
        "dual_coefficients",
        "intercepts",
        "pairwise_a",
        "pairwise_b",
    ):
        assert np.array_equal(
            getattr(first.model, field), getattr(second.model, field)
        ), field


def test_metrics_include_the_family_metrics():
    training = blobs(3, 20, seed=1)
    trainer, result = train(training, blobs(3, 10, seed=2))
    for name in (
        "accuracy",
        "macro_f1",
        "log_loss",
        "time_per_gesture_ms",
        "train_seconds",
    ):
        assert name in result.metrics
    count = len(trainer.model.support_vectors)
    assert result.metrics["support_vectors"] == count
    assert result.metrics["support_vector_share"] == pytest.approx(
        count / len(training)
    )
    assert result.metrics["converged"] == 1.0


def test_converged_is_zero_when_the_cap_is_reached(monkeypatch):
    monkeypatch.setattr(SvmTrainer, "iteration_cap", 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        _, result = train(blobs(3, 20, seed=1), blobs(3, 10, seed=2))
    assert result.metrics["converged"] == 0.0


def test_one_label_is_rejected():
    training = blobs(1, 20, seed=1)
    with pytest.raises(ValueError, match="at least two labels"):
        train(training, blobs(1, 5, seed=2))


def test_a_saved_model_loads_and_predicts_like_the_trainer(tmp_path):
    evaluation = blobs(3, 10, seed=2)
    trainer, _ = train(blobs(3, 20, seed=1), evaluation)
    folder = trainer.save(tmp_path / "model")
    for name in ("classifier.json", "model.json", "model.npz"):
        assert (folder / name).is_file()
    with np.load(folder / "model.npz", allow_pickle=False) as archive:
        assert sorted(archive.files) == sorted(ARRAY_NAMES)
    loaded = classifiers.load(folder)
    assert isinstance(loaded, SvmClassifier)
    assert loaded.labels == trainer.labels
    saved = json.loads((folder / "classifier.json").read_text())
    assert saved["hyperparameters"]["gammaScale"] == 1.0
    assert saved["hyperparameters"]["classWeight"] == "none"
    np.testing.assert_array_equal(
        loaded.predict_probabilities(evaluation.gestures),
        trainer.predict_probabilities(evaluation.gestures),
    )


def test_synthetic_shapes_are_recognized(tmp_path):
    write_synthetic_dataset(
        tmp_path / "data" / "ann", authors=("ann", "bob"), samples_per_shape=10
    )
    builder.build([tmp_path / "data" / "ann"], tmp_path / "td", root=tmp_path)
    training, test = gestureset.load(tmp_path / "td").train_test_split(seed=1)
    _, result = train(training, test)
    assert result.metrics["accuracy"] >= 0.9


# --- Registration and dependency ---------------------------------------------


def test_main_registers_the_builtin_trainers(capsys):
    unregister_trainer("svm")
    assert "svm" not in trainer_families()
    main([])
    capsys.readouterr()
    assert "svm" in trainer_families()
    assert isinstance(get_trainer("svm"), SvmTrainer)


def test_scikit_learn_is_a_training_dependency_only():
    def dependencies(path):
        with open(path, "rb") as handle:
            project = tomllib.load(handle)["project"]
        return " ".join(project.get("dependencies", []))

    assert "scikit-learn" in dependencies(
        REPOSITORY / "training/pyproject.toml"
    )
    assert "scikit-learn" not in dependencies(REPOSITORY / "lib/pyproject.toml")
