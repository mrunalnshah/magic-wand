"""The SVM family of the library (TR-K1)."""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from wand_core import classifiers
from wand_core.classifiers import (
    InvalidClassifierFileError,
    MissingClassifierFileError,
)
from wand_core.classifiers.svm import (
    ARRAY_NAMES,
    ARRAYS_FILE,
    FAMILY,
    MIN_PROBABILITY,
    MODEL_FILE,
    MODEL_FORMAT_VERSION,
    SvmClassifier,
    SvmModel,
    pairwise_coupling,
)
from wand_core.normalize import output_size

SMALL_POINTS = 3  # a gesture of 7 numbers
SMALL_FEATURES = output_size(SMALL_POINTS)
LABELS = ("alohomora", "reparo", "silencio")


def model_from(arrays, kernel="rbf", gamma=0.5):
    return SvmModel(
        kernel=kernel,
        gamma=gamma,
        feature_mean=np.asarray(arrays["featureMean"]),
        feature_scale=np.asarray(arrays["featureScale"]),
        support_vectors=np.asarray(arrays["supportVectors"]),
        support_counts=np.asarray(arrays["supportCounts"]),
        dual_coefficients=np.asarray(arrays["dualCoefficients"]),
        intercepts=np.asarray(arrays["intercepts"]),
        pairwise_a=np.asarray(arrays["pairwiseA"]),
        pairwise_b=np.asarray(arrays["pairwiseB"]),
    )


def random_arrays(label_count, features, seed=0, per_label=3):
    generator = np.random.default_rng(seed)
    pairs = label_count * (label_count - 1) // 2
    counts = np.full(label_count, per_label, dtype=np.int64)
    total = int(counts.sum())
    return {
        "featureMean": generator.normal(size=features),
        "featureScale": generator.uniform(0.5, 2.0, size=features),
        "supportVectors": generator.normal(size=(total, features)),
        "supportCounts": counts,
        "dualCoefficients": generator.normal(size=(label_count - 1, total)),
        "intercepts": generator.normal(size=pairs),
        "pairwiseA": generator.uniform(-3.0, -0.5, size=pairs),
        "pairwiseB": generator.normal(scale=0.1, size=pairs),
    }


def sigmoid(value, slope, offset):
    """The limited pairwise probability, written out independently."""
    probability = 1.0 / (1.0 + math.exp(slope * value + offset))
    return min(max(probability, MIN_PROBABILITY), 1.0 - MIN_PROBABILITY)


# --- Hand-built models ------------------------------------------------------

TWO_LABEL = {
    "featureMean": [0.1, -0.2, 0.0, 0.3, 0.0, 0.0, 1.0],
    "featureScale": [2.0, 1.0, 0.5, 1.0, 1.0, 4.0, 0.5],
    "supportVectors": [
        [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.5],
        [0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0],
    ],
    "supportCounts": [2, 1],
    "dualCoefficients": [[0.7, 0.3, -1.0]],
    "intercepts": [0.25],
    "pairwiseA": [-2.0],
    "pairwiseB": [0.1],
}
GESTURE = [0.5, 0.3, 0.2, -0.4, 0.0, 2.0, 1.5]


def hand_decision(kernel, gamma):
    """The decision value of TWO_LABEL for GESTURE, computed by hand."""
    standardized = [
        (value - mean) / scale
        for value, mean, scale in zip(
            GESTURE, TWO_LABEL["featureMean"], TWO_LABEL["featureScale"]
        )
    ]
    total = TWO_LABEL["intercepts"][0]
    for vector, coefficient in zip(
        TWO_LABEL["supportVectors"], TWO_LABEL["dualCoefficients"][0]
    ):
        if kernel == "linear":
            value = sum(a * b for a, b in zip(standardized, vector))
        else:
            squared = sum((a - b) ** 2 for a, b in zip(standardized, vector))
            value = math.exp(-gamma * squared)
        total += coefficient * value
    return total


@pytest.mark.parametrize("kernel", ["rbf", "linear"])
def test_two_labels_match_hand_computed_values(kernel):
    gamma = 0.3
    classifier = SvmClassifier(
        model_from(TWO_LABEL, kernel, gamma), LABELS[:2], SMALL_POINTS
    )
    decision = hand_decision(kernel, gamma)
    win = sigmoid(decision, -2.0, 0.1)

    found = classifier.decision_values(np.array([GESTURE]))
    assert found.shape == (1, 1)
    assert found[0, 0] == pytest.approx(decision, abs=1e-12)

    probabilities = classifier.predict_probabilities(np.array([GESTURE]))
    assert probabilities.shape == (1, 2)
    assert probabilities[0].sum() == pytest.approx(1.0, abs=1e-12)
    assert probabilities[0, 0] == pytest.approx(win, abs=1e-3)


def test_pairwise_probability_is_limited():
    arrays = dict(TWO_LABEL, pairwiseA=[-1000.0], pairwiseB=[0.0])
    classifier = SvmClassifier(model_from(arrays), LABELS[:2], SMALL_POINTS)
    decision = classifier.decision_values(np.array([GESTURE]))[0, 0]
    assert abs(decision) > 0.1  # so the sigmoid saturates
    probabilities = classifier.predict_probabilities(np.array([GESTURE]))
    assert np.isfinite(probabilities).all()
    assert probabilities.min() > 0.0


def test_three_labels_use_libsvm_pair_order_and_layout():
    # One support vector per label, an identity scaling and a linear
    # kernel, so the kernel values are the gesture's first three numbers.
    vectors = np.zeros((3, SMALL_FEATURES))
    vectors[0, 0] = vectors[1, 1] = vectors[2, 2] = 1.0
    arrays = {
        "featureMean": np.zeros(SMALL_FEATURES),
        "featureScale": np.ones(SMALL_FEATURES),
        "supportVectors": vectors,
        "supportCounts": [1, 1, 1],
        "dualCoefficients": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        "intercepts": [0.1, 0.2, 0.3],
        "pairwiseA": [-1.0, -1.0, -1.0],
        "pairwiseB": [0.0, 0.0, 0.0],
    }
    classifier = SvmClassifier(
        model_from(arrays, "linear"), LABELS, SMALL_POINTS
    )
    gesture = np.zeros(SMALL_FEATURES)
    gesture[:3] = [0.5, -1.0, 2.0]
    first, second, third = gesture[:3]
    coefficients = arrays["dualCoefficients"]
    expected = [
        # (0, 1): label 0 uses row 0 (j - 1), label 1 uses row 0 (i).
        coefficients[0][0] * first + coefficients[0][1] * second + 0.1,
        # (0, 2): label 0 uses row 1 (j - 1), label 2 uses row 0 (i).
        coefficients[1][0] * first + coefficients[0][2] * third + 0.2,
        # (1, 2): label 1 uses row 1 (j - 1), label 2 uses row 1 (i).
        coefficients[1][1] * second + coefficients[1][2] * third + 0.3,
    ]
    found = classifier.decision_values(gesture)
    np.testing.assert_allclose(found[0], expected, atol=1e-12)


@pytest.mark.parametrize(
    "distribution", [[0.5, 0.3, 0.2], [0.1, 0.2, 0.3, 0.4]]
)
def test_coupling_recovers_a_consistent_distribution(distribution):
    truth = np.array(distribution)
    count = len(truth)
    pairwise = np.zeros((count, count))
    for first in range(count):
        for second in range(count):
            if first != second:
                pairwise[first, second] = truth[first] / (
                    truth[first] + truth[second]
                )
    found = pairwise_coupling(pairwise)
    np.testing.assert_allclose(found, truth, atol=1e-3)
    assert found.sum() == pytest.approx(1.0, abs=1e-12)


# --- Shapes and batches -----------------------------------------------------


@pytest.mark.parametrize("kernel", ["rbf", "linear"])
def test_batch_equals_single_predictions_exactly(kernel):
    arrays = random_arrays(4, SMALL_FEATURES, seed=3)
    classifier = SvmClassifier(
        model_from(arrays, kernel, 0.2), LABELS + ("revelio",), SMALL_POINTS
    )
    gestures = np.random.default_rng(4).normal(size=(12, SMALL_FEATURES))
    batch = classifier.predict_probabilities(gestures)
    assert batch.shape == (12, 4)
    np.testing.assert_allclose(batch.sum(axis=1), 1.0, atol=1e-12)
    singles = np.vstack(
        [classifier.predict_probabilities(row[None, :]) for row in gestures]
    )
    assert np.array_equal(batch, singles)

    predictions = classifier.predict(gestures)
    for prediction, row in zip(predictions, batch):
        assert prediction.label == classifier.labels[int(np.argmax(row))]
        assert prediction.confidence == row.max()
    single = classifier.predict(gestures[0])
    assert single.label == predictions[0].label
    assert single.confidence == predictions[0].confidence


def test_an_empty_batch_gives_no_rows():
    arrays = random_arrays(3, SMALL_FEATURES)
    classifier = SvmClassifier(model_from(arrays), LABELS, SMALL_POINTS)
    empty = np.empty((0, SMALL_FEATURES))
    assert classifier.predict_probabilities(empty).shape == (0, 3)
    assert classifier.decision_values(empty).shape == (0, 3)


# --- Saved classifiers ------------------------------------------------------


def write_svm(folder, arrays, kernel="rbf", gamma=0.01, labels=LABELS):
    """Write a saved SVM in the form of TR-K1 with the default points."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "classifier.json").write_text(
        json.dumps(
            {
                "formatVersion": 1,
                "family": FAMILY,
                "labels": list(labels),
                "normalization": {"points": 64, "version": 1},
            }
        )
    )
    (folder / MODEL_FILE).write_text(
        json.dumps(
            {
                "formatVersion": MODEL_FORMAT_VERSION,
                "kernel": kernel,
                "gamma": gamma,
            }
        )
    )
    np.savez_compressed(
        folder / ARRAYS_FILE,
        **{name: np.asarray(value) for name, value in arrays.items()},
    )
    return folder


@pytest.fixture
def saved_arrays():
    return random_arrays(3, output_size(), seed=5)


def test_the_family_is_registered_on_import():
    assert FAMILY in classifiers.registered_families()


def test_a_saved_svm_loads_and_predicts_like_the_in_memory_one(
    tmp_path, saved_arrays
):
    folder = write_svm(tmp_path / "model", saved_arrays)
    loaded = classifiers.load(folder)
    assert isinstance(loaded, SvmClassifier)
    assert loaded.labels == LABELS

    in_memory = SvmClassifier(model_from(saved_arrays, "rbf", 0.01), LABELS, 64)
    gestures = np.random.default_rng(6).normal(size=(5, output_size()))
    assert np.array_equal(
        loaded.predict_probabilities(gestures),
        in_memory.predict_probabilities(gestures),
    )


def test_array_names_match_the_model_fields():
    fields = [
        "feature_mean",
        "feature_scale",
        "support_vectors",
        "support_counts",
        "dual_coefficients",
        "intercepts",
        "pairwise_a",
        "pairwise_b",
    ]
    assert len(ARRAY_NAMES) == len(fields)
    model = model_from(random_arrays(2, SMALL_FEATURES))
    for field in fields:
        assert isinstance(getattr(model, field), np.ndarray)


@pytest.mark.parametrize("missing", [MODEL_FILE, ARRAYS_FILE])
def test_a_missing_model_file_is_rejected(tmp_path, saved_arrays, missing):
    folder = write_svm(tmp_path / "model", saved_arrays)
    (folder / missing).unlink()
    with pytest.raises(MissingClassifierFileError, match=missing):
        classifiers.load(folder)


def rewrite_model_json(folder, **changes):
    path = folder / MODEL_FILE
    data = json.loads(path.read_text())
    data.update(changes)
    for key, value in list(data.items()):
        if value is None:
            del data[key]
    path.write_text(json.dumps(data))


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"formatVersion": 2}, "format version"),
        ({"kernel": "poly"}, "unknown kernel"),
        ({"gamma": 0}, "gamma"),
        ({"gamma": -1.0}, "gamma"),
        ({"gamma": "scale"}, "gamma"),
        ({"gamma": True}, "gamma"),
        ({"kernel": None}, "kernel"),
        ({"gamma": None}, "gamma"),
    ],
)
def test_a_bad_model_description_is_rejected(
    tmp_path, saved_arrays, changes, message
):
    folder = write_svm(tmp_path / "model", saved_arrays)
    rewrite_model_json(folder, **changes)
    with pytest.raises(InvalidClassifierFileError, match=message) as error:
        classifiers.load(folder)
    assert MODEL_FILE in str(error.value)


def test_a_missing_array_is_rejected(tmp_path, saved_arrays):
    del saved_arrays["pairwiseB"]
    folder = write_svm(tmp_path / "model", saved_arrays)
    with pytest.raises(InvalidClassifierFileError, match="pairwiseB") as error:
        classifiers.load(folder)
    assert ARRAYS_FILE in str(error.value)


@pytest.mark.parametrize(
    "name",
    [
        "featureMean",
        "featureScale",
        "supportVectors",
        "supportCounts",
        "dualCoefficients",
        "intercepts",
        "pairwiseA",
        "pairwiseB",
    ],
)
def test_an_array_of_the_wrong_shape_is_rejected(tmp_path, saved_arrays, name):
    array = np.asarray(saved_arrays[name])
    saved_arrays[name] = np.concatenate([array, array[..., :1]], axis=-1)
    folder = write_svm(tmp_path / "model", saved_arrays)
    with pytest.raises(InvalidClassifierFileError, match=name) as error:
        classifiers.load(folder)
    assert ARRAYS_FILE in str(error.value)


def test_support_counts_that_do_not_add_up_are_rejected(tmp_path, saved_arrays):
    saved_arrays["supportCounts"] = np.array([3, 3, 2])
    folder = write_svm(tmp_path / "model", saved_arrays)
    with pytest.raises(InvalidClassifierFileError, match="add up"):
        classifiers.load(folder)


def test_negative_support_counts_are_rejected(tmp_path, saved_arrays):
    saved_arrays["supportCounts"] = np.array([4, 6, -1])
    folder = write_svm(tmp_path / "model", saved_arrays)
    with pytest.raises(InvalidClassifierFileError, match="negative"):
        classifiers.load(folder)


def test_support_counts_must_be_integers(tmp_path, saved_arrays):
    saved_arrays["supportCounts"] = np.array([3.0, 3.0, 3.0])
    folder = write_svm(tmp_path / "model", saved_arrays)
    with pytest.raises(InvalidClassifierFileError, match="integers"):
        classifiers.load(folder)


@pytest.mark.parametrize("bad_scale", [0.0, -1.0])
def test_a_feature_scale_of_zero_or_less_is_rejected(
    tmp_path, saved_arrays, bad_scale
):
    saved_arrays["featureScale"][7] = bad_scale
    folder = write_svm(tmp_path / "model", saved_arrays)
    with pytest.raises(InvalidClassifierFileError, match="featureScale"):
        classifiers.load(folder)


def test_an_archive_with_pickled_objects_is_rejected(tmp_path, saved_arrays):
    folder = write_svm(tmp_path / "model", saved_arrays)
    objects = dict(saved_arrays)
    objects["intercepts"] = np.array([{"x": 1}, None, "a"], dtype=object)
    np.savez_compressed(folder / ARRAYS_FILE, **objects)
    with pytest.raises(InvalidClassifierFileError) as error:
        classifiers.load(folder)
    assert ARRAYS_FILE in str(error.value)


def test_a_damaged_archive_is_rejected(tmp_path, saved_arrays):
    folder = write_svm(tmp_path / "model", saved_arrays)
    (folder / ARRAYS_FILE).write_bytes(b"not an archive")
    with pytest.raises(InvalidClassifierFileError, match=ARRAYS_FILE):
        classifiers.load(folder)


def test_an_svm_needs_two_labels():
    arrays = random_arrays(2, SMALL_FEATURES)
    with pytest.raises(InvalidClassifierFileError, match="two labels"):
        SvmClassifier(model_from(arrays), LABELS[:1], SMALL_POINTS)


# --- No training dependency -------------------------------------------------

LOAD_WITHOUT_SKLEARN = """
import sys
sys.modules["sklearn"] = None  # any import of scikit-learn now fails
import numpy as np
from wand_core import classifiers
from wand_core.normalize import output_size
classifier = classifiers.load(sys.argv[1])
prediction = classifier.predict(np.zeros(output_size()))
assert prediction.label in classifier.labels
try:
    import sklearn  # noqa: F401
except ImportError:
    print("ok")
"""


def test_loads_and_predicts_without_scikit_learn(tmp_path, saved_arrays):
    folder = write_svm(tmp_path / "model", saved_arrays)
    done = subprocess.run(
        [sys.executable, "-c", LOAD_WITHOUT_SKLEARN, str(folder)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "ok"


def test_the_library_imports_no_training_code():
    source = Path(__file__).resolve().parents[1] / "src"
    for path in source.rglob("*.py"):
        text = path.read_text()
        for name in ("sklearn", "wand_train"):
            assert f"import {name}" not in text, path
            assert f"from {name}" not in text, path
