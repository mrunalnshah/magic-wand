"""The SVM experiment definitions (TR-K3).

Every definition in ``experiments/svm/`` loads and its candidates pass the
trainer's validation, and a reduced copy of each runs through
``wand-train explore`` and ``wand-train train`` on a synthetic dataset.
"""

import copy
import json
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

from wand_core import classifiers
from wand_core.normalize import output_size
from wand_core.testing.datasets import write_synthetic_dataset
from wand_train import definitions, models
from wand_train.cli import main
from wand_train.explore import runs
from wand_train.explore.enumerate import enumerate_candidates
from wand_train.trainers.metrics import STANDARD_METRICS
from wand_train.trainers.svm import SvmTrainer

EXPERIMENTS = Path(__file__).resolve().parents[2] / "experiments" / "svm"
DEFINITION_FILES = sorted(EXPERIMENTS.glob("*.json"))
EXPECTED_COUNTS = {"svm-coarse": 16, "svm-fine": 9}
SEED = 11
CLOCK = datetime(2026, 12, 5, 9, 0, 0).astimezone()


def family_metric_names():
    """The names of every metric the SVM trainer reports."""
    generator = np.random.default_rng(0)
    features = output_size()
    gestures = np.vstack(
        [generator.normal(loc, 1.0, size=(10, features)) for loc in (0, 2)]
    )
    labels = np.repeat(np.array(["a", "b"]), 10)

    class Arrays:
        def __init__(self, rows):
            self.gestures, self.labels = gestures[rows], labels[rows]
            self.sample_ids = np.array([str(row) for row in rows])

        def __len__(self):
            return len(self.gestures)

    rows = np.arange(20)
    result = SvmTrainer().train(Arrays(rows), Arrays(rows[::4]))
    return set(result.metrics)


def test_the_family_has_its_definitions():
    names = {path.stem for path in DEFINITION_FILES}
    assert set(EXPECTED_COUNTS) <= names


@pytest.mark.parametrize("path", DEFINITION_FILES, ids=lambda path: path.stem)
def test_every_candidate_passes_the_trainer_validation(path):
    definition = definitions.load(path)
    assert definition.family == "svm"
    candidates = enumerate_candidates(definition)
    if definition.name in EXPECTED_COUNTS:
        assert len(candidates) == EXPECTED_COUNTS[definition.name]
    trainer = SvmTrainer()
    for candidate in candidates:
        trainer.validate(candidate)


def test_comparators_use_a_metric_the_trainer_reports():
    reported = family_metric_names()
    assert set(STANDARD_METRICS) <= reported
    for path in DEFINITION_FILES:
        definition = definitions.load(path)
        assert definition.comparator.settings["metric"] in reported, path.stem


# --- Reduced runs on synthetic data ------------------------------------------


@pytest.fixture(autouse=True)
def ticking(monkeypatch):
    """Run ids and model ids are one second apart, so they never collide."""
    state = {"moment": CLOCK}

    def tick():
        state["moment"] += timedelta(seconds=1)
        return state["moment"]

    monkeypatch.setattr(models, "now", tick)
    monkeypatch.setattr(runs, "now", tick)


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """A temporary project with synthetic training data."""
    root = tmp_path_factory.mktemp("svm-project")
    write_synthetic_dataset(
        root / "data" / "ann", authors=("ann", "bob"), samples_per_shape=10
    )
    status = main(
        [
            "training-data",
            "build",
            "ann",
            "--data-location",
            str(root / "data"),
            "--output",
            str(root / "training-data"),
        ]
    )
    assert status == 0
    return root


def reduced(path, folder):
    """A copy of the definition with two values of each range."""
    data = json.loads(path.read_text())
    smaller = copy.deepcopy(data)
    for name, entry in smaller["hyperparameters"].items():
        if isinstance(entry, dict):
            entry["count"] = 2
        else:
            smaller["hyperparameters"][name] = entry[:2]
    target = folder / "experiments" / "svm" / path.name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(smaller))
    return target


@pytest.mark.parametrize("path", DEFINITION_FILES, ids=lambda path: path.stem)
def test_a_reduced_definition_explores_and_trains(project, tmp_path, path):
    definition_file = reduced(path, tmp_path)
    name = path.stem
    reports, model_root = tmp_path / "reports", tmp_path / "models"
    training_data = project / "training-data"

    explored = main(
        [
            "explore",
            str(definition_file),
            "--seed",
            str(SEED),
            "--training-data",
            str(training_data),
            "--reports",
            str(reports),
        ]
    )
    assert explored == 0
    (run,) = [
        folder
        for folder in (reports / "svm" / "exploration").iterdir()
        if folder.name.endswith(f"-{name}")
    ]
    stored = runs.ExplorerFactory.from_run(run)
    assert stored.complete
    lowest = min(result.mean["log_loss"] for result in stored.ranking())
    assert stored.best().mean["log_loss"] == lowest

    trained = main(
        [
            "train",
            run.name,
            "--training-data",
            str(training_data),
            "--reports",
            str(reports),
            "--models",
            str(model_root),
        ]
    )
    assert trained == 0
    (training_report,) = list((reports / "svm" / "training").iterdir())
    (model_folder,) = list((model_root / "svm").iterdir())
    assert (training_report / "report.md").is_file()
    assert model_folder.name == training_report.name

    classifier = classifiers.load(model_folder)
    assert classifier.info["model_id"] == model_folder.name
    description = json.loads((model_folder / "classifier.json").read_text())
    assert description["family"] == "svm"
    assert set(classifier.labels) == {"circle", "line", "zigzag"}
