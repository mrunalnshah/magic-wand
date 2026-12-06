"""The trainers of the families that ship with wand-train.

``main()`` in ``wand_train.cli`` calls ``register_builtin_trainers`` before
it handles any command. Each family's library loader registers itself when
``wand_core.classifiers`` is imported, so only trainers are registered here.
"""

from __future__ import annotations

from wand_train.trainers.registry import register_trainer
from wand_train.trainers.svm import SvmTrainer

BUILTIN_TRAINERS = (SvmTrainer,)


def register_builtin_trainers() -> None:
    """Register (or re-register) every built-in trainer."""
    for trainer_class in BUILTIN_TRAINERS:
        register_trainer(trainer_class)
