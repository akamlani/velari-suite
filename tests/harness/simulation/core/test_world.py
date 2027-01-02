"""Tests for velari_harness.simulation.core.world."""

from typing import Any

import pytest


def _methods():
    from velari_harness.simulation.core.world import StepResult

    return {
        "reset": lambda self, input, *, seed, workdir: input,
        "step": lambda self, action: StepResult(observation=action, terminated=True),
        "state": lambda self: None,
    }


@pytest.mark.parametrize("missing", ["reset", "step", "state"])
def test_subclass_missing_a_required_method_raises_typeerror(missing):
    from velari_harness.simulation.core.world import World

    methods = {name: fn for name, fn in _methods().items() if name != missing}
    incomplete_cls: Any = type("Incomplete", (World,), methods)

    with pytest.raises(TypeError):
        incomplete_cls()


def test_subclass_with_only_the_required_methods_inherits_a_noop_close():
    from velari_harness.simulation.core.world import World

    complete_cls: Any = type("Complete", (World,), _methods())

    assert complete_cls().close() is None
