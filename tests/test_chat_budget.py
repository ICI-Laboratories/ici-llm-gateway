import pytest

from lmserv.server.chat_budget import ChatTokenBudget


BUDGET = ChatTokenBudget(32768, 2048, 4096)


@pytest.mark.parametrize(("requested", "apps", "expected"), [
    (8192, 1, 4096), (8192, 2, 2048), (8192, 4, 2048),
    (80, 1, 80), (80, 4, 80), (None, 1, 2048),
])
def test_requested_and_shared_limits(requested, apps, expected):
    assert BUDGET.grant(prompt_tokens=300, requested_output=requested,
                        reserved_tokens=0, demanding_apps=apps) == expected


def test_lending_uses_only_remaining_capacity_and_waits_for_baseline():
    assert BUDGET.grant(prompt_tokens=2000, requested_output=4096,
                        reserved_tokens=28000, demanding_apps=1) == 2768
    assert BUDGET.grant(prompt_tokens=3000, requested_output=4096,
                        reserved_tokens=28000, demanding_apps=1) == 0


def test_oversized_estimate_waits_then_defers_to_engine_in_isolation():
    assert BUDGET.grant(prompt_tokens=40000, requested_output=4096,
                        reserved_tokens=32, demanding_apps=2) == 0
    assert BUDGET.grant(prompt_tokens=40000, requested_output=4096,
                        reserved_tokens=0, demanding_apps=1) == 2048


@pytest.mark.parametrize("limits", [(0, 0, 0), (2000, 1000, 2000), (5000, 3000, 2000)])
def test_invalid_configuration(limits):
    with pytest.raises(ValueError):
        ChatTokenBudget(*limits)
