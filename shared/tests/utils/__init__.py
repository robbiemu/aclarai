"""Keep dependency-light tests independent of optional ML and graph fixtures."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .seed_mocks import get_seeded_mock_services

__all__ = ["get_seeded_mock_services"]


def __getattr__(name: str):
    if name == "get_seeded_mock_services":
        from .seed_mocks import get_seeded_mock_services

        return get_seeded_mock_services
    raise AttributeError(name)
