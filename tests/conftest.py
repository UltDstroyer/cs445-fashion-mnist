"""All tests use synthetic arrays or development data, never official test files."""

import pytest

from development_only import development_only


@pytest.fixture(autouse=True)
def reserve_official_test_partition():
    with development_only():
        yield
