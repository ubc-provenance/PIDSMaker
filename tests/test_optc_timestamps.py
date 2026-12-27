"""Conversion of the timestamps of the raw OpTC events, which have no trailing zeros."""

import pytest

from pidsmaker.utils.utils import OPTC_datetime_to_timestamp_US

pytestmark = pytest.mark.no_database


@pytest.mark.parametrize(
    "fraction, ms",
    [("", 0), (".1", 100), (".85", 850), (".05", 50), (".085", 85), (".123", 123)],
)
def test_fraction_of_second(fraction, ms):
    timestamp = OPTC_datetime_to_timestamp_US(f"2019-09-24T10:45:04{fraction}-04:00")
    assert timestamp == (1569336304 * 1000 + ms) * 1_000_000
