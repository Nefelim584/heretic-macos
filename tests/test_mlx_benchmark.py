# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025-2026  Philipp Emanuel Weidmann <pew@worldwidemann.com> + contributors

import pytest
from benchmark_mlx import _parse_power, _power_report

BATTERY = "Now drawing from 'Battery Power'\n -InternalBattery-0  54%; discharging"
AC = "Now drawing from 'AC Power'"
LOW = "Currently in use:\n powernap 1\n lowpowermode         1\n"


def test_power_report_ignores_battery_drain_and_unrelated_settings() -> None:
    before = _parse_power(BATTERY, LOW)
    after = _parse_power(BATTERY.replace("54%", "52%"), "\tlowpowermode\t1\n")
    report = _power_report(before, after)
    assert report["status"] == "matched"
    expected = {"source": "Battery Power", "modes": {"lowpowermode": 1}}
    assert report["before"] == report["after"] == expected


@pytest.mark.parametrize(
    "start, end, status",
    [
        ((AC, LOW), (BATTERY, LOW), "changed"),
        ((AC, "powermode 0"), (AC, "powermode 2"), "changed"),
        ((BATTERY, LOW), (BATTERY, "lowpowermode 0"), "changed"),
        ((AC, ""), (BATTERY, ""), "changed"),
        ((AC, LOW), (AC, "lowpowermode unavailable"), "unknown"),
        (("", LOW), ("", LOW), "unknown"),
        (("", ""), ("", ""), "unknown"),
    ],
)
def test_power_report_flags_incomparable_times(start, end, status, capsys) -> None:
    report = _power_report(_parse_power(*start), _parse_power(*end))
    assert report["status"] == status
    assert "do not compare times" in capsys.readouterr().err
