"""art-rium's Leitstand tile: what waits for the phone, and what is overdue."""
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from routers.kachel import build_kachel

NOW = datetime(2026, 11, 21, 12, tzinfo=timezone.utc)


def _post(hours, kind="feed", target="handover", status="scheduled"):
    return SimpleNamespace(scheduled_at=NOW + timedelta(hours=hours), kind=kind,
                           dispatch_target=target, status=status)


def test_nothing_waiting_is_ok():
    k = build_kachel([], 0, {"reachable": True, "running": 0, "pending": 0}, NOW)
    assert k["ton"] == "ok" and k["zeilen"][0]["wert"] == "frei"
    assert k["zeilen"][1]["wert"] == "0" and len(k["zeilen"]) == 2


def test_an_overdue_handover_turns_amber_and_the_next_one_is_named():
    k = build_kachel([_post(-3), _post(5, kind="story")], 2,
                     {"reachable": False}, NOW)
    assert k["ton"] == "warn" and "überfällig" in k["hinweise"][0]
    assert k["zeilen"][0]["wert"] == "2 Jobs · ComfyUI aus"
    assert k["zeilen"][1]["wert"] == "2"
    assert k["zeilen"][2]["wert"].endswith("Story")
    assert len(k["zeilen"]) <= 4
