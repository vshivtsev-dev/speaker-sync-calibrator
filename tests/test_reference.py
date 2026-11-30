"""Calibrating against a chosen reference speaker, in a closed loop.

The room is simulated; the loop really measures, writes and measures again,
so convergence here is the same arithmetic that runs against real players.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from sim.fake_ma import FakeMusicAssistant, SimulatedRecorder, VirtualClock, mixed_speakers
from sim.virtual_room import RoomConfig
from speaker_sync.calibration.reference import calibrate_to_reference
from speaker_sync.calibration.session import calibrate


def make_server(speakers=None, **kwargs):
    clock = VirtualClock()
    room = kwargs.pop("room", {})
    server = FakeMusicAssistant(
        speakers=list(speakers or mixed_speakers()),
        clock=clock,
        config=RoomConfig(snr_db=30.0, **room),
        **kwargs,
    )
    return server, SimulatedRecorder(server), clock


def sendspin_server():
    """Advance-only, as Sendspin's ``static_delay_ms`` is: larger plays earlier."""
    speakers = [replace(s, sign=-1) for s in mixed_speakers()]
    return make_server(speakers, delay_range_ms=(0, 5000), delay_key="sendspin_static_delay")


def truth(server: FakeMusicAssistant) -> dict[str, float]:
    return {s.player_id: s.total_latency_ms for s in server.speakers}


async def test_pulls_every_speaker_onto_the_reference():
    server, recorder, clock = make_server()

    report = await calibrate_to_reference(server, recorder, reference_id="bt", sleep=clock.sleep)

    assert report.converged
    assert not report.problems
    arrivals = truth(server)
    for pid in ("esp32", "avr"):
        assert abs(arrivals[pid] - arrivals["bt"]) <= 1.0
    # An exact 1:1 setting needs one correction and one confirming pass.
    assert len(report.steps) == 2


async def test_the_reference_is_never_written():
    server, recorder, clock = make_server()

    report = await calibrate_to_reference(server, recorder, reference_id="avr", sleep=clock.sleep)

    assert report.converged
    assert all(pid != "avr" for pid, _ in server.writes)
    # A faster reference than the slowest means someone is pulled *earlier*.
    final = {s.player_id: s.final_adjust_ms for s in report.speakers}
    assert final["avr"] == 0
    assert final["bt"] < 0 < final["esp32"]


async def test_a_setting_that_does_not_move_one_to_one_still_converges():
    """The case the loop exists for: the player moves 0.8 ms per ms written.

    A one-shot calibration writes the modelled correction and stops a fifth of
    the way short; the loop measures what the write did and finishes the job.
    """
    speakers = [
        replace(s, adjust_scale=0.8) if s.player_id == "esp32" else s for s in mixed_speakers()
    ]

    one_shot, recorder, clock = make_server(speakers)
    once = await calibrate(one_shot, recorder, sleep=clock.sleep)
    arrivals = truth(one_shot)
    assert abs(arrivals["esp32"] - arrivals["bt"]) > 20.0
    assert once.spread_after_ms > 20.0

    server, recorder, clock = make_server(speakers)
    report = await calibrate_to_reference(server, recorder, reference_id="bt", sleep=clock.sleep)

    arrivals = truth(server)
    assert report.converged
    assert abs(arrivals["esp32"] - arrivals["bt"]) <= 1.0
    assert abs(arrivals["avr"] - arrivals["bt"]) <= 1.0
    esp32 = next(s for s in report.speakers if s.player_id == "esp32")
    assert esp32.learned
    assert esp32.gain == pytest.approx(0.8, abs=0.02)
    assert any("0.80" in p for p in report.problems)


async def test_a_backwards_setting_is_turned_round_without_starting_over():
    speakers = [replace(s, sign=-1) for s in mixed_speakers()]
    server, recorder, clock = make_server(speakers)

    report = await calibrate_to_reference(
        server, recorder, reference_id="bt", sign=1, sleep=clock.sleep
    )

    arrivals = truth(server)
    assert report.converged
    assert abs(arrivals["esp32"] - arrivals["bt"]) <= 1.0
    assert abs(arrivals["avr"] - arrivals["bt"]) <= 1.0
    assert report.observed_sign == -1


async def test_a_speaker_out_of_range_is_named_with_advice():
    """An advance-only setting cannot delay anyone, so a fast reference can
    only be met by speakers already slower than it."""
    server, recorder, clock = sendspin_server()

    report = await calibrate_to_reference(server, recorder, reference_id="avr", sleep=clock.sleep)

    assert not report.converged
    esp32 = next(s for s in report.speakers if s.player_id == "esp32")
    assert esp32.limited
    assert any("esp32" in p.lower() or "Кухня" in p for p in report.problems)
    # The slower speaker *could* be pulled forward, and was.
    arrivals = truth(server)
    assert abs(arrivals["bt"] - arrivals["avr"]) <= 1.0


async def test_the_fastest_reference_suits_an_advance_only_setting():
    server, recorder, clock = sendspin_server()

    report = await calibrate_to_reference(server, recorder, reference_id="esp32", sleep=clock.sleep)

    assert report.converged
    arrivals = truth(server)
    assert max(arrivals.values()) - min(arrivals.values()) <= 1.0


async def test_a_speaker_that_ignores_the_write_is_named_not_hammered():
    speakers = [
        replace(s, adjust_scale=0.0) if s.player_id == "esp32" else s for s in mixed_speakers()
    ]
    server, recorder, clock = make_server(speakers)

    report = await calibrate_to_reference(server, recorder, reference_id="bt", sleep=clock.sleep)

    assert not report.converged
    assert sum(1 for pid, _ in server.writes if pid == "esp32") == 1
    esp32 = next(s for s in report.speakers if s.player_id == "esp32")
    assert esp32.unresponsive


async def test_an_already_aligned_system_writes_nothing():
    server, recorder, clock = make_server()
    await calibrate_to_reference(server, recorder, reference_id="bt", sleep=clock.sleep)
    server.writes.clear()

    again = await calibrate_to_reference(server, recorder, reference_id="bt", sleep=clock.sleep)

    assert again.converged
    assert server.writes == []
    assert len(again.steps) == 1


async def test_a_reference_that_is_not_taking_part_is_refused():
    server, recorder, clock = make_server()

    with pytest.raises(ValueError):
        await calibrate_to_reference(server, recorder, reference_id="nope", sleep=clock.sleep)
