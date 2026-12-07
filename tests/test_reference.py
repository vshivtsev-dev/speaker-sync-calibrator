"""Calibrating against a reference speaker by ear, with the microphone as the ear.

The reference and one other speaker play together; the room is simulated, so
the clicks the loop has to tell apart are rendered, not handed to it.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from sim.fake_ma import FakeMusicAssistant, SimulatedRecorder, VirtualClock, mixed_speakers
from sim.virtual_room import RoomConfig, VirtualSpeaker
from speaker_sync.calibration.reference import (
    Click,
    calibrate_to_reference,
    hear_pair,
    solve_step,
)


def make_server(speakers=None, *, room=None, **kwargs):
    clock = VirtualClock()
    server = FakeMusicAssistant(
        speakers=list(speakers or mixed_speakers()),
        clock=clock,
        config=RoomConfig(**{"snr_db": 30.0, **(room or {})}),
        **kwargs,
    )
    return server, SimulatedRecorder(server), clock


def sendspin(speakers):
    """Sendspin's delay plays a speaker *earlier* the larger it is, 0–5000 ms."""
    return {
        "speakers": [replace(s, sign=-1) for s in speakers],
        "delay_range_ms": (0, 5000),
        "delay_key": "sendspin_static_delay",
    }


def truth(server: FakeMusicAssistant) -> dict[str, float]:
    return {s.player_id: s.total_latency_ms for s in server.speakers}


def apart(server: FakeMusicAssistant, a: str, b: str) -> float:
    arrivals = truth(server)
    return abs(arrivals[a] - arrivals[b])


def muted_rounds(server: FakeMusicAssistant) -> list[tuple]:
    return [entry for entry in server.log if entry[0] == "mute" and entry[2]]


async def test_a_bluetooth_bridge_700_ms_behind_is_pulled_onto_the_reference():
    """The live case: a wired Edifier as the reference and a JBL behind a
    Sendspin Bluetooth bridge, about 700 ms late. Set by ear, 700 was right;
    the solo-round calibration aliased the gap and wrote nonsense."""
    edifier = VirtualSpeaker("edifier", "Edifier R1280T", 20.0, 2.0, reflections=((6.0, 0.6),))
    jbl = VirtualSpeaker("jbl", "JBL Charge 5", 720.0, 3.0, reflections=((5.0, 0.7),))
    server, recorder, clock = make_server(**sendspin([edifier, jbl]))

    report = await calibrate_to_reference(
        server, recorder, reference_id="edifier", sleep=clock.sleep
    )

    assert report.converged
    assert not report.problems
    assert apart(server, "edifier", "jbl") <= 1.0
    jbl_result = next(s for s in report.speakers if s.player_id == "jbl")
    assert jbl_result.final_adjust_ms == pytest.approx(703, abs=1)
    assert report.together_clicks == 1
    # The closing check is a short tick, not a sweep, as heard by ear.
    assert server.config.pulse == "click"
    # Two speakers: nobody is ever muted, they always play together.
    assert muted_rounds(server) == []


async def test_the_reference_is_never_written():
    server, recorder, clock = make_server()

    report = await calibrate_to_reference(server, recorder, reference_id="avr", sleep=clock.sleep)

    assert report.converged
    assert all(pid != "avr" for pid, _ in server.writes)
    assert apart(server, "esp32", "avr") <= 1.0
    assert apart(server, "bt", "avr") <= 1.0


async def test_three_speakers_pair_with_the_reference_in_turn():
    server, recorder, clock = make_server()

    report = await calibrate_to_reference(server, recorder, reference_id="bt", sleep=clock.sleep)

    assert report.converged
    assert report.together_clicks == 1
    # The third speaker sits out while the other is paired with the reference.
    assert {pid for _, pid, _ in muted_rounds(server)} == {"esp32", "avr"}


async def test_a_setting_that_does_not_move_one_to_one_still_converges():
    speakers = [
        replace(s, adjust_scale=0.8) if s.player_id == "esp32" else s for s in mixed_speakers()
    ]
    server, recorder, clock = make_server(speakers)

    report = await calibrate_to_reference(server, recorder, reference_id="bt", sleep=clock.sleep)

    assert report.converged
    assert apart(server, "esp32", "bt") <= 1.0
    esp32 = next(s for s in report.speakers if s.player_id == "esp32")
    assert esp32.gain == pytest.approx(0.8, abs=0.02)


async def test_a_setting_that_runs_the_other_way_converges_all_the_same():
    """Which click is whose and which way the knob runs are one question with
    two gaps: flipping both gives the same delay to write, so a wrong guess
    about the direction costs nothing."""
    server, recorder, clock = make_server([replace(s, sign=-1) for s in mixed_speakers()])

    report = await calibrate_to_reference(
        server, recorder, reference_id="bt", sign=1, sleep=clock.sleep
    )

    assert report.converged
    assert apart(server, "esp32", "bt") <= 1.0
    assert apart(server, "avr", "bt") <= 1.0


async def test_loud_reflections_do_not_pass_for_a_second_speaker():
    speakers = [replace(s, reflections=((7.0, 1.4), (18.0, 0.8))) for s in mixed_speakers()]
    server, recorder, clock = make_server(speakers)

    report = await calibrate_to_reference(server, recorder, reference_id="bt", sleep=clock.sleep)

    assert report.converged
    assert apart(server, "esp32", "bt") <= 1.0
    assert apart(server, "avr", "bt") <= 1.0


async def test_a_noisy_room_still_converges():
    server, recorder, clock = make_server(room={"snr_db": -20.0})

    report = await calibrate_to_reference(server, recorder, reference_id="bt", sleep=clock.sleep)

    assert report.converged
    assert apart(server, "esp32", "bt") <= 1.0


async def test_a_silent_speaker_is_named_and_left_alone():
    speakers = [replace(s, gain=0.0) if s.player_id == "esp32" else s for s in mixed_speakers()]
    server, recorder, clock = make_server(speakers)

    report = await calibrate_to_reference(server, recorder, reference_id="bt", sleep=clock.sleep)

    assert not report.converged
    esp32 = next(s for s in report.speakers if s.player_id == "esp32")
    assert esp32.final_adjust_ms == esp32.start_adjust_ms == 0
    assert any("Кухня" in p and "one click" in p for p in report.problems)
    # The other speaker is still aligned.
    assert apart(server, "avr", "bt") <= 1.0


async def test_a_speaker_that_ignores_the_write_is_put_back():
    speakers = [
        replace(s, adjust_scale=0.0) if s.player_id == "esp32" else s for s in mixed_speakers()
    ]
    server, recorder, clock = make_server(speakers)

    report = await calibrate_to_reference(server, recorder, reference_id="bt", sleep=clock.sleep)

    esp32 = next(s for s in report.speakers if s.player_id == "esp32")
    assert esp32.unresponsive
    assert esp32.final_adjust_ms == 0
    # The closing ticks hear it too: two separate clicks per beat.
    assert report.together_clicks == 2
    assert [w for w in server.writes if w[0] == "esp32"][-1] == ("esp32", 0)


async def test_out_of_range_is_named():
    """Advance-only: a speaker faster than the reference cannot be delayed."""
    server, recorder, clock = make_server(**sendspin(mixed_speakers()))

    report = await calibrate_to_reference(server, recorder, reference_id="avr", sleep=clock.sleep)

    assert not report.converged
    esp32 = next(s for s in report.speakers if s.player_id == "esp32")
    assert esp32.limited
    assert apart(server, "bt", "avr") <= 1.0


async def test_an_aligned_pair_is_confirmed_and_left_where_it_was():
    server, recorder, clock = make_server()
    await calibrate_to_reference(server, recorder, reference_id="bt", sleep=clock.sleep)
    before = {s.player_id: s.sync_adjust_ms for s in server.speakers}

    again = await calibrate_to_reference(server, recorder, reference_id="bt", sleep=clock.sleep)

    assert again.converged
    assert {s.player_id: s.sync_adjust_ms for s in server.speakers} == before
    assert all(len(s.history_ms) == 1 for s in again.speakers if s.player_id != "bt")


async def test_a_reference_that_is_not_taking_part_is_refused():
    server, recorder, clock = make_server()

    with pytest.raises(ValueError):
        await calibrate_to_reference(server, recorder, reference_id="nope", sleep=clock.sleep)


# ------------------------------------------------------------------ reasoning


def test_two_gaps_say_whose_click_is_whose():
    """Speaker 50 ms late at its current delay of 100, setting delays (+1).
    At 0 it is 50 ms early, at 200 it is 150 ms late: gaps 50 and 150."""
    offset, gain, exact = solve_step((0, 200), (50.0, 150.0), current=100, expected_sign=1)

    assert exact
    assert gain == pytest.approx(1.0)
    assert offset == pytest.approx(50.0)


def test_the_direction_of_the_setting_decides_an_otherwise_symmetric_case():
    late = solve_step((0, 200), (700.0, 500.0), current=0, expected_sign=-1)
    assert late is not None
    assert late[0] == pytest.approx(700.0)
    assert late[1] == pytest.approx(-1.0)


def test_one_click_at_both_settings_is_no_answer():
    assert solve_step((0, 200), (None, None), current=100, expected_sign=1) is None


def test_beats_with_one_click_win_when_they_are_the_majority():
    beats = [[Click(10.0, 1.0)]] * 2 + [[Click(10.0, 1.0)]] * 3 + [[Click(5, 1), Click(9, 1)]]
    hearing = hear_pair(beats)
    assert hearing.gap_ms is None
    assert not hearing.silent


async def test_a_correction_nobody_measured_is_not_reported_as_converged():
    """With the steps used up, the last offset is a prediction. It used to count
    towards "converged", which is exactly what a speaker that does not move
    one-to-one gets wrong."""
    edifier = VirtualSpeaker("edifier", "Edifier R1280T", 20.0, 2.0, reflections=((6.0, 0.6),))
    jbl = VirtualSpeaker("jbl", "JBL Charge 5", 720.0, 3.0, reflections=((5.0, 0.7),))
    server, recorder, clock = make_server(**sendspin([edifier, jbl]))

    report = await calibrate_to_reference(
        server, recorder, reference_id="edifier", max_steps=1, sleep=clock.sleep
    )

    jbl_result = next(s for s in report.speakers if s.player_id == "jbl")
    assert abs(jbl_result.final_offset_ms) <= 1.0  # predicted to be there…
    assert not jbl_result.confirmed  # …but not measured
    assert not report.converged
    assert any("ran out before it was measured" in p for p in report.problems)
