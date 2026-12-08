"""A run that stops half way leaves the speakers as the user left them.

Every one of these was reproduced against the simulator before the fix: a
reference run interrupted on its third recording left the JBL 603 ms off, and a
speaker that would not mute left every other speaker silenced.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from sim.fake_ma import FakeMusicAssistant, SimulatedRecorder, VirtualClock, mixed_speakers
from sim.virtual_room import RoomConfig, VirtualSpeaker
from speaker_sync.calibration.reference import calibrate_to_reference
from speaker_sync.calibration.restore import preserving
from speaker_sync.calibration.session import calibrate, measure_once


def sendspin_pair():
    edifier = VirtualSpeaker("edifier", "Edifier", 20.0, 2.0, reflections=((6.0, 0.6),))
    jbl = VirtualSpeaker("jbl", "JBL", 720.0, 3.0, reflections=((5.0, 0.7),))
    clock = VirtualClock()
    server = FakeMusicAssistant(
        speakers=[replace(edifier, sign=-1), replace(jbl, sign=-1)],
        clock=clock,
        config=RoomConfig(snr_db=30.0),
        delay_range_ms=(0, 5000),
        delay_key="sendspin_static_delay",
    )
    return server, SimulatedRecorder(server), clock


def failing_on(recorder, take: int):
    calls = {"n": 0}
    original = recorder.stop

    async def stop():
        calls["n"] += 1
        if calls["n"] == take:
            raise RuntimeError("the browser did not finish uploading the recording")
        return await original()

    recorder.stop = stop
    return recorder


def adjust_of(server):
    return {s.player_id: s.sync_adjust_ms for s in server.speakers}


async def muted(server):
    return {p.player_id: p.muted for p in await server.list_players()}


async def test_an_interrupted_reference_run_puts_the_delay_back():
    server, recorder, clock = sendspin_pair()
    failing_on(recorder, take=3)

    with pytest.raises(RuntimeError, match="uploading"):
        async with preserving(server):
            await calibrate_to_reference(
                server, recorder, reference_id="edifier", sleep=clock.sleep
            )

    assert adjust_of(server) == {"edifier": 0, "jbl": 0}
    assert not any((await muted(server)).values())


async def test_a_finished_run_keeps_its_delays_and_lets_go_of_the_group():
    server, recorder, clock = sendspin_pair()

    async with preserving(server):
        await calibrate_to_reference(server, recorder, reference_id="edifier", sleep=clock.sleep)

    assert adjust_of(server)["jbl"] == pytest.approx(703, abs=1)
    assert ("ungroup", ("edifier", "jbl")) in server.log
    assert all(not p.group_members for p in await server.list_players())


async def test_a_speaker_that_will_not_mute_does_not_leave_the_others_silenced():
    clock = VirtualClock()
    server = FakeMusicAssistant(
        speakers=mixed_speakers(), clock=clock, config=RoomConfig(), ignores_mute={"avr"}
    )
    recorder = SimulatedRecorder(server)
    players = [p for p in await server.list_players() if p.is_calibratable]

    with pytest.raises(RuntimeError, match="mute"):
        await measure_once(server, recorder, players, sleep=clock.sleep)

    assert not any((await muted(server)).values())


async def test_a_speaker_the_user_had_muted_stays_muted():
    clock = VirtualClock()
    server = FakeMusicAssistant(speakers=mixed_speakers(), clock=clock, config=RoomConfig())
    recorder = SimulatedRecorder(server)
    await server.set_muted("bt", True)

    async with preserving(server):
        await calibrate(server, recorder, sleep=clock.sleep)

    assert await muted(server) == {"esp32": False, "avr": False, "bt": True}


async def test_an_interrupted_calibration_puts_every_delay_back():
    clock = VirtualClock()
    server = FakeMusicAssistant(speakers=mixed_speakers(), clock=clock, config=RoomConfig())
    recorder = failing_on(SimulatedRecorder(server), take=2)  # the verification pass

    with pytest.raises(RuntimeError):
        async with preserving(server):
            await calibrate(server, recorder, sleep=clock.sleep)

    assert adjust_of(server) == {"esp32": 0, "avr": 0, "bt": 0}


async def test_a_delay_the_server_does_not_record_is_never_restored_to_zero():
    """An unsaved delay reads as 0 while the speaker runs, say, 772 ms. Writing
    0 back after a failure would wipe the user's real setting."""
    from speaker_sync.calibration.restore import PriorState, restore_delays
    from speaker_sync.ma.backend import PlayerInfo

    class Backend:
        writes: list = []

        async def list_players(self):
            return [PlayerInfo("jbl", "JBL", "sendspin", sync_adjust_ms=672)]

        async def set_sync_adjust(self, player_id, value):
            self.writes.append((player_id, value))

    prior = PriorState.of(
        [PlayerInfo("jbl", "JBL", "sendspin", sync_adjust_ms=0, sync_adjust_stored=False)]
    )
    backend = Backend()

    await restore_delays(backend, prior)

    assert backend.writes == []
    assert prior.unknown_delays == frozenset({"jbl"})
