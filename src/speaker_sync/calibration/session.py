"""Driving a calibration session end to end.

One acoustic pass looks like this: put every speaker in one group, start the
microphone, start the track, and walk the mute state forward one round at a
time so exactly one speaker is audible during each stretch of chirps. Then
detect, analyse, solve, write the corrections back, and measure again to prove
the result rather than assert it.

The verification pass is not decoration. It is what catches a wrong sign
convention, a player that ignored the write, and a room that moved between
passes — all failures that would otherwise leave the user with a confident
report and worse sound than before.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np

from speaker_sync.calibration.measure import (
    MeasurementAnalysis,
    RoundPlan,
    analyze,
    plan_rounds,
    total_chirps,
)
from speaker_sync.calibration.solver import (
    CalibrationSolution,
    PlayerMeasurement,
    solve,
)
from speaker_sync.calibration.together import TogetherCheck, check_together
from speaker_sync.dsp.detect import analytic_correlation, detect_arrivals
from speaker_sync.dsp.signals import (
    DEFAULT_CHIRP_SECONDS,
    DEFAULT_F_END,
    DEFAULT_F_START,
    DEFAULT_PERIOD_SECONDS,
    DEFAULT_SAMPLE_RATE,
    TestSignal,
    build_test_signal,
)
from speaker_sync.i18n import say
from speaker_sync.ma.backend import PlayerInfo, SpeakerBackend

Sleeper = Callable[[float], Awaitable[None]]

ProgressCallback = Callable[[dict], None]
"""Notified as the session advances, so the UI can show which speaker is
playing rather than a spinner for half a minute."""

SignalUrl = "str | Callable[[TestSignal], str]"
"""Where the media server should fetch the test track.

Accepts a callable because the track's length depends on how many speakers are
being calibrated: the URL can then carry the parameters and stay stateless,
rather than the web layer having to stash the current signal somewhere the
audio route can find it."""


def _resolve_url(signal_url, signal: TestSignal) -> str:
    return signal_url(signal) if callable(signal_url) else signal_url


def _report(progress: ProgressCallback | None, **event) -> None:
    if progress is not None:
        progress(event)


class Recorder(Protocol):
    """Whatever is holding the microphone — a browser, or the simulator."""

    async def start(self, signal: TestSignal) -> None: ...

    async def stop(self) -> tuple[np.ndarray, int]:
        """Return the recording and its sample rate."""


@dataclass(frozen=True)
class SessionConfig:
    chirps_per_round: int = 5
    """Chirps each speaker gets, before the guard is deducted.

    This is the session's main trade-off. The default leaves three readings
    per speaker: enough for the median to shrug off a single bad one, and a
    ~26 s pass for three speakers. Raising it buys margin in two places at
    once — the median gets harder to move, and the outlier check in
    :mod:`speaker_sync.calibration.measure` gets more evidence to notice a glitch
    with — at a directly proportional cost in session length, doubled because
    the run is measured and then verified.
    """

    guard_chirps: int = 2
    """Chirps discarded at the start of each round.

    They absorb the delay between issuing a mute and it taking effect, which
    is the only place network latency touches the measurement. At the default
    settings this leaves about 2.25 seconds of slack.
    """
    period_seconds: float = DEFAULT_PERIOD_SECONDS
    chirp_seconds: float = DEFAULT_CHIRP_SECONDS
    f_start: float = DEFAULT_F_START
    f_end: float = DEFAULT_F_END
    track_sample_rate: int = DEFAULT_SAMPLE_RATE
    settle_seconds: float = 0.35
    """Pause after a mute change before the round's chirps start counting."""

    def build_signal(self, chirp_count: int) -> TestSignal:
        return build_test_signal(
            chirp_count=chirp_count,
            period_seconds=self.period_seconds,
            chirp_seconds=self.chirp_seconds,
            f_start=self.f_start,
            f_end=self.f_end,
            sample_rate=self.track_sample_rate,
        )


@dataclass(frozen=True)
class MeasurementPass:
    analysis: MeasurementAnalysis
    rounds: tuple[RoundPlan, ...]
    signal: TestSignal
    sample_rate: int
    together: TogetherCheck | None = None
    """How the speakers lined up with all of them playing, when the pass
    ended with such a round."""

    @property
    def latencies_ms(self) -> dict[str, float]:
        return {pid: r.latency_ms for pid, r in self.analysis.readings.items()}

    def relative_spread_ms(self) -> float:
        values = list(self.latencies_ms.values())
        return max(values) - min(values) if len(values) >= 2 else 0.0


@dataclass(frozen=True)
class CalibrationReport:
    before: MeasurementPass
    solution: CalibrationSolution
    after: MeasurementPass | None = None
    applied: tuple[tuple[str, int], ...] = ()
    sign: int = 1
    """The convention the corrections were finally written under."""

    observed_sign: int | None = None
    """What the verification pass showed a positive ``sync_adjust`` doing.

    ``None`` when the run produced no evidence either way. When it is set, it
    is worth more than any assumption and worth remembering: establishing it
    otherwise costs two dedicated measurement passes.
    """

    problems: tuple[str, ...] = field(default=())

    @property
    def improved(self) -> bool:
        if self.after is None:
            return False
        return self.after.relative_spread_ms() < self.before.relative_spread_ms()

    @property
    def spread_before_ms(self) -> float:
        return self.before.relative_spread_ms()

    @property
    def spread_after_ms(self) -> float | None:
        return self.after.relative_spread_ms() if self.after else None

    @property
    def together(self) -> TogetherCheck | None:
        return self.after.together if self.after else None


async def measure_once(
    backend: SpeakerBackend,
    recorder: Recorder,
    players: Sequence[PlayerInfo],
    *,
    reference_id: str | None = None,
    config: SessionConfig | None = None,
    signal_url="",
    sleep: Sleeper = asyncio.sleep,
    progress: ProgressCallback | None = None,
    together: bool = False,
) -> MeasurementPass:
    """Run one acoustic pass and return a latency per speaker.

    ``together`` ends the pass with every speaker audible at once and checks
    that round against the solo ones.
    """
    cfg = config or SessionConfig()
    if len(players) < 2:
        raise ValueError("need at least two players to calibrate")

    player_ids = [p.player_id for p in players]
    reference = reference_id or player_ids[0]
    rounds = plan_rounds(
        reference, player_ids, chirps_per_round=cfg.chirps_per_round, together=together
    )
    signal = cfg.build_signal(total_chirps(rounds))

    leader = player_ids[0]
    await backend.set_group(leader, player_ids)
    await confirm_group(backend, leader, player_ids, sleep=sleep)

    # Open the first round's speaker *before* the track starts, not after.
    #
    # Unmuting it afterwards races the stream, and losing that race is not
    # worth a reading — it is worth the whole measurement. The analysis has no
    # other way to find the track's origin than to treat the first chirp it
    # hears as chirp zero, so opening chirps lost to a late unmute slide every
    # round onto the wrong speaker. The result still looks like a result:
    # speakers "measure" each other's arrival times and come out suspiciously
    # aligned.
    # Both directions are checked, and both matter: a speaker that cannot be
    # muted plays through every other speaker's round, and one that cannot be
    # unmuted never sounds at all.
    #
    # The muting sits inside the ``try``: a speaker that refuses to mute makes
    # ``confirm_mute`` raise, and the others must not be left silenced by it.
    recording_started = False
    finished = False
    try:
        for player_id in player_ids:
            await backend.set_muted(player_id, True)
        await confirm_mute(backend, dict.fromkeys(player_ids, True), sleep=sleep)

        opening = rounds[0].player_id
        await backend.set_muted(opening, False)
        await confirm_mute(backend, {opening: False}, sleep=sleep)

        await recorder.start(signal)
        recording_started = True
        audible: str | None = opening

        await backend.play_url(leader, _resolve_url(signal_url, signal))
        for index, plan in enumerate(rounds):
            if plan.is_together:
                for player_id in player_ids:
                    if player_id != audible:
                        await backend.set_muted(player_id, False)
                audible = None
            elif plan.player_id != audible:
                if audible is not None:
                    await backend.set_muted(audible, True)
                await backend.set_muted(plan.player_id, False)
                audible = plan.player_id

            _report(
                progress,
                stage="round",
                round=index + 1,
                rounds=len(rounds),
                player_id=plan.player_id,
            )

            # The first round also absorbs the stream's own start-up delay.
            round_seconds = cfg.chirps_per_round * cfg.period_seconds
            if index == 0:
                round_seconds += cfg.settle_seconds
            await sleep(round_seconds)
        finished = True
    finally:
        try:
            if finished:
                await backend.stop(leader)
                recording, sample_rate = await recorder.stop()
            else:
                # Already failing: tidy up, but let the original error be the
                # one reported rather than whatever the clean-up trips over.
                with contextlib.suppress(Exception):
                    await backend.stop(leader)
                if recording_started:
                    with contextlib.suppress(Exception):
                        await recorder.stop()
        finally:
            for player_id in player_ids:
                with contextlib.suppress(Exception):
                    await backend.set_muted(player_id, False)

    _report(progress, stage="analyzing")

    arrivals = detect_arrivals(
        recording,
        signal.reference(sample_rate),
        period_samples=cfg.period_seconds * sample_rate,
        sample_rate=sample_rate,
        f_start=cfg.f_start,
        f_end=cfg.f_end,
    )
    analysis = analyze(arrivals, rounds, sample_rate=sample_rate, guard_chirps=cfg.guard_chirps)

    check = None
    if together:
        check = check_together(
            analytic_correlation(
                recording,
                signal.reference(sample_rate),
                sample_rate=sample_rate,
                f_start=cfg.f_start,
                f_end=cfg.f_end,
            ),
            arrivals,
            rounds,
            analysis,
            period_samples=cfg.period_seconds * sample_rate,
            sample_rate=sample_rate,
            guard_chirps=cfg.guard_chirps,
        )

    return MeasurementPass(
        analysis=analysis,
        rounds=tuple(rounds),
        signal=signal,
        sample_rate=sample_rate,
        together=check,
    )


GROUP_CONFIRM_TIMEOUT_SECONDS = 4.0
GROUP_POLL_SECONDS = 0.5
MUTE_CONFIRM_TIMEOUT_SECONDS = 4.0


async def confirm_mute(
    backend: SpeakerBackend,
    wanted: dict[str, bool],
    *,
    sleep: Sleeper = asyncio.sleep,
    timeout: float = MUTE_CONFIRM_TIMEOUT_SECONDS,
) -> None:
    """Check the speakers really went quiet before playing anything.

    Muting is what makes a round a solo, and Music Assistant has a per-player
    setting for how — or whether — it can mute at all. A speaker that ignores
    the command plays straight through everyone else's rounds, and the damage
    is not a missing reading: every round then measures the speaker that would
    not shut up, so the speakers come out looking perfectly aligned.

    As with grouping, silence about the state is not a failure. A provider that
    never reports its mute state cannot be checked, and refusing to measure on
    that basis would ground a working setup.
    """
    deadline = timeout
    while True:
        players = {p.player_id: p for p in await backend.list_players()}
        stuck = [
            player_id
            for player_id, muted in wanted.items()
            if player_id in players
            and players[player_id].muted is not None
            and players[player_id].muted != muted
        ]
        if not stuck:
            return
        if deadline <= 0:
            names = ", ".join(f"«{players[pid].name}»" for pid in stuck)
            raise RuntimeError(
                say(
                    en=f"these speakers did not respond to the mute command: {names}. "
                    "The measurement needs exactly one speaker playing in each round, "
                    "otherwise every round measures the same one. Check the mute_control "
                    "setting of these speakers in Music Assistant.",
                    ru=f"эти колонки не отреагировали на команду заглушить: {names}. "
                    "Замер требует, чтобы в каждом круге звучала ровно одна колонка, "
                    "иначе все круги измерят одну и ту же. Проверьте в Music Assistant "
                    "настройку mute_control у этих колонок.",
                )
            )

        await sleep(GROUP_POLL_SECONDS)
        deadline -= GROUP_POLL_SECONDS


async def confirm_group(
    backend: SpeakerBackend,
    leader: str,
    player_ids: Sequence[str],
    *,
    sleep: Sleeper = asyncio.sleep,
    timeout: float = GROUP_CONFIRM_TIMEOUT_SECONDS,
) -> None:
    """Check the speakers really joined the group before playing anything.

    The whole method rests on one stream reaching every speaker at once: that
    common stream is what gives the rounds a shared time base. A speaker that
    silently failed to join is not a degraded measurement, it is no measurement
    — it renders as silence, and the only symptom is "no usable chirps", which
    reads like a microphone problem and sends the user hunting in the room.

    Missing information is not treated as failure. A provider that never
    populates ``group_members`` would otherwise ground a setup that works, so
    the check needs positive evidence of exclusion before it refuses.
    """
    deadline = timeout
    while True:
        players = {p.player_id: p for p in await backend.list_players()}
        grouped = set(players[leader].group_members) if leader in players else set()
        if not grouped:
            return  # nothing reported: no evidence either way

        missing = [pid for pid in player_ids if pid != leader and pid not in grouped]
        if not missing:
            return
        if deadline <= 0:
            raise RuntimeError(_group_failure_message(players, leader, missing))

        # Grouping is a command, not a transaction; the state follows it.
        await sleep(GROUP_POLL_SECONDS)
        deadline -= GROUP_POLL_SECONDS


def _group_failure_message(players: dict, leader: str, missing: Sequence[str]) -> str:
    def describe(player_id: str) -> str:
        player = players.get(player_id)
        return player.name if player else player_id

    names = ", ".join(describe(pid) for pid in missing)
    lines = [
        say(
            en=f"these speakers did not join a group with «{describe(leader)}», "
            f"so they will not hear the test track: {names}.",
            ru=f"эти колонки не встали в одну группу с «{describe(leader)}», "
            f"поэтому они не услышат тестовый трек: {names}.",
        ),
        say(
            en="The measurement compares arrival times of one and the same stream, so "
            "a speaker outside the group cannot be measured.",
            ru="Замер сравнивает время прихода одного и того же потока, так что "
            "колонка вне группы измерена быть не может.",
        ),
    ]

    leader_player = players.get(leader)
    for player_id in missing:
        player = players.get(player_id)
        if player is None or leader_player is None:
            continue
        if not player.can_group_with_player(leader_player):
            lines.append(
                say(
                    en=f"Music Assistant does not group «{player.name}» with "
                    f"«{leader_player.name}» — their providers are incompatible; "
                    "switch one of them off.",
                    ru=f"Music Assistant не объединяет «{player.name}» с «{leader_player.name}» — "
                    "их провайдеры несовместимы; выключите одну из них.",
                )
            )
    return " ".join(lines)


def build_measurements(
    pass_: MeasurementPass, players: Sequence[PlayerInfo]
) -> list[PlayerMeasurement]:
    """Join acoustic readings with the corrections that were in force."""
    by_id = {p.player_id: p for p in players}
    return [
        PlayerMeasurement(
            player_id=player_id,
            name=by_id[player_id].name if player_id in by_id else player_id,
            measured_ms=reading.latency_ms,
            current_adjust_ms=by_id[player_id].sync_adjust_ms if player_id in by_id else 0,
            spread_ms=reading.spread_ms,
            delay_range_ms=by_id[player_id].delay_range_ms if player_id in by_id else None,
            sign=by_id[player_id].delay_sign if player_id in by_id else None,
        )
        for player_id, reading in pass_.analysis.readings.items()
    ]


async def apply_solution(
    backend: SpeakerBackend,
    solution: CalibrationSolution,
    *,
    only_changed: bool = True,
) -> tuple[tuple[str, int], ...]:
    """Write the corrections in one batch.

    Music Assistant marks ``sync_adjust`` as requiring a reload, so each write
    interrupts the player. Batching them at the end of the session keeps that
    to a single disruption instead of one per measurement.

    ``only_changed`` skips the speakers already sitting at their target, which
    is the right thing on a first pass. It has to be off when re-applying after
    a sign correction: a speaker whose new target happens to equal what it
    started at looks unchanged, while the device is actually holding the
    previous attempt's value.
    """
    corrections = solution.changed() if only_changed else solution.corrections
    applied: list[tuple[str, int]] = []
    for correction in corrections:
        await backend.set_sync_adjust(correction.player_id, correction.target_adjust_ms)
        applied.append((correction.player_id, correction.target_adjust_ms))
    return tuple(applied)


MIN_SIGN_EVIDENCE_MS = 20.0
"""Smallest difference in written correction worth reading a direction from."""

SIGN_TOLERANCE = 0.35
"""How far the observed movement may be from the movement asked for."""


def observed_convention(
    before: MeasurementPass,
    after: MeasurementPass,
    solution: CalibrationSolution,
) -> int | None:
    """What a positive ``sync_adjust`` actually did, read off the two passes.

    The verification pass is already a sign probe: corrections of known size
    went in, and the arrival times moved. Comparing two speakers rather than
    looking at one in isolation is what makes it readable — each pass has its
    own arbitrary origin, and the difference between two speakers cancels it,
    exactly as the dedicated probe in :mod:`speaker_sync.calibration.validate`
    does.

    Returns ``1`` when a positive correction delays a player, ``-1`` when it
    advances one, and ``None`` when the evidence is too weak to say — a run
    that wrote nearly equal corrections everywhere, or a player that ignored
    the write.

    Only players whose direction is not already specified count: the question
    is what the session-wide sign should be, and it governs only them.
    """
    points = [
        (
            correction.target_adjust_ms - correction.current_adjust_ms,
            after.latencies_ms[correction.player_id] - before.latencies_ms[correction.player_id],
        )
        for correction in solution.corrections
        if correction.sign is None
        and correction.player_id in before.latencies_ms
        and correction.player_id in after.latencies_ms
    ]
    if len(points) < 2:
        return None

    least, most = min(points), max(points)
    span = most[0] - least[0]
    if span < MIN_SIGN_EVIDENCE_MS:
        return None

    moved = (most[1] - least[1]) / span
    if abs(abs(moved) - 1.0) > SIGN_TOLERANCE:
        return None  # nothing like what was asked for: not a sign question

    return 1 if moved > 0 else -1


INDISTINGUISHABLE_MS = 0.2
"""Closer than two independent speakers plausibly land without help."""


def _check_the_rounds_isolated(
    pass_: MeasurementPass, players: Sequence[PlayerInfo]
) -> list[str]:
    """Notice a measurement in which every round heard the same speaker.

    This is the failure that costs the most to diagnose, because it does not
    look like a failure: if one speaker is audible throughout, every round
    measures that speaker, every reading agrees, and the report announces a
    system already in perfect alignment. It has been caused by an announcement
    overriding mute, by a speaker that never joined the group, and by the
    opening chirps being lost — three different faults with one signature.

    Uncorrected speakers landing within a fraction of a millisecond of each
    other is what gives it away. The corrections in force are what separates
    this from a system that is genuinely aligned: there, the readings agree
    *because* the delays differ, and here nothing is compensating anything.
    """
    latencies = pass_.latencies_ms
    if len(latencies) < 2 or max(latencies.values()) - min(latencies.values()) > (
        INDISTINGUISHABLE_MS
    ):
        return []

    corrections = {p.sync_adjust_ms for p in players if p.player_id in latencies}
    if len(corrections) > 1:
        return []  # they agree because their delays differ — that is alignment

    return [
        say(
            en=f"every speaker measured the same to within {INDISTINGUISHABLE_MS} ms, "
            "although all of them have the same delay set — so the rounds singled no one "
            "out: almost certainly one speaker played throughout and the others stayed "
            "silent. Check that each speaker really plays in its turn.",
            ru=f"все колонки измерились одинаково с точностью до {INDISTINGUISHABLE_MS} мс, "
            "хотя задержка у всех одна и та же — значит, круги никого не выделили: почти "
            "наверняка одна колонка звучала всё время, а остальные молчали. Проверьте, что "
            "каждая колонка действительно звучит в свою очередь.",
        )
    ]


async def calibrate(
    backend: SpeakerBackend,
    recorder: Recorder,
    *,
    reference_id: str | None = None,
    config: SessionConfig | None = None,
    signal_url="",
    sign: int = 1,
    verify: bool = True,
    sleep: Sleeper = asyncio.sleep,
    progress: ProgressCallback | None = None,
) -> CalibrationReport:
    """Measure, correct, and then prove the correction worked."""
    cfg = config or SessionConfig()
    players = [p for p in await backend.list_players() if p.is_calibratable]
    if len(players) < 2:
        raise ValueError(
            say(
                en="need at least two speakers that make a sound and have a delay setting",
                ru="нужно хотя бы две колонки, которые звучат и имеют настройку задержки",
            )
        )

    _report(progress, stage="pass", which="before", players=len(players))
    before = await measure_once(
        backend,
        recorder,
        players,
        reference_id=reference_id,
        config=cfg,
        signal_url=signal_url,
        sleep=sleep,
        progress=progress,
    )
    problems = list(before.analysis.problems)
    problems.extend(_check_the_rounds_isolated(before, players))

    measurements = build_measurements(before, players)
    after: MeasurementPass | None = None
    observed: int | None = None
    corrected_sign = False

    while True:
        solution = solve(measurements, sign=sign)

        writes = solution.corrections if corrected_sign else solution.changed()
        _report(progress, stage="applying", writes=len(writes))
        applied = await apply_solution(backend, solution, only_changed=not corrected_sign)

        if not (verify and applied):
            break

        _report(progress, stage="pass", which="after", players=len(players))
        refreshed = [p for p in await backend.list_players() if p.is_calibratable]
        after = await measure_once(
            backend,
            recorder,
            refreshed,
            reference_id=reference_id,
            config=cfg,
            signal_url=signal_url,
            sleep=sleep,
            progress=progress,
            together=True,
        )
        problems.extend(after.analysis.problems)

        # The verification pass is itself a sign probe: known corrections went
        # in and the arrivals moved. Reading it costs nothing and settles the
        # one question that turns a calibration into its own opposite.
        observed = observed_convention(before, after, solution)
        if observed is not None and observed != sign and not corrected_sign:
            sign = observed
            corrected_sign = True
            problems.append(
                say(
                    en="on this server a positive sync_adjust advances a speaker rather "
                    "than delaying it, so the first attempt doubled the spread instead of "
                    "removing it. The corrections have been written again, the other way "
                    "round.",
                    ru="на этом сервере положительный sync_adjust не задерживает колонку, "
                    "а торопит, поэтому первая попытка удвоила расхождение вместо того чтобы "
                    "его убрать. Поправки записаны заново, в обратную сторону.",
                )
            )
            continue

        if after.together is not None:
            problems.extend(after.together.problems)

        if after.relative_spread_ms() > before.relative_spread_ms():
            problems.append(
                say(
                    en="it got worse after applying — either a speaker ignored the write, "
                    "or sync_adjust on this server runs the other way from what the "
                    "measurement showed",
                    ru="после применения стало хуже — либо колонка проигнорировала запись, "
                    "либо знак sync_adjust на этом сервере не такой, как показал замер",
                )
            )
        break

    return CalibrationReport(
        before=before,
        solution=solution,
        after=after,
        applied=applied,
        sign=sign,
        observed_sign=observed,
        # A fault present in both passes reports itself twice; the reader
        # learns nothing from the repetition. dict preserves first-seen order.
        problems=tuple(dict.fromkeys(problems)),
    )


# ------------------------------------------------------------------ diagnosis

AUDIBLE_SPREAD_MS = 2.0
"""A spread past this is worth calibrating away."""

ECHO_SPREAD_MS = 20.0
"""Past this the second speaker is heard as a separate echo, not as colour."""

FORMAT_SHIFT_TOLERANCE_MS = 1.0
"""A latency that differs by more than this between track formats means a
correction can only suit one of them."""

CHECK_RATES = (44100, 48000)


@dataclass(frozen=True)
class AlignmentCheck:
    """How the speakers line up right now, measured without changing anything."""

    passes: dict[int, MeasurementPass]
    """One pass per track sample rate, the first being the one music uses."""

    names: dict[str, str]
    problems: tuple[str, ...] = field(default=())

    @property
    def main(self) -> MeasurementPass:
        return next(iter(self.passes.values()))

    @property
    def spread_ms(self) -> float:
        return self.main.relative_spread_ms()

    @property
    def together(self) -> TogetherCheck | None:
        return self.main.together

    def offsets_ms(self, rate: int) -> dict[str, float]:
        """Each speaker's arrival after the earliest one, at ``rate``."""
        latencies = self.passes[rate].latencies_ms
        if not latencies:
            return {}
        earliest = min(latencies.values())
        return {pid: value - earliest for pid, value in latencies.items()}

    @property
    def format_shift_ms(self) -> dict[str, float]:
        """How much later each speaker lands at the other rates than at the main one.

        Measured against the first speaker, as a difference of differences:
        every pass has its own arbitrary origin, and only comparing speakers
        within a pass cancels it.
        """
        rates = list(self.passes)
        main = self.passes[rates[0]].latencies_ms
        shifts: dict[str, float] = {}
        for rate in rates[1:]:
            other = self.passes[rate].latencies_ms
            common = [pid for pid in main if pid in other]
            if len(common) < 2:
                continue
            base = common[0]
            for pid in common[1:]:
                shift = (other[pid] - other[base]) - (main[pid] - main[base])
                if abs(shift) > abs(shifts.get(pid, 0.0)):
                    shifts[pid] = shift
        return shifts

    @property
    def in_sync(self) -> bool:
        return not self.problems and self.spread_ms <= AUDIBLE_SPREAD_MS


async def check_alignment(
    backend: SpeakerBackend,
    recorder: Recorder,
    *,
    config: SessionConfig | None = None,
    signal_url="",
    sample_rates: Sequence[int] = CHECK_RATES,
    sleep: Sleeper = asyncio.sleep,
    progress: ProgressCallback | None = None,
) -> AlignmentCheck:
    """Measure the group as it stands, in each track format, and write nothing.

    This is what answers "I still hear an echo": whether the corrections in
    force hold, whether they hold with everyone playing, and whether a
    speaker's latency depends on the format of what it plays — the one thing
    a calibration in a single format cannot see.
    """
    cfg = config or SessionConfig()
    players = [p for p in await backend.list_players() if p.is_calibratable]
    if len(players) < 2:
        raise ValueError(
            say(
                en="need at least two speakers that make a sound and have a delay setting",
                ru="нужно хотя бы две колонки, которые звучат и имеют настройку задержки",
            )
        )

    passes: dict[int, MeasurementPass] = {}
    problems: list[str] = []
    for rate in sample_rates:
        _report(progress, stage="pass", which="check", rate=rate, players=len(players))
        pass_ = await measure_once(
            backend,
            recorder,
            players,
            config=replace(cfg, track_sample_rate=rate),
            signal_url=signal_url,
            sleep=sleep,
            progress=progress,
            together=True,
        )
        passes[rate] = pass_
        problems.extend(pass_.analysis.problems)
        if pass_.together is not None:
            problems.extend(pass_.together.problems)

    names = {p.player_id: p.name for p in players}
    check = AlignmentCheck(passes=passes, names=names)

    spread = check.spread_ms
    if spread > ECHO_SPREAD_MS:
        problems.append(
            say(
                en=f"the speakers are {spread:.0f} ms apart right now — that is heard as an "
                "echo. Run a calibration.",
                ru=f"колонки сейчас расходятся на {spread:.0f} мс — это слышно как эхо. "
                "Запустите калибровку.",
            )
        )
    elif spread > AUDIBLE_SPREAD_MS:
        problems.append(
            say(
                en=f"the speakers are {spread:.1f} ms apart right now — run a calibration.",
                ru=f"колонки сейчас расходятся на {spread:.1f} мс — запустите калибровку.",
            )
        )

    main_rate, *other_rates = list(passes)
    for pid, shift in check.format_shift_ms.items():
        if abs(shift) <= FORMAT_SHIFT_TOLERANCE_MS:
            continue
        other = ", ".join(f"{r / 1000:g}" for r in other_rates)
        direction_en = "later" if shift > 0 else "earlier"
        direction_ru = "позже" if shift > 0 else "раньше"
        problems.append(
            say(
                en=f"«{names.get(pid, pid)}» plays {abs(shift):.1f} ms {direction_en} at "
                f"{other} kHz than at {main_rate / 1000:g} kHz — its latency depends on the "
                "format, so one correction cannot suit both. Calibration uses "
                f"{main_rate / 1000:g} kHz, the format most music is in.",
                ru=f"«{names.get(pid, pid)}» на {other} кГц звучит на {abs(shift):.1f} мс "
                f"{direction_ru}, чем на {main_rate / 1000:g} кГц — её задержка зависит от "
                "формата, и одна поправка не подойдёт обоим. Калибровка идёт на "
                f"{main_rate / 1000:g} кГц — в этом формате большая часть музыки.",
            )
        )

    return replace(check, problems=tuple(dict.fromkeys(problems)))


async def play_listening_test(
    backend: SpeakerBackend,
    url: str,
    *,
    sleep: Sleeper = asyncio.sleep,
) -> list[PlayerInfo]:
    """Play the click track on every speaker at once, for judging by ear.

    Nothing is recorded: the listener is the instrument. The speakers are
    grouped and unmuted exactly as for a measurement, so what is heard is what
    the calibration aligned.
    """
    players = [p for p in await backend.list_players() if p.is_calibratable]
    if len(players) < 2:
        raise ValueError(
            say(
                en="need at least two speakers to compare",
                ru="для сравнения нужно хотя бы две колонки",
            )
        )
    player_ids = [p.player_id for p in players]
    leader = player_ids[0]
    await backend.set_group(leader, player_ids)
    await confirm_group(backend, leader, player_ids, sleep=sleep)
    for player_id in player_ids:
        await backend.set_muted(player_id, False)
    await backend.play_url(leader, url)
    return players
