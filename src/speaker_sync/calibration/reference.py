"""Calibrating against one speaker chosen as the reference, in a closed loop.

The one-shot calibration measures, computes every correction from a model of
what a delay write does, writes once and verifies. That model is "a write of
N ms moves the arrival by exactly N ms, in the direction the convention says".
When a player does not behave like that — its delay is applied with a
different scale, a write makes it resync onto a slightly different buffer
position, the direction is not what was assumed — the verification pass shows
the error but nothing removes it.

This is the procedure a person follows by ear with a metronome, done with the
microphone: one speaker is the reference and is never touched, every other
speaker is measured *against it*, its delay is moved by the offset, and the
group is measured again. The loop repeats until each speaker lands within
tolerance of the reference, or runs out of passes.

Every reading is a difference against the reference taken in the same
unbroken recording, so whatever the phone adds on its way in — input latency,
buffering, the start-up of the recording — is common to both and cancels.

What the loop learns per speaker is the *gain* of its delay setting: how far
the arrival actually moved for the milliseconds that were written. A player
that turns out to run the other way gets its direction flipped on the next
step instead of the whole run being redone, and a player that did not move at
all is named rather than written to again and again.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass, field

from speaker_sync.calibration.session import (
    MeasurementPass,
    ProgressCallback,
    Recorder,
    SessionConfig,
    Sleeper,
    _check_the_rounds_isolated,
    _report,
    measure_once,
)
from speaker_sync.calibration.solver import SYNC_ADJUST_LIMIT_MS
from speaker_sync.calibration.together import TogetherCheck
from speaker_sync.i18n import say
from speaker_sync.ma.backend import PlayerInfo, SpeakerBackend

DEFAULT_TOLERANCE_MS = 1.0
"""Within this of the reference a speaker is left alone.

Two copies of a sound closer than about a millisecond fuse completely (the
precedence effect), and the setting itself only takes whole milliseconds, so
asking for less would chase rounding.
"""

DEFAULT_MAX_PASSES = 5
"""Measurements in one run, the first included: up to four correction steps.

With an exact 1:1 setting the second pass already confirms; the rest is
room for a setting that does not do what it is told the first time.
"""

MIN_GAIN_EVIDENCE_MS = 3.0
"""Smallest write worth learning a speaker's gain from.

Readings scatter by a few hundredths of a millisecond, plus up to half a
millisecond of rounding in the setting itself; below a few milliseconds the
ratio would be mostly that.
"""

IGNORED_GAIN = 0.25
"""A speaker that moved less than this fraction of what was written did not
take the write."""

GAIN_LIMITS = (0.5, 2.0)
"""How far a learned gain may stray from 1 before it is not trusted.

A gain outside this is more likely a glitch in one of the two passes than a
property of the player, and acting on it would overshoot."""


@dataclass(frozen=True)
class ReferenceStep:
    """One measurement of the loop and the delays that were in force for it."""

    pass_: MeasurementPass
    offsets_ms: dict[str, float]
    """Each speaker's arrival minus the reference's; positive is late."""

    adjust_ms: dict[str, int]

    @property
    def worst_ms(self) -> float:
        return max((abs(v) for v in self.offsets_ms.values()), default=0.0)


@dataclass(frozen=True)
class ReferenceSpeaker:
    player_id: str
    name: str
    start_adjust_ms: int
    final_adjust_ms: int
    first_offset_ms: float | None
    final_offset_ms: float | None
    gain: float
    """How far the arrival moved per millisecond written: ``1`` for a delay,
    ``-1`` for an advance, as learned in this run or assumed when no write
    gave evidence."""

    learned: bool = False
    limited: bool = False
    """The setting reached the end of its range before the speaker caught up."""

    unresponsive: bool = False
    """A write moved nothing, so no more were made."""

    sign_known: bool = False
    """The direction of this speaker's setting is specified rather than probed."""


@dataclass(frozen=True)
class ReferenceReport:
    reference_id: str
    tolerance_ms: float
    steps: tuple[ReferenceStep, ...]
    speakers: tuple[ReferenceSpeaker, ...]
    converged: bool
    applied: tuple[tuple[str, int], ...] = ()
    """Every write, in order, across all steps."""

    sign: int = 1
    """The session-wide convention the run started from."""

    observed_sign: int | None = None
    """What the speakers with no specified direction agreed a positive delay
    does, when at least one of them gave evidence and none disagreed."""

    problems: tuple[str, ...] = field(default=())

    @property
    def reference_name(self) -> str:
        return next(
            (s.name for s in self.speakers if s.player_id == self.reference_id),
            self.reference_id,
        )

    @property
    def spread_before_ms(self) -> float:
        return self.steps[0].pass_.relative_spread_ms()

    @property
    def spread_after_ms(self) -> float | None:
        return self.steps[-1].pass_.relative_spread_ms() if len(self.steps) > 1 else None

    @property
    def worst_before_ms(self) -> float:
        return self.steps[0].worst_ms

    @property
    def worst_after_ms(self) -> float:
        return self.steps[-1].worst_ms

    @property
    def together(self) -> TogetherCheck | None:
        return self.steps[-1].pass_.together

    @property
    def improved(self) -> bool:
        return self.converged or (
            len(self.steps) > 1 and self.worst_after_ms < self.worst_before_ms
        )


def _bounds(player: PlayerInfo) -> tuple[int, int]:
    if player.delay_range_ms is None:
        return -SYNC_ADJUST_LIMIT_MS, SYNC_ADJUST_LIMIT_MS
    return player.delay_range_ms


def _offsets(pass_: MeasurementPass, reference_id: str) -> dict[str, float]:
    latencies = pass_.latencies_ms
    base = latencies[reference_id]
    return {pid: value - base for pid, value in latencies.items() if pid != reference_id}


async def calibrate_to_reference(
    backend: SpeakerBackend,
    recorder: Recorder,
    *,
    reference_id: str,
    config: SessionConfig | None = None,
    signal_url="",
    sign: int = 1,
    tolerance_ms: float = DEFAULT_TOLERANCE_MS,
    max_passes: int = DEFAULT_MAX_PASSES,
    sleep: Sleeper = asyncio.sleep,
    progress: ProgressCallback | None = None,
) -> ReferenceReport:
    """Pull every speaker onto the reference: measure, adjust, measure again.

    The reference's own delay is never written. Each other speaker's delay is
    moved by its measured offset from the reference, divided by what the
    previous step showed a millisecond of delay actually does on that speaker,
    until every speaker is within ``tolerance_ms`` or ``max_passes``
    measurements have been made. Every pass after the first ends with all
    speakers playing at once, so the last one also confirms the result the way
    it is heard.
    """
    if max_passes < 1:
        raise ValueError(f"max_passes must be >= 1, got {max_passes}")
    if tolerance_ms < 0.5:
        # The setting is whole milliseconds: half of one is the best it can do.
        raise ValueError(f"tolerance_ms must be at least 0.5, got {tolerance_ms}")

    cfg = config or SessionConfig()
    players = [p for p in await backend.list_players() if p.is_calibratable]
    if len(players) < 2:
        raise ValueError(
            say(
                en="need at least two speakers that make a sound and have a delay setting",
                ru="нужно хотя бы две колонки, которые звучат и имеют настройку задержки",
            )
        )
    by_id = {p.player_id: p for p in players}
    if reference_id not in by_id:
        raise ValueError(
            say(
                en="the reference speaker is not taking part in calibration — pick one of "
                "the speakers that are switched on",
                ru="опорная колонка не участвует в калибровке — выберите одну из включённых "
                "колонок",
            )
        )
    # The reference opens the round plan, and the leader of the group is the
    # first in the list; keeping it first makes it both.
    players = [by_id[reference_id], *[p for p in players if p.player_id != reference_id]]
    names = {p.player_id: p.name for p in players}

    adjust = {p.player_id: p.sync_adjust_ms for p in players}
    start_adjust = dict(adjust)
    gain = {p.player_id: float(p.delay_sign or sign) for p in players}
    learned: set[str] = set()
    limited: set[str] = set()
    unresponsive: set[str] = set()
    problems: list[str] = []
    applied: list[tuple[str, int]] = []
    steps: list[ReferenceStep] = []
    last_write: dict[str, int] = {}

    for index in range(max_passes):
        _report(
            progress,
            stage="pass",
            which="reference",
            iteration=index + 1,
            passes=max_passes,
            players=len(players),
        )
        pass_ = await measure_once(
            backend,
            recorder,
            players,
            reference_id=reference_id,
            config=cfg,
            signal_url=signal_url,
            sleep=sleep,
            progress=progress,
            together=index > 0,
        )
        problems.extend(pass_.analysis.problems)
        if index == 0:
            problems.extend(_check_the_rounds_isolated(pass_, players))

        if reference_id not in pass_.latencies_ms:
            problems.append(
                say(
                    en=f"the reference «{names[reference_id]}» was not heard, so nothing "
                    "could be measured against it. Check that it plays, or pick another.",
                    ru=f"опорную колонку «{names[reference_id]}» не было слышно, и мерить "
                    "остальных не от чего. Проверьте, что она играет, или выберите другую.",
                )
            )
            break

        offsets = _offsets(pass_, reference_id)
        step = ReferenceStep(pass_=pass_, offsets_ms=offsets, adjust_ms=dict(adjust))

        # What the last write actually did, per speaker. The reference is the
        # yardstick for both passes, so a speaker's change in offset is its
        # own movement alone.
        if steps:
            previous = steps[-1].offsets_ms
            for pid, written in last_write.items():
                if pid not in offsets or pid not in previous or abs(written) < MIN_GAIN_EVIDENCE_MS:
                    continue
                ratio = (offsets[pid] - previous[pid]) / written
                if abs(ratio) < IGNORED_GAIN:
                    unresponsive.add(pid)
                    continue
                low, high = GAIN_LIMITS
                gain[pid] = (1.0 if ratio > 0 else -1.0) * min(max(abs(ratio), low), high)
                learned.add(pid)

        steps.append(step)
        _report(
            progress,
            stage="offsets",
            iteration=index + 1,
            worst_ms=round(step.worst_ms, 2),
            offsets_ms={pid: round(v, 2) for pid, v in offsets.items()},
        )

        pending = {
            pid: value
            for pid, value in offsets.items()
            if abs(value) > tolerance_ms and pid not in unresponsive
        }
        if not pending or index == max_passes - 1:
            break

        last_write = {}
        writes: list[tuple[str, int]] = []
        for pid, offset in pending.items():
            low, high = _bounds(by_id[pid])
            wanted = adjust[pid] - offset / gain[pid]
            target = round(min(max(wanted, low), high))
            if not low - 0.5 <= wanted <= high + 0.5:
                limited.add(pid)
            else:
                limited.discard(pid)
            if target == adjust[pid]:
                continue
            writes.append((pid, target))

        if not writes:
            break

        _report(progress, stage="applying", writes=len(writes), iteration=index + 1)
        for pid, target in writes:
            await backend.set_sync_adjust(pid, target)
            last_write[pid] = target - adjust[pid]
            adjust[pid] = target
            applied.append((pid, target))

    final = steps[-1] if steps else None
    if final is None:  # the reference went unheard on the very first pass
        raise RuntimeError(" ".join(dict.fromkeys(problems)))

    converged = all(
        abs(final.offsets_ms.get(pid, float("inf"))) <= tolerance_ms
        for pid in names
        if pid != reference_id
    )

    speakers = tuple(
        ReferenceSpeaker(
            player_id=pid,
            name=names[pid],
            start_adjust_ms=start_adjust[pid],
            final_adjust_ms=adjust[pid],
            first_offset_ms=0.0 if pid == reference_id else steps[0].offsets_ms.get(pid),
            final_offset_ms=0.0 if pid == reference_id else final.offsets_ms.get(pid),
            gain=gain[pid],
            learned=pid in learned,
            limited=pid in limited and abs(final.offsets_ms.get(pid, 0.0)) > tolerance_ms,
            unresponsive=pid in unresponsive,
            sign_known=by_id[pid].delay_sign is not None,
        )
        for pid in names
    )

    problems.extend(_explain(speakers, reference_id, names, tolerance_ms, final, converged))
    if final.pass_.together is not None:
        problems.extend(final.pass_.together.problems)

    return ReferenceReport(
        reference_id=reference_id,
        tolerance_ms=tolerance_ms,
        steps=tuple(steps),
        speakers=speakers,
        converged=converged,
        applied=tuple(applied),
        sign=sign,
        observed_sign=_observed_sign(speakers),
        problems=tuple(dict.fromkeys(problems)),
    )


def _observed_sign(speakers: Sequence[ReferenceSpeaker]) -> int | None:
    """The convention the unspecified settings showed, if they agree on one."""
    seen = {1 if s.gain > 0 else -1 for s in speakers if s.learned and not s.sign_known}
    return seen.pop() if len(seen) == 1 else None


def _explain(
    speakers: Sequence[ReferenceSpeaker],
    reference_id: str,
    names: dict[str, str],
    tolerance_ms: float,
    final: ReferenceStep,
    converged: bool,
) -> list[str]:
    reference = names[reference_id]
    notes: list[str] = []
    for speaker in speakers:
        if speaker.player_id == reference_id:
            continue
        offset = speaker.final_offset_ms
        if offset is None:
            notes.append(
                say(
                    en=f"«{speaker.name}» was not heard in the last pass, so it was not aligned.",
                    ru=f"«{speaker.name}» не было слышно в последнем замере, её не выровняли.",
                )
            )
        elif speaker.unresponsive:
            notes.append(
                say(
                    en=f"«{speaker.name}» did not move when its delay was changed — it "
                    f"stays {offset:+.1f} ms from «{reference}». The player may ignore the "
                    "setting until it is restarted.",
                    ru=f"«{speaker.name}» не сдвинулась, когда ей поменяли задержку, — "
                    f"осталась на {offset:+.1f} мс от «{reference}». Возможно, плеер "
                    "подхватывает настройку только после перезапуска.",
                )
            )
        elif speaker.limited:
            notes.append(
                say(
                    en=f"«{speaker.name}» ran out of delay range {offset:+.1f} ms away from "
                    f"«{reference}». Its setting cannot move it further that way; pick a "
                    "reference it can reach (on a setting that can only advance, one at "
                    "least as fast as it).",
                    ru=f"у «{speaker.name}» кончился диапазон задержки на {offset:+.1f} мс от "
                    f"«{reference}»: дальше в эту сторону её не сдвинуть. Выберите опорной "
                    "колонку, до которой она дотягивается (если настройка умеет только "
                    "торопить — не медленнее её).",
                )
            )
        elif speaker.learned and abs(abs(speaker.gain) - 1.0) > 0.15:
            notes.append(
                say(
                    en=f"«{speaker.name}» moves {abs(speaker.gain):.2f} ms per millisecond of "
                    "delay rather than 1 — a one-shot calibration misses it, which is what "
                    "the repeated passes are for.",
                    ru=f"«{speaker.name}» сдвигается на {abs(speaker.gain):.2f} мс на каждую "
                    "миллисекунду задержки, а не на 1 — разовая калибровка такое "
                    "промахивает, для этого и нужны повторные замеры.",
                )
            )

    if not converged and not notes:
        notes.append(
            say(
                en=f"after the last pass the worst speaker is still {final.worst_ms:.1f} ms from «{reference}» "
                f"(tolerance {tolerance_ms:g} ms). Run it again, with more chirps per "
                "speaker if the room is noisy.",
                ru=f"после последнего замера худшая колонка всё ещё в {final.worst_ms:.1f} мс "
                f"от «{reference}» (допуск {tolerance_ms:g} мс). Запустите ещё раз; если в "
                "комнате шумно — с большим числом свистов на колонку.",
            )
        )
    return notes
