"""Calibrating against a reference speaker the way it is done by ear.

Play a metronome on the reference and one other speaker *at the same time*,
listen for the two clicks of every beat, and move the other speaker's delay
until they fuse into one. That is the procedure here, with the microphone as
the ear: no solo rounds, no time base shared across rounds, nothing but the
gap between two clicks heard in the same instant.

The gap alone does not say which click is whose, nor which way to turn the
knob. Both come from turning it: each step records the pair twice, with the
speaker's delay set ``2 × NUDGE_MS`` apart. Only one assignment of the two
clicks moves the right way by roughly the right amount, and that one gives
the speaker's offset from the reference *and* how far its arrival really moves
per millisecond written — so a setting that is not one-to-one, or runs the
other way, is measured rather than assumed. The delay is then set where the
clicks coincide, and the next step checks it the same way, until the offset
is within tolerance.

With more than two speakers the others are muted while a pair is worked on,
so there are only ever two clicks to tell apart. A last beat-run with every
speaker playing checks that they all land as one click.

The beat is slow on purpose: 2.5 s between clicks lets a speaker be up to
±1.2 s off the reference (a Bluetooth bridge can be 700 ms behind) without the
click of one beat being mistaken for the next one's.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from speaker_sync.calibration.session import (
    ProgressCallback,
    Recorder,
    SessionConfig,
    Sleeper,
    _report,
    _resolve_url,
    confirm_group,
    confirm_mute,
)
from speaker_sync.calibration.solver import SYNC_ADJUST_LIMIT_MS
from speaker_sync.dsp.detect import (
    DEFAULT_MIN_PSR_DB,
    _parabolic_peak,
    correlation_envelope,
    detection_threshold,
    estimate_noise_floor,
)
from speaker_sync.dsp.signals import TestSignal, build_click_signal
from speaker_sync.i18n import say
from speaker_sync.ma.backend import PlayerInfo, SpeakerBackend

BEAT_SECONDS = 2.5
"""Time between clicks. Offsets up to half of it are unambiguous."""

BEATS = 6
"""Clicks per recording, of which the first ``GUARD_BEATS`` are not used:
they cover the stream starting and a speaker reloading after a delay write."""

GUARD_BEATS = 2

NUDGE_MS = 100
"""Half the distance between the two delay settings of a step.

Large enough that the speaker's own reflections (tens of milliseconds) stay
clear of the reference's click when the two are otherwise aligned."""

CLICK_GAP_MS = 25.0
"""Envelope peaks closer than this belong to one click: a sound and its
reflections. Two speakers closer than this are heard as one click."""

CLICK_RATIO = 0.25
"""A click this much weaker than the loudest one in the beat still counts."""

ONSET_RATIO = 0.5
"""Within a click, its first peak this close to its loudest is the direct
sound — the same first-arrival rule the solo detector uses."""

DEFAULT_TOLERANCE_MS = 1.0
DEFAULT_MAX_STEPS = 4

CHECK_CLICKS = 8
CHECK_PERIOD_SECONDS = 1.0
"""The closing check: a short tick on every speaker at 60 per minute, the
metronome the delays are set against by ear. Everything is aligned by then, so
the beat no longer has to be slow."""

GAIN_LIMITS = (0.5, 2.0)
"""How far the arrival may move per millisecond written and still be believed."""

SETTLE_SECONDS = 1.0
"""Pause after a delay write, before the next recording starts."""


# ----------------------------------------------------------------- listening


@dataclass(frozen=True)
class Click:
    position_ms: float
    """Onset within the beat window."""

    height: float


def hear_clicks(recording: np.ndarray, sample_rate: int, signal: TestSignal) -> list[list[Click]]:
    """The clicks of every beat, each as an onset time within its beat.

    Positions are relative to a window laid over each beat so that no click
    straddles a window edge: the window starts in the middle of the longest
    silence of the beat. Only differences within one beat are ever used, so
    the window's own position — and any drift of the phone's clock — cancels.
    """
    envelope = correlation_envelope(
        recording,
        signal.reference(sample_rate),
        sample_rate=sample_rate,
        f_start=signal.f_start,
        f_end=signal.f_end,
    )
    period = signal.period_seconds * sample_rate
    beats = int(len(envelope) // period)
    if beats < 1:
        return []

    noise = estimate_noise_floor(envelope)
    floor = detection_threshold(noise, int(period), DEFAULT_MIN_PSR_DB)

    width = int(period)
    profile = np.zeros(width)
    for k in range(beats):
        start = round(k * period)
        chunk = envelope[start : start + width]
        profile[: len(chunk)] = np.maximum(profile[: len(chunk)], chunk)
    loud = np.flatnonzero(profile >= max(floor, CLICK_RATIO * profile.max()))
    if len(loud) == 0:
        return [[] for _ in range(beats)]

    # The window begins in the middle of the widest quiet stretch, wrapping round.
    gaps = np.diff(np.concatenate([loud, [loud[0] + width]]))
    widest = int(np.argmax(gaps))
    origin = (loud[widest] + gaps[widest] // 2) % width

    gap = CLICK_GAP_MS * sample_rate / 1000.0
    heard: list[list[Click]] = []
    for k in range(-1, beats):
        start = round(origin + k * period)
        stop = start + width
        if start < 0 or stop > len(envelope):
            continue
        window = envelope[start:stop]
        peak = float(window.max())
        if peak < floor:
            heard.append([])
            continue
        threshold = max(floor, CLICK_RATIO * peak)
        heard.append(_clicks_in(window, threshold, gap, sample_rate))
    return heard


def _clicks_in(window: np.ndarray, threshold: float, gap: float, sample_rate: int) -> list[Click]:
    above = np.flatnonzero(window >= threshold)
    if len(above) == 0:
        return []
    # Split wherever the envelope stays below the threshold for longer than a
    # click's own tail of reflections.
    breaks = np.flatnonzero(np.diff(above) > gap)
    groups = np.split(above, breaks + 1)
    clicks = []
    for group in groups:
        first, last = int(group[0]), int(group[-1])
        segment = window[first : last + 1]
        top = float(segment.max())
        onset = first + int(np.flatnonzero(segment >= ONSET_RATIO * top)[0])
        while onset + 1 <= last and window[onset + 1] >= window[onset]:
            onset += 1
        position = _parabolic_peak(window, onset)
        clicks.append(Click(position_ms=position * 1000.0 / sample_rate, height=top))
    return clicks


@dataclass(frozen=True)
class PairHearing:
    """What one recording of two speakers sounded like."""

    gap_ms: float | None
    """Between the two clicks, earlier to later; ``None`` when they were heard
    as one."""

    beats: int
    """Beats that agreed on this."""

    silent: bool = False


def hear_pair(heard: Sequence[Sequence[Click]], *, guard: int = GUARD_BEATS) -> PairHearing:
    """Reduce the beats of a two-speaker recording to one gap.

    When a beat has more than two clicks (a strong late reflection standing
    apart), the two loudest are taken.
    """
    usable = list(heard[guard:]) if len(heard) > guard else list(heard)
    gaps: list[float] = []
    single = 0
    for clicks in usable:
        if len(clicks) == 1:
            single += 1
        elif len(clicks) >= 2:
            pair = sorted(sorted(clicks, key=lambda c: -c.height)[:2], key=lambda c: c.position_ms)
            gaps.append(pair[1].position_ms - pair[0].position_ms)
    if not gaps and not single:
        return PairHearing(None, 0, silent=True)
    if single > len(gaps):
        return PairHearing(None, single)
    return PairHearing(float(np.median(gaps)), len(gaps))


def count_clicks(heard: Sequence[Sequence[Click]], *, guard: int = GUARD_BEATS) -> int | None:
    """How many separate clicks most beats had."""
    usable = [len(c) for c in (heard[guard:] if len(heard) > guard else heard) if c]
    if not usable:
        return None
    values, counts = np.unique(usable, return_counts=True)
    return int(values[int(np.argmax(counts))])


# ----------------------------------------------------------------- reasoning


@dataclass(frozen=True)
class StepReading:
    """One step: the pair heard at two delay settings, and what it implies."""

    settings: tuple[int, int]
    gaps_ms: tuple[float | None, float | None]
    offset_ms: float | None
    """Speaker minus reference at the delay in force before the step;
    positive means the speaker is late."""

    gain: float | None
    """Arrival movement per millisecond written."""


def solve_step(
    settings: tuple[int, int],
    gaps: tuple[float | None, float | None],
    *,
    current: int,
    expected_sign: int,
) -> tuple[float, float, bool] | None:
    """Offset at ``current`` and gain, from two gaps of unknown orientation.

    Each gap is the speaker's position relative to the reference up to sign
    (a merged pair is a gap of about zero). The pair of signs must make the
    speaker move by about the distance between the settings, in the direction
    its setting runs. Returns ``(offset, gain, exact)`` — ``exact`` is false
    when one recording heard a single click, so the answer is only coarse —
    or ``None`` when no reading of the two gaps makes sense.
    """
    a1, a2 = settings
    span = a2 - a1
    if span == 0:
        return None

    options1 = [0.0] if gaps[0] is None else [gaps[0], -gaps[0]]
    options2 = [0.0] if gaps[1] is None else [gaps[1], -gaps[1]]
    low, high = GAIN_LIMITS
    best: tuple[float, float, float] | None = None
    for prefer in (expected_sign, -expected_sign):
        for r1 in options1:
            for r2 in options2:
                gain = (r2 - r1) / span
                if gain == 0 or (1 if gain > 0 else -1) != prefer:
                    continue
                # A merged recording only bounds the position, so allow the
                # gain to be off by what that hides.
                slack = (CLICK_GAP_MS / abs(span)) if None in gaps else 0.0
                if not low - slack <= abs(gain) <= high + slack:
                    continue
                score = abs(abs(gain) - 1.0)
                if best is None or score < best[0]:
                    best = (score, r1, gain)
        if best is not None:
            break
    if best is None:
        return None
    _, r1, gain = best
    offset = r1 - gain * (a1 - current)
    return offset, gain, None not in gaps


# ------------------------------------------------------------------ the run


@dataclass(frozen=True)
class ReferenceSpeaker:
    player_id: str
    name: str
    start_adjust_ms: int
    final_adjust_ms: int
    first_offset_ms: float | None
    final_offset_ms: float | None
    """At ``final_adjust_ms``, as last measured or predicted from the last step."""

    gain: float
    learned: bool = False
    limited: bool = False
    unresponsive: bool = False
    sign_known: bool = False
    history_ms: tuple[float, ...] = ()
    """The offset measured at each step, before that step's correction."""

    confirmed: bool = False
    """Whether ``final_offset_ms`` was measured within tolerance, rather than
    predicted from the last step's correction."""


@dataclass(frozen=True)
class ReferenceReport:
    reference_id: str
    tolerance_ms: float
    speakers: tuple[ReferenceSpeaker, ...]
    converged: bool
    applied: tuple[tuple[str, int], ...] = ()
    sign: int = 1
    observed_sign: int | None = None
    together_clicks: int | None = None
    """Separate clicks heard per beat with every speaker playing at the end;
    one means they fused."""

    problems: tuple[str, ...] = field(default=())

    @property
    def reference_name(self) -> str:
        return next(
            (s.name for s in self.speakers if s.player_id == self.reference_id),
            self.reference_id,
        )

    def _others(self) -> list[ReferenceSpeaker]:
        return [s for s in self.speakers if s.player_id != self.reference_id]

    @property
    def worst_before_ms(self) -> float:
        values = [abs(s.first_offset_ms) for s in self._others() if s.first_offset_ms is not None]
        return max(values, default=0.0)

    @property
    def worst_after_ms(self) -> float:
        values = [abs(s.final_offset_ms) for s in self._others() if s.final_offset_ms is not None]
        return max(values, default=0.0)

    @property
    def history_ms(self) -> list[float]:
        """The worst offset step by step, across speakers."""
        longest = max((len(s.history_ms) for s in self._others()), default=0)
        return [
            max(
                abs(s.history_ms[min(i, len(s.history_ms) - 1)])
                for s in self._others()
                if s.history_ms
            )
            for i in range(longest)
        ]

    @property
    def improved(self) -> bool:
        return self.converged or self.worst_after_ms < self.worst_before_ms


def _bounds(player: PlayerInfo) -> tuple[int, int]:
    if player.delay_range_ms is None:
        return -SYNC_ADJUST_LIMIT_MS, SYNC_ADJUST_LIMIT_MS
    return player.delay_range_ms


def _step_settings(current: int, bounds: tuple[int, int]) -> tuple[int, int]:
    low, high = bounds
    first = max(low, min(current - NUDGE_MS, high - 2 * NUDGE_MS))
    return first, min(high, first + 2 * NUDGE_MS)


async def calibrate_to_reference(
    backend: SpeakerBackend,
    recorder: Recorder,
    *,
    reference_id: str,
    config: SessionConfig | None = None,
    signal_url="",
    sign: int = 1,
    tolerance_ms: float = DEFAULT_TOLERANCE_MS,
    max_steps: int = DEFAULT_MAX_STEPS,
    sleep: Sleeper = asyncio.sleep,
    progress: ProgressCallback | None = None,
) -> ReferenceReport:
    """Bring every speaker's click onto the reference's, one speaker at a time."""
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, got {max_steps}")
    if tolerance_ms < 0.5:
        raise ValueError(f"tolerance_ms must be at least 0.5, got {tolerance_ms}")

    cfg = replace(config or SessionConfig(), period_seconds=BEAT_SECONDS)
    signal = cfg.build_signal(BEATS)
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
    ids = [reference_id, *[p.player_id for p in players if p.player_id != reference_id]]
    names = {pid: by_id[pid].name for pid in ids}

    await backend.set_group(reference_id, ids)
    await confirm_group(backend, reference_id, ids, sleep=sleep)

    applied: list[tuple[str, int]] = []
    problems: list[str] = []
    explained: set[str] = set()
    results: list[ReferenceSpeaker] = [
        ReferenceSpeaker(
            player_id=reference_id,
            name=names[reference_id],
            start_adjust_ms=by_id[reference_id].sync_adjust_ms,
            final_adjust_ms=by_id[reference_id].sync_adjust_ms,
            first_offset_ms=0.0,
            final_offset_ms=0.0,
            gain=1.0,
        )
    ]

    async def write(pid: str, value: int) -> None:
        await backend.set_sync_adjust(pid, value)
        applied.append((pid, value))
        await sleep(SETTLE_SECONDS)

    async def listen(
        audible: Sequence[str], stage: dict, track: TestSignal = signal
    ) -> list[list[Click]]:
        for pid in ids:
            await backend.set_muted(pid, pid not in audible)
        await confirm_mute(backend, {pid: pid not in audible for pid in ids}, sleep=sleep)
        _report(progress, stage="beats", **stage)
        await recorder.start(track)
        try:
            await backend.play_url(reference_id, _resolve_url(signal_url, track))
            await sleep(track.chirp_count * track.period_seconds + cfg.settle_seconds)
        except BaseException:
            # Tidy up without letting a second failure hide the first one.
            with contextlib.suppress(Exception):
                await backend.stop(reference_id)
            with contextlib.suppress(Exception):
                await recorder.stop()
            raise
        await backend.stop(reference_id)
        recording, rate = await recorder.stop()
        return hear_clicks(recording, rate, track)

    try:
        for position, pid in enumerate(ids[1:], start=1):
            player = by_id[pid]
            expected = player.delay_sign or sign
            bounds = _bounds(player)
            current = player.sync_adjust_ms
            start = current
            history: list[float] = []
            gain: float = float(expected)
            learned = limited = unresponsive = converged = False
            final_offset: float | None = None

            for step in range(max_steps):
                settings = _step_settings(current, bounds)
                gaps: list[float | None] = []
                silent = False
                for which, value in enumerate(settings):
                    await write(pid, value)
                    hearing = hear_pair(
                        await listen(
                            (reference_id, pid),
                            {
                                "player_id": pid,
                                "speaker": position,
                                "speakers": len(ids) - 1,
                                "step": step + 1,
                                "steps": max_steps,
                                "take": which + 1,
                            },
                        )
                    )
                    silent = silent or hearing.silent
                    gaps.append(hearing.gap_ms)

                solved = (
                    None
                    if silent
                    else solve_step(
                        settings, (gaps[0], gaps[1]), current=current, expected_sign=expected
                    )
                )
                if solved is None:
                    unresponsive = True
                    if silent:
                        problems.append(_silent(names[pid], names[reference_id]))
                        explained.add(pid)
                    elif gaps[0] is None and gaps[1] is None:
                        problems.append(_one_click(names[pid], names[reference_id]))
                        explained.add(pid)
                    await write(pid, current)
                    break

                offset, gain, exact = solved
                learned = True
                history.append(offset)
                _report(
                    progress,
                    stage="offset",
                    player_id=pid,
                    step=step + 1,
                    offset_ms=round(offset, 2),
                )

                if exact and abs(offset) <= tolerance_ms:
                    final_offset = offset
                    converged = True
                    await write(pid, current)
                    break

                low, high = bounds
                wanted = current - offset / gain
                target = round(min(max(wanted, low), high))
                limited = not low - 0.5 <= wanted <= high + 0.5
                final_offset = offset + gain * (target - current)
                current = target
                await write(pid, current)
                if limited and step > 0:
                    break

            results.append(
                ReferenceSpeaker(
                    player_id=pid,
                    name=names[pid],
                    start_adjust_ms=start,
                    final_adjust_ms=current,
                    first_offset_ms=history[0] if history else None,
                    final_offset_ms=final_offset,
                    gain=gain,
                    learned=learned,
                    limited=limited and not converged,
                    unresponsive=unresponsive,
                    sign_known=player.delay_sign is not None,
                    history_ms=tuple(history),
                    confirmed=converged,
                )
            )

        # The way it will be heard, and the way it is checked by ear: everyone
        # at once, a short tick once a second, as from a metronome.
        ticks = build_click_signal(
            click_count=CHECK_CLICKS,
            period_seconds=CHECK_PERIOD_SECONDS,
            sample_rate=cfg.track_sample_rate,
        )
        together = count_clicks(await listen(ids, {"player_id": "*"}, ticks))
    finally:
        for pid in ids:
            with contextlib.suppress(Exception):
                await backend.set_muted(pid, False)

    # Only a measured offset counts. After the last step the offset is a
    # prediction from that step's correction, which is exactly what a speaker
    # that does not move one-to-one gets wrong.
    converged = all(s.confirmed for s in results[1:])
    problems.extend(_explain(results, names[reference_id], tolerance_ms, converged, explained))
    if together is not None and together > 1:
        problems.append(
            say(
                en=f"with every speaker playing, {together} separate clicks are still heard "
                "per beat.",
                ru=f"когда играют все колонки сразу, на каждый удар всё ещё слышно "
                f"{together} отдельных щелчка.",
            )
        )
    elif together is None:
        problems.append(
            say(
                en="the closing ticks with every speaker playing were not heard by the "
                "microphone — they are much quieter than the sweeps. The delays are set; "
                "check by ear with “Listen to clicks”.",
                ru="финальные щелчки на всех колонках микрофон не расслышал — они гораздо "
                "тише свистов. Задержки выставлены; проверьте на слух кнопкой «Послушать "
                "щелчки».",
            )
        )

    # No observed_sign: with two clicks of unknown owner, "the later click is
    # the speaker and the setting delays" and "the earlier click is the speaker
    # and the setting advances" fit the same gaps — and lead to the same delay
    # to write. Good for the alignment, useless as evidence of direction.
    return ReferenceReport(
        reference_id=reference_id,
        tolerance_ms=tolerance_ms,
        speakers=tuple(results),
        converged=converged,
        applied=tuple(applied),
        sign=sign,
        together_clicks=together,
        problems=tuple(dict.fromkeys(problems)),
    )


def _silent(name: str, reference: str) -> str:
    return say(
        en=f"nothing was heard while «{name}» and «{reference}» played — check the "
        "microphone and that both speakers are on.",
        ru=f"пока играли «{name}» и «{reference}», микрофон ничего не услышал — проверьте "
        "микрофон и что обе колонки включены.",
    )


def _one_click(name: str, reference: str) -> str:
    return say(
        en=f"only one click was heard with «{name}» and «{reference}» playing, whatever "
        f"«{name}»'s delay was set to — it is probably silent (muted, off, or not in the "
        "group), or it ignores the delay setting.",
        ru=f"когда играли «{name}» и «{reference}», был слышен только один щелчок, как бы ни "
        f"ставили задержку «{name}», — скорее всего, она молчит (заглушена, выключена или не "
        "в группе) или не реагирует на настройку задержки.",
    )


def _explain(
    speakers: Sequence[ReferenceSpeaker],
    reference: str,
    tolerance_ms: float,
    converged: bool,
    explained: set[str],
) -> list[str]:
    notes: list[str] = []
    for speaker in speakers[1:]:
        if speaker.player_id in explained:
            continue
        if speaker.unresponsive:
            notes.append(
                say(
                    en=f"«{speaker.name}»: the clicks did not move the way its delay was "
                    "changed, so it was left where it was. Either the player ignores this "
                    "setting until it restarts, or its click could not be told apart from "
                    f"«{reference}».",
                    ru=f"«{speaker.name}»: щелчки не сдвинулись так, как меняли задержку, — "
                    "колонку оставили как была. Либо плеер подхватывает настройку только "
                    "после перезапуска, либо её щелчок не удалось отличить от "
                    f"«{reference}».",
                )
            )
        elif speaker.limited and speaker.final_offset_ms is not None:
            notes.append(
                say(
                    en=f"«{speaker.name}» ran out of delay range {speaker.final_offset_ms:+.1f} ms "
                    f"away from «{reference}»: its setting cannot move it further that way.",
                    ru=f"у «{speaker.name}» кончился диапазон задержки на "
                    f"{speaker.final_offset_ms:+.1f} мс от «{reference}»: дальше в эту сторону "
                    "её не сдвинуть.",
                )
            )
        elif (
            not speaker.confirmed
            and speaker.final_offset_ms is not None
            and abs(speaker.final_offset_ms) <= tolerance_ms
        ):
            notes.append(
                say(
                    en=f"«{speaker.name}»: the last correction should put it within "
                    f"{tolerance_ms:g} ms of «{reference}», but the steps ran out before it "
                    "was measured. Check by ear with “Listen to clicks”, or run it again.",
                    ru=f"«{speaker.name}»: последняя поправка должна свести её с «{reference}» "
                    f"в пределах {tolerance_ms:g} мс, но шаги кончились раньше, чем это "
                    "измерили. Проверьте на слух кнопкой «Послушать щелчки» или запустите ещё раз.",
                )
            )
        elif speaker.learned and abs(abs(speaker.gain) - 1.0) > 0.15:
            notes.append(
                say(
                    en=f"«{speaker.name}» moves {abs(speaker.gain):.2f} ms per millisecond of "
                    "delay rather than 1; that was measured and allowed for.",
                    ru=f"«{speaker.name}» сдвигается на {abs(speaker.gain):.2f} мс на каждую "
                    "миллисекунду задержки, а не на 1; это измерено и учтено.",
                )
            )
    if not converged and not notes:
        notes.append(
            say(
                en=f"a speaker is still more than {tolerance_ms:g} ms from «{reference}» after "
                "the last step. Run it again; if the room is noisy, make it quieter.",
                ru=f"после последнего шага колонка всё ещё дальше {tolerance_ms:g} мс от "
                f"«{reference}». Запустите ещё раз; если шумно — сделайте потише.",
            )
        )
    return notes
