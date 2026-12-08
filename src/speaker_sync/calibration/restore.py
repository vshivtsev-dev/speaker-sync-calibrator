"""Putting the speakers back the way the user left them.

A measurement steers the speakers through settings the user owns: it groups
them, mutes them one by one, and writes trial delays (the reference mode sets
each speaker 100 ms either side of its current value to tell the clicks apart).
Any of that left behind by a run that stopped half way — the phone locked, the
tab closed, Music Assistant dropped a command — is a system worse than before
the user pressed the button, with nothing on screen saying so.

So the web layer wraps every job in :func:`preserving`. Mutes and grouping are
always put back. Delays are put back only when the job did not finish: a
finished calibration's delays *are* the result.

Every step is best effort and per speaker. One player refusing a command must
not leave the others where the failed run put them.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

from speaker_sync.ma.backend import PlayerInfo, SpeakerBackend

logger = logging.getLogger("speaker_sync.restore")


@dataclass(frozen=True)
class PriorState:
    """What the speakers looked like before a job touched them."""

    delays: dict[str, int]
    muted: dict[str, bool]
    solo: frozenset[str]
    """Speakers that were in no group of more than one, so should be again."""

    unknown_delays: frozenset[str] = frozenset()
    """Speakers whose delay the server does not record, so cannot be put back."""

    @classmethod
    def of(cls, players: Sequence[PlayerInfo]) -> "PriorState":
        grouped: set[str] = set()
        for player in players:
            if len(player.group_members) > 1:
                grouped.update(player.group_members)
        touchable = [p for p in players if p.is_calibratable]
        return cls(
            # Only delays the server actually holds. An unsaved one reads as 0
            # while the speaker may be running something else entirely, and
            # "restoring" 0 would overwrite the user's real setting.
            delays={p.player_id: p.sync_adjust_ms for p in touchable if p.sync_adjust_stored},
            unknown_delays=frozenset(
                p.player_id for p in touchable if not p.sync_adjust_stored
            ),
            # An unreported state is taken as "not muted": that is what every
            # measurement has always left behind, so it is no worse.
            muted={p.player_id: bool(p.muted) for p in touchable},
            solo=frozenset(p.player_id for p in touchable if p.player_id not in grouped),
        )


async def restore_delays(backend: SpeakerBackend, prior: PriorState) -> list[str]:
    """Write back every delay that moved. Returns the players that refused."""
    failed: list[str] = []
    current = {p.player_id: p.sync_adjust_ms for p in await _players(backend)}
    for player_id, value in prior.delays.items():
        if player_id in current and current[player_id] == value:
            continue
        try:
            await backend.set_sync_adjust(player_id, value)
        except Exception as error:  # noqa: BLE001 - keep restoring the rest
            logger.warning("could not restore the delay of %s: %s", player_id, error)
            failed.append(player_id)
    return failed


async def restore_mutes(backend: SpeakerBackend, prior: PriorState) -> None:
    for player_id, muted in prior.muted.items():
        try:
            await backend.set_muted(player_id, muted)
        except Exception as error:  # noqa: BLE001 - keep restoring the rest
            logger.warning("could not restore the mute of %s: %s", player_id, error)


async def restore_groups(backend: SpeakerBackend, prior: PriorState) -> None:
    """Take the speakers that were on their own out of the measurement's group."""
    ungroup = getattr(backend, "ungroup", None)
    if ungroup is None or not prior.solo:
        return
    try:
        await ungroup(sorted(prior.solo))
    except Exception as error:  # noqa: BLE001 - a leftover group is not worth a crash
        logger.warning("could not ungroup %s: %s", sorted(prior.solo), error)


async def _players(backend: SpeakerBackend) -> list[PlayerInfo]:
    try:
        return await backend.list_players()
    except Exception as error:  # noqa: BLE001
        logger.warning("could not list players while restoring: %s", error)
        return []


@contextlib.asynccontextmanager
async def preserving(
    backend: SpeakerBackend, *, regroup: bool = True
) -> AsyncIterator[PriorState]:
    """Run a job, then put mutes and grouping back — and delays, if it failed.

    Catches ``BaseException`` on purpose: a cancelled job (the page was
    closed) needs the cleanup most of all.
    """
    prior = PriorState.of(await backend.list_players())
    try:
        yield prior
    except BaseException:
        failed = await restore_delays(backend, prior)
        if failed:
            logger.error("delays left unrestored after a failed run: %s", failed)
        if prior.unknown_delays:
            logger.warning(
                "no stored delay to restore for %s; left as the failed run set it",
                sorted(prior.unknown_delays),
            )
        raise
    finally:
        await restore_mutes(backend, prior)
        if regroup:
            await restore_groups(backend, prior)
