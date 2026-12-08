"""The narrow slice of Music Assistant the calibrator actually needs.

Defining a port rather than calling the client library directly buys two
things. The orchestration becomes testable against a simulator that renders
real audio, and the parts of Music Assistant's API we are least sure about —
exact command names for grouping and muting — end up behind one adapter to fix
rather than scattered through the session logic.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

from speaker_sync.i18n import say

SENDSPIN_PROVIDER = "sendspin"

# Music Assistant's per-player sync correction, in milliseconds.
SYNC_ADJUST_KEY = "sync_adjust"

# A Sendspin player's delay: Music Assistant's name for the protocol's
# ``output_delay_ms`` (``static_delay_ms`` before the spec renamed it).
SENDSPIN_DELAY_KEY = "sendspin_static_delay"

# A player whose audio goes out over a linked protocol carries that protocol's
# settings under ``<protocol player id>||protocol||<key>``; saving the prefixed
# key on the player writes it through to the protocol player.
PROTOCOL_KEY_SPLITTER = "||protocol||"

KNOWN_DELAY_SIGNS: dict[tuple[str, str | None], int] = {
    (SENDSPIN_DELAY_KEY, None): -1,
    (SYNC_ADJUST_KEY, "airplay"): 1,
    (SYNC_ADJUST_KEY, "squeezelite"): -1,
}
"""What a positive value does, by setting and, where it matters, protocol.

``1`` delays the speaker, ``-1`` advances it. Read off the specification and
Music Assistant's own source rather than measured:

* Sendspin clients subtract ``output_delay_ms`` from every timestamp before
  scheduling playback, so a larger value plays earlier (0–5000, whatever the
  protocol carrying it).
* ``sync_adjust`` means opposite things to the two providers that use it.
  AirPlay adds it to the commanded start instant, so it delays. Squeezelite
  subtracts it from the elapsed time it reports, which makes the player look
  behind, and the resync then skips it ahead — it advances.

Anything else is left to the calibration's verification pass, which reads the
direction off the movement it measures and rewrites if it was wrong.
"""


def base_key(key: str) -> str:
    """A config key without the protocol player's prefix."""
    return key.split(PROTOCOL_KEY_SPLITTER, 1)[-1]


def known_delay_sign(key: str | None, protocol: str | None = None) -> int | None:
    """``-1`` or ``1`` when the key's direction is known, else ``None``."""
    if key is None:
        return None
    name = base_key(key)
    return KNOWN_DELAY_SIGNS.get((name, None), KNOWN_DELAY_SIGNS.get((name, protocol)))

# Things that are an aggregate of other players rather than a speaker: no
# output of their own, nothing to measure, nothing to correct.
#
# Deny-listed rather than allow-listed on purpose. Music Assistant grows new
# player types and provider domains between releases, and this client will
# routinely be older than the server it talks to — an allow-list would quietly
# exclude every speaker on a newer server, which is exactly what happened when
# it was written the other way round.
NON_RENDERING_PLAYER_TYPES = frozenset({"group", "sync_group", "protocol", "unknown"})
AGGREGATE_PROVIDERS = frozenset({"sync_group", "player_group"})


@dataclass(frozen=True)
class PlayerInfo:
    """A player as Music Assistant reports it."""

    player_id: str
    name: str
    provider: str
    available: bool = True
    powered: bool = True
    volume_level: int = 50
    muted: bool | None = False
    """``None`` when the server does not report it.

    Kept distinct from ``False`` because the session checks that its mutes took
    effect, and "not muted" and "will not say" call for different responses.
    """
    sync_adjust_ms: int = 0
    sync_adjust_stored: bool = True
    """Whether the server holds a value for the delay, rather than nothing.

    Music Assistant reports a Sendspin delay that was never saved as empty,
    and ``sync_adjust_ms`` then falls back to the default, 0. But that setting
    applies immediately from its slider, so the speaker can be running a delay
    the server's config does not record. An empty value is therefore "unknown",
    not "0", and must never be written back as if it were the user's setting.
    """
    sync_adjust_key: str | None = SYNC_ADJUST_KEY
    """The config key that actually carries the delay on *this* server.

    Not a constant, because Music Assistant renames and reshuffles settings
    between releases and this client will routinely be older than the server.
    ``None`` means no such setting was found, which is the one thing that
    genuinely rules a speaker out.
    """

    delay_protocol: str | None = None
    """The provider domain the delay setting belongs to, e.g. ``airplay``.

    The same ``sync_adjust`` runs opposite ways under AirPlay and Squeezelite,
    so the key alone does not say which way a correction moves the speaker.
    """

    delay_range_ms: tuple[int, int] | None = None
    """What the delay setting accepts on this player, as the server reports it.

    Not assumed, because it is not the same everywhere. Music Assistant's own
    ``sync_adjust`` is a symmetric ±500 ms, while a Sendspin player carries
    ``static_delay_ms`` running 0–5000 — advance-only, so nothing can be
    delayed and the alignment has to come forward to meet the fastest speaker
    instead. Writing outside the range is refused by the server outright.
    """

    config_keys: tuple[str, ...] = ()
    """Every config key the server reported for this player.

    Carried purely so the UI can show them when the delay setting was not
    found: seeing what *is* there turns a mystery into a one-line fix.
    """

    config_error: str | None = None
    """Why this player's settings could not be read, if they could not.

    "This speaker has no delay setting" and "this speaker's settings could not
    be read" are different facts with different fixes, and reporting the second
    as the first sent everyone looking in the wrong place.
    """

    player_type: str = "player"
    enabled: bool = True
    hidden: bool = False
    output_protocols: tuple[str, ...] = ()
    active_output_protocol: str | None = None
    """How the audio actually reaches this player.

    Distinct from ``provider``, and the distinction matters: Music Assistant
    routinely exposes a speaker through a provider like ``universal_player``
    while still carrying the stream over Sendspin. The provider says nothing
    about the synchronisation guarantee; the output protocol does.
    """

    group_members: tuple[str, ...] = ()
    """Who is currently synced to this player, including itself.

    The measurement depends entirely on one stream reaching every speaker at
    once, so this is what proves a speaker is actually going to hear it.
    """

    can_group_with: tuple[str, ...] = ()
    """Who this player can be synced with — player ids, or a whole provider.

    Music Assistant will not group across every combination of providers, and
    a speaker that cannot join the group hears nothing and measures as silence.
    """

    user_enabled: bool = True
    """The manual switch: whether the user wants this speaker taken part in.

    Separate from every other exclusion because it is not a judgement about
    the speaker at all. A subwoofer, a speaker in another room, one whose delay
    was set by hand and should stay that way — all of them are perfectly
    capable, and none of them should be measured or written to.
    """

    @property
    def delay_sign(self) -> int | None:
        """What a positive delay does to this player, when that is specified.

        ``1`` delays it, ``-1`` advances it, ``None`` means only a measurement
        can tell.
        """
        return known_delay_sign(self.sync_adjust_key, self.delay_protocol)

    @property
    def supports_sync_adjust(self) -> bool:
        """Whether a delay setting was found for this player.

        This is the real gate. A speaker we cannot write a correction to
        cannot be calibrated, whatever the setting is called or whichever
        provider exposes it.
        """
        return self.sync_adjust_key is not None

    @property
    def transport(self) -> str:
        """The protocol carrying the audio — what the UI should show."""
        if self.active_output_protocol:
            return self.active_output_protocol
        if self.output_protocols:
            return self.output_protocols[0]
        return self.provider

    @property
    def is_sendspin(self) -> bool:
        """Whether the stream reaches this player over Sendspin.

        Sendspin holds playback to within a millisecond, which is the tightest
        guarantee available and worth telling the user about. It is not a
        requirement — see :attr:`is_calibratable`.
        """
        candidates = (
            [self.active_output_protocol]
            if self.active_output_protocol
            else list(self.output_protocols) or [self.provider]
        )
        # A provider instance id carries a "--suffix" when several are set up.
        return any(str(c).split("--", 1)[0].lower() == SENDSPIN_PROVIDER for c in candidates if c)

    @property
    def renders_audio(self) -> bool:
        """Whether this entry is a thing that actually makes a sound."""
        return (
            self.player_type not in NON_RENDERING_PLAYER_TYPES
            and self.provider.split("--", 1)[0] not in AGGREGATE_PROVIDERS
        )

    @property
    def is_calibratable(self) -> bool:
        """Whether this player can take part in a calibration session.

        The requirements are only what the measurement genuinely needs: it has
        to make a sound, it has to have a correction we can write, and the user
        has to want it in.

        Provider is deliberately *not* a requirement. The measurement compares
        arrival times of the same stream, so whatever synchronisation error a
        protocol introduces is simply part of what gets measured and corrected
        — as long as it is stable, and the outlier check in
        :mod:`speaker_sync.calibration.measure` is what notices when it is not.
        Sendspin gives the tightest guarantee, which is worth telling the user
        about, but demanding it excluded every speaker on real systems where
        the same devices are exposed through another provider.
        """
        return (
            self.user_enabled
            and self.available
            and self.enabled
            and not self.hidden
            and self.renders_audio
            and self.supports_sync_adjust
        )

    def can_group_with_player(self, other: "PlayerInfo") -> bool:
        """Whether Music Assistant will let these two play one stream.

        Unknown counts as yes. ``can_group_with`` is empty on providers that do
        not report it, and refusing to measure on missing information would
        ground a working setup — the membership check after grouping is what
        catches a real failure.
        """
        if not self.can_group_with:
            return True
        # An entry can name a whole provider instead of a single player, which
        # is how a provider says "all of mine group with each other".
        return other.player_id in self.can_group_with or other.provider in self.can_group_with

    @property
    def exclusion_reason(self) -> str | None:
        """Why this player is sitting out, in words the UI can show.

        The manual switch is reported ahead of everything else. It is the one
        reason the user can act on immediately, and hiding it behind "unavailable"
        would leave them flipping a switch whose state they cannot see.
        """
        if self.is_calibratable:
            return None
        if not self.user_enabled:
            return say(en="switched off here", ru="выключена вручную")
        if not self.enabled:
            return say(en="disabled in Music Assistant", ru="выключена в Music Assistant")
        if not self.available:
            return say(en="unavailable", ru="недоступна")
        if not self.renders_audio:
            return say(en="a group, not a speaker", ru="группа, а не колонка")
        if self.hidden:
            return say(en="hidden in Music Assistant", ru="скрыта в Music Assistant")
        if self.config_error:
            return say(en="its settings could not be read", ru="не удалось прочитать настройки")
        return say(en="no delay setting", ru="нет настройки задержки")


@dataclass(frozen=True)
class SelectedSpeakers:
    """A backend seen through the user's manual on/off switches.

    The switches are applied at the one place players are listed, rather than
    by teaching every caller about a set of excluded ids. A speaker that is off
    reports ``user_enabled=False``, which already makes it fail
    :attr:`PlayerInfo.is_calibratable` — and the session and the profile loader
    both filter on exactly that, so they need no changes at all. It also drops
    out of the playback group the session builds, so it stays silent during a
    measurement instead of playing over it.

    Writes to a switched-off speaker are refused rather than passed through.
    "Leave this one alone" is the whole point of the switch, so it is enforced
    here instead of being trusted to hold in every caller.
    """

    inner: SpeakerBackend
    disabled: frozenset[str] = frozenset()

    async def list_players(self) -> list[PlayerInfo]:
        return [
            replace(player, user_enabled=player.player_id not in self.disabled)
            for player in await self.inner.list_players()
        ]

    async def set_sync_adjust(self, player_id: str, milliseconds: int) -> None:
        if player_id in self.disabled:
            raise ValueError(
                say(
                    en=f"{player_id} is switched off here, so its delay is left alone",
                    ru=f"{player_id} выключена вручную, её задержка не меняется",
                )
            )
        await self.inner.set_sync_adjust(player_id, milliseconds)

    async def set_muted(self, player_id: str, muted: bool) -> None:
        await self.inner.set_muted(player_id, muted)

    async def set_group(self, leader_id: str, member_ids: list[str]) -> None:
        await self.inner.set_group(leader_id, member_ids)

    async def ungroup(self, player_ids: list[str]) -> None:
        ungroup = getattr(self.inner, "ungroup", None)
        if ungroup is not None:
            await ungroup(player_ids)

    async def play_url(self, player_id: str, url: str) -> None:
        await self.inner.play_url(player_id, url)

    async def stop(self, player_id: str) -> None:
        await self.inner.stop(player_id)


@runtime_checkable
class SpeakerBackend(Protocol):
    """Everything the calibrator asks of a media server."""

    async def list_players(self) -> list[PlayerInfo]: ...

    async def set_sync_adjust(self, player_id: str, milliseconds: int) -> None:
        """Write the correction. May reload the player and interrupt playback."""

    async def set_muted(self, player_id: str, muted: bool) -> None:
        """Mute or unmute. Must take effect without reloading the player."""

    async def set_group(self, leader_id: str, member_ids: list[str]) -> None: ...

    # Optional: ``async def ungroup(self, player_ids: list[str]) -> None``,
    # used only to put grouping back after a job. A backend without it simply
    # leaves the measurement's group in place.

    async def play_url(self, player_id: str, url: str) -> None: ...

    async def stop(self, player_id: str) -> None: ...
