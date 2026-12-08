"""The Music Assistant adapter.

These run against a stand-in shaped like ``music-assistant-client``'s own
controllers, so they pin the calls the adapter makes without needing the
optional dependency installed.

Two of Music Assistant's shapes have caught this adapter out on live hardware
and are pinned here: a player's *settings* are described by config entries
rather than by whatever values happen to be stored, and an output protocol is
a small object rather than a string.
"""

from __future__ import annotations

import asyncio
import sys
import types
from dataclasses import dataclass, field

import pytest

from speaker_sync.ma.client import MusicAssistantBackend


@dataclass
class FakeProtocol:
    """Shaped like music_assistant_models' OutputProtocol — an object, not an
    enum, which is what made a generic str() print its whole repr."""

    protocol_domain: str
    name: str = ""
    available: bool = True
    output_protocol_id: str = ""


@dataclass
class FakePlayer:
    player_id: str
    name: str
    provider: str = "universal_player"
    available: bool = True
    powered: bool = True
    volume_level: int = 40
    volume_muted: bool = False
    type: str = "player"
    output_protocols: tuple = ()
    active_output_protocol: object = None


@dataclass
class FakeEntry:
    """One config entry, as it comes back over the wire.

    Pinned as JSON rather than as the library's ConfigEntry on purpose: the
    typed model refuses a whole response over one entry it does not recognise,
    which is exactly the failure the adapter now works around, so testing
    against it would test the wrong thing.
    """

    key: str
    type: str = "integer"
    label: str = ""
    range: tuple | None = None
    value: object = None
    default_value: object = None
    hidden: bool = False
    read_only: bool = False

    def as_wire(self) -> dict:
        return {
            "key": self.key,
            "type": self.type,
            "label": self.label,
            # JSON has no tuples: a range arrives as a list.
            "range": list(self.range) if self.range else None,
            "value": self.value,
            "default_value": self.default_value,
            "hidden": self.hidden,
            "read_only": self.read_only,
        }


def delay_entry(key="sync_adjust", value=None, label="Audio synchronization delay correction"):
    return FakeEntry(key=key, type="integer", label=label, range=(-500, 500), value=value)


@dataclass
class FakePlayers:
    players: list[FakePlayer]
    calls: list[tuple] = field(default_factory=list)

    def __getitem__(self, player_id):
        return next(p for p in self.players if p.player_id == player_id)

    async def volume_mute(self, player_id, muted):
        self.calls.append(("volume_mute", player_id, muted))

    async def group_many(self, target_player, child_player_ids):
        self.calls.append(("group_many", target_player, tuple(child_player_ids)))

    async def play_announcement(self, player_id, url, pre_announce=None, **kwargs):
        self.calls.append(("play_announcement", player_id, url, pre_announce))

    async def stop(self, player_id):
        self.calls.append(("stop", player_id))


@dataclass
class FakeQueues:
    calls: list[tuple] = field(default_factory=list)
    refuse: str | None = None

    async def play_media(self, queue_id, media, option=None, **kwargs):
        self.calls.append(("play_media", queue_id, media, option))
        if self.refuse:
            raise ValueError(self.refuse)


@dataclass
class FakeConfig:
    entries: dict = field(default_factory=dict)
    saved: list[tuple] = field(default_factory=list)

    async def save_player_config(self, player_id, values):
        self.saved.append((player_id, dict(values)))
        for entry in self.entries.get(player_id, []):
            if isinstance(entry, FakeEntry) and entry.key in values:
                entry.value = values[entry.key]


class FakeClient:
    def __init__(self, players, entries=None, refuse_entries=None, values_only_in_get=False):
        # values_only_in_get: how Music Assistant 2.10 really answers —
        # get_entries describes the settings with every value empty, and the
        # stored values come only from config/players/get.
        self.values_only_in_get = values_only_in_get
        self.players = FakePlayers(players)
        self.player_queues = FakeQueues()
        self.config = FakeConfig(entries or {})
        self.refuse_entries = refuse_entries or {}
        self.commands: list[tuple] = []
        self.disconnected = False

    async def send_command(self, command, **kwargs):
        self.commands.append((command, kwargs))
        player_id = kwargs["player_id"]
        if command == "config/players/get":
            return {
                "player_id": player_id,
                "values": {
                    entry.key: {"key": entry.key, "value": entry.value}
                    for entry in self.config.entries.get(player_id, [])
                    if isinstance(entry, FakeEntry)
                },
            }
        if command != "config/players/get_entries":
            raise AssertionError(f"unexpected command {command}")

        if player_id in self.refuse_entries:
            raise RuntimeError(self.refuse_entries[player_id])
        # Anything that is not a FakeEntry passes through untouched, so a test
        # can post an entry in a shape this app has never seen.
        wire = [
            entry.as_wire() if isinstance(entry, FakeEntry) else entry
            for entry in self.config.entries.get(player_id, [])
        ]
        if self.values_only_in_get:
            wire = [{**item, "value": None} if isinstance(item, dict) else item for item in wire]
        return wire

    async def disconnect(self):
        self.disconnected = True


@pytest.fixture
def backend():
    client = FakeClient(
        [
            FakePlayer("esp32", "Кухня", active_output_protocol=FakeProtocol("sendspin")),
            FakePlayer("bt", "Спальня", volume_muted=True),
        ],
        entries={
            "esp32": [delay_entry(value=120), FakeEntry("volume", value=30)],
            # No value ever stored: the case that wrongly ruled speakers out.
            "bt": [delay_entry()],
        },
    )
    return MusicAssistantBackend(client), client


async def test_players_are_mapped_from_the_library_model(backend):
    adapter, _ = backend

    players = await adapter.list_players()

    assert [p.player_id for p in players] == ["esp32", "bt"]
    assert players[0].name == "Кухня"
    assert players[0].sync_adjust_ms == 120
    assert players[1].muted is True


# ------------------------------------------------------------ output protocol


async def test_the_transport_is_read_from_the_protocol_object():
    """OutputProtocol is a dataclass, so the generic ".value or str()" put its
    entire repr in the UI and made every Sendspin comparison fail."""
    client = FakeClient(
        [
            FakePlayer(
                "esp32",
                "Кухня",
                provider="universal_player",
                output_protocols=(FakeProtocol("sendspin", name="Sendspin"),),
                active_output_protocol=FakeProtocol("sendspin", name="Sendspin"),
            )
        ],
        entries={"esp32": [delay_entry()]},
    )

    (player,) = await MusicAssistantBackend(client).list_players()

    assert player.transport == "sendspin"
    assert player.is_sendspin
    assert "OutputProtocol(" not in player.transport


async def test_the_active_protocol_wins_over_what_is_merely_available():
    """A player offering both must be described by the one actually carrying
    the audio, or the accuracy on offer is overstated."""
    client = FakeClient(
        [
            FakePlayer(
                "ma",
                "Music Assistant",
                output_protocols=(FakeProtocol("airplay"), FakeProtocol("sendspin")),
                active_output_protocol=FakeProtocol("airplay"),
            )
        ],
        entries={"ma": [delay_entry()]},
    )

    (player,) = await MusicAssistantBackend(client).list_players()

    assert player.transport == "airplay"
    assert not player.is_sendspin


async def test_the_active_protocol_is_resolved_from_its_id():
    """The real model names the active protocol by id — "native" or the
    protocol player's id — not by domain. Read as a domain, a Sendspin player
    called keel-jack was shown as transport "keel-jack" and as not Sendspin."""
    client = FakeClient(
        [
            FakePlayer(
                "keel-jack",
                "Edifier R1280T",
                provider="sendspin",
                output_protocols=(
                    FakeProtocol("sendspin", name="Sendspin", output_protocol_id="native"),
                ),
                active_output_protocol="native",
            ),
            FakePlayer(
                "tv",
                "Телевизор",
                provider="universal_player",
                output_protocols=(
                    FakeProtocol("airplay", output_protocol_id="airplay-tv"),
                    FakeProtocol("sendspin", output_protocol_id="keel-jack"),
                ),
                active_output_protocol="keel-jack",
            ),
            FakePlayer(
                "chromecast",
                "Кухня",
                provider="chromecast",
                active_output_protocol="native",
            ),
        ],
        entries={pid: [delay_entry()] for pid in ("keel-jack", "tv", "chromecast")},
    )

    jack, tv, cast = await MusicAssistantBackend(client).list_players()

    assert jack.transport == "sendspin" and jack.is_sendspin
    assert tv.transport == "sendspin" and tv.is_sendspin
    assert cast.transport == "chromecast" and not cast.is_sendspin


# ---------------------------------------------------------- the delay setting


async def test_a_setting_left_at_its_default_still_counts_as_present(backend):
    """The bug that ruled out real speakers.

    A stored *value* only exists once somebody has changed it. Presence is a
    property of the config entry, so 'bt' — which has the entry and no value —
    must be calibratable.
    """
    adapter, _ = backend

    players = {p.player_id: p for p in await adapter.list_players()}

    assert players["bt"].supports_sync_adjust
    assert players["bt"].sync_adjust_ms == 0
    assert players["bt"].is_calibratable


async def test_a_renamed_setting_is_found_by_its_shape():
    """Music Assistant renames settings between releases, and this client will
    routinely be older than the server. An integer spanning a few hundred
    milliseconds with 'delay' in its label is the setting, whatever it is
    called."""
    client = FakeClient(
        [FakePlayer("odd", "Странная")],
        entries={
            "odd": [
                FakeEntry("volume", value=30),
                FakeEntry(
                    "output_delay_correction",
                    type="integer",
                    label="Audio delay correction",
                    range=(-500, 500),
                    value=25,
                ),
            ]
        },
    )
    adapter = MusicAssistantBackend(client)

    (player,) = await adapter.list_players()

    assert player.sync_adjust_key == "output_delay_correction"
    assert player.sync_adjust_ms == 25
    assert player.is_calibratable


async def test_a_renamed_setting_is_also_written_under_its_real_name():
    client = FakeClient(
        [FakePlayer("odd", "Странная")],
        entries={
            "odd": [
                FakeEntry(
                    "output_delay_correction",
                    type="integer",
                    label="Audio delay correction",
                    range=(-500, 500),
                )
            ]
        },
    )
    adapter = MusicAssistantBackend(client)

    await adapter.set_sync_adjust("odd", -75)

    assert client.config.saved == [("odd", {"output_delay_correction": -75})]


SPLIT = "||protocol||"


async def test_the_sendspin_delay_is_found_by_name_and_advances():
    """Music Assistant's key for Sendspin's output_delay_ms, whose direction
    the protocol specifies: a larger value plays earlier."""
    client = FakeClient(
        [FakePlayer("bt", "JBL", provider="sendspin")],
        entries={"bt": [FakeEntry("sendspin_static_delay", range=(0, 5000))]},
    )

    (player,) = await MusicAssistantBackend(client).list_players()

    assert player.sync_adjust_key == "sendspin_static_delay"
    assert player.delay_range_ms == (0, 5000)
    assert player.delay_sign == -1


async def test_the_active_protocols_delay_is_the_one_written():
    """A player with two linked protocols has a delay for each; only the one
    carrying the audio changes what is heard."""
    client = FakeClient(
        [FakePlayer("jack", "opi5p jack", active_output_protocol="jack-sendspin")],
        entries={
            "jack": [
                FakeEntry(f"jack-airplay{SPLIT}sync_adjust", range=(-500, 500)),
                FakeEntry(f"jack-sendspin{SPLIT}sendspin_static_delay", range=(0, 5000)),
            ]
        },
    )
    adapter = MusicAssistantBackend(client)

    (player,) = await adapter.list_players()
    await adapter.set_sync_adjust("jack", 120)

    assert player.sync_adjust_key == f"jack-sendspin{SPLIT}sendspin_static_delay"
    assert player.delay_sign == -1
    assert client.config.saved == [("jack", {f"jack-sendspin{SPLIT}sendspin_static_delay": 120})]


@pytest.mark.parametrize(
    ("provider", "sign"),
    [("airplay", 1), ("squeezelite--x7Kp2mQa", -1), ("chromecast", None)],
)
async def test_sync_adjust_runs_the_way_its_provider_uses_it(provider, sign):
    """AirPlay adds it to the start instant; Squeezelite subtracts it from the
    elapsed time and then skips the player ahead."""
    client = FakeClient(
        [FakePlayer("p", "P", provider=provider)],
        entries={"p": [FakeEntry("sync_adjust", range=(-500, 500))]},
    )

    (player,) = await MusicAssistantBackend(client).list_players()

    assert player.delay_sign == sign


async def test_a_linked_protocols_sync_adjust_takes_that_protocols_direction():
    protocol = types.SimpleNamespace(output_protocol_id="jack-airplay", protocol_domain="airplay")
    client = FakeClient(
        [
            FakePlayer(
                "jack",
                "opi5p jack",
                output_protocols=(protocol,),
                active_output_protocol="jack-airplay",
            )
        ],
        entries={"jack": [FakeEntry(f"jack-airplay{SPLIT}sync_adjust", range=(-500, 500))]},
    )

    (player,) = await MusicAssistantBackend(client).list_players()

    assert player.delay_protocol == "airplay"
    assert player.delay_sign == 1


async def test_unrelated_integer_settings_are_not_mistaken_for_the_delay():
    """Shape matching has to be narrow enough not to grab the volume."""
    client = FakeClient(
        [FakePlayer("odd", "Странная")],
        entries={
            "odd": [
                FakeEntry("volume", type="integer", label="Volume", range=(0, 100)),
                FakeEntry("crossfade_duration", type="integer", label="Crossfade", range=(0, 10)),
            ]
        },
    )

    (player,) = await MusicAssistantBackend(client).list_players()

    assert not player.supports_sync_adjust
    assert player.sync_adjust_key is None


async def test_a_player_with_no_delay_setting_reports_what_it_does_have():
    """When the guess fails, the keys the server did report are what turns the
    next round of diagnosis into a one-line fix."""
    client = FakeClient(
        [FakePlayer("odd", "Странная")],
        entries={"odd": [FakeEntry("volume"), FakeEntry("crossfade")]},
    )

    (player,) = await MusicAssistantBackend(client).list_players()

    assert not player.is_calibratable
    assert player.exclusion_reason == "no delay setting"
    assert player.config_keys == ("volume", "crossfade")


async def test_one_unreadable_entry_does_not_cost_the_speaker_its_settings():
    """The regression that took every speaker out at once.

    The settings used to go through the library's ConfigEntry, which refuses a
    whole response over a single entry it does not recognise — and the server
    is routinely a release ahead. Entries are read one at a time now, so an
    unfamiliar one is skipped rather than taking the delay setting with it."""
    client = FakeClient(
        [FakePlayer("esp32", "Кухня")],
        entries={
            "esp32": [
                # A shape from a newer server: no key at all, and a config type
                # this app has never heard of.
                {"type": "multi_value_selector", "label": "Что-то новое"},
                delay_entry(value=80),
            ]
        },
    )

    (player,) = await MusicAssistantBackend(client).list_players()

    assert player.is_calibratable
    assert player.sync_adjust_ms == 80
    assert player.config_error is None


async def test_settings_that_cannot_be_read_are_not_reported_as_absent():
    """"Has no delay setting" and "settings could not be read" are different
    faults with different fixes, and calling the second the first is what sent
    everyone looking in the wrong place."""
    client = FakeClient(
        [FakePlayer("esp32", "Кухня")],
        refuse_entries={"esp32": "Command timed out"},
    )

    (player,) = await MusicAssistantBackend(client).list_players()

    assert not player.is_calibratable
    assert player.exclusion_reason == "its settings could not be read"
    assert player.config_error == "Command timed out"


async def test_the_settings_request_does_not_go_through_the_typed_model(backend):
    """Pinned because routing it through the library's controller is exactly
    what broke: the raw command is the contract this adapter depends on."""
    adapter, client = backend

    await adapter.list_players()

    assert [c[0] for c in client.commands if c[0].endswith("get_entries")] == [
        "config/players/get_entries"
    ] * 2
    assert client.commands[0][1]["player_id"] == "esp32"


async def test_a_hidden_or_read_only_entry_is_not_used():
    client = FakeClient(
        [FakePlayer("odd", "Странная")],
        entries={"odd": [FakeEntry("sync_adjust", range=(-500, 500), read_only=True)]},
    )

    (player,) = await MusicAssistantBackend(client).list_players()

    assert not player.supports_sync_adjust


async def test_a_sync_group_is_listed_but_not_calibratable():
    """A group has no output of its own, and the server errors on its config
    entries — which is how one took down startup entirely."""
    client = FakeClient(
        [FakePlayer("esp32", "Кухня"), FakePlayer("syncgroup_wgsar5sd", "Везде", type="group")],
        entries={"esp32": [delay_entry()]},
        refuse_entries={"syncgroup_wgsar5sd": "Config key not found for player"},
    )
    adapter = MusicAssistantBackend(client)

    players = await adapter.list_players()

    group = next(p for p in players if p.player_id == "syncgroup_wgsar5sd")
    assert not group.renders_audio
    assert not group.is_calibratable
    assert group.exclusion_reason == "a group, not a speaker"
    assert next(p for p in players if p.player_id == "esp32").is_calibratable


async def test_a_stereo_pair_is_a_real_speaker():
    client = FakeClient(
        [FakePlayer("pair", "Стереопара", type="stereo_pair")],
        entries={"pair": [delay_entry(value=40)]},
    )

    (player,) = await MusicAssistantBackend(client).list_players()

    assert player.is_calibratable
    assert player.sync_adjust_ms == 40


async def test_sync_adjust_is_written_under_the_documented_key(backend):
    adapter, client = backend

    await adapter.set_sync_adjust("bt", -75)

    assert client.config.saved == [("bt", {"sync_adjust": -75})]


async def test_writing_to_a_player_without_the_setting_says_what_it_has():
    client = FakeClient(
        [FakePlayer("odd", "Странная")], entries={"odd": [FakeEntry("volume")]}
    )
    adapter = MusicAssistantBackend(client)

    with pytest.raises(RuntimeError, match="volume"):
        await adapter.set_sync_adjust("odd", 10)


# --------------------------------------------------------------- the commands


async def test_mute_goes_through_the_volume_mute_command(backend):
    adapter, client = backend

    await adapter.set_muted("esp32", True)

    assert ("volume_mute", "esp32", True) in client.players.calls


async def test_grouping_does_not_list_the_leader_as_its_own_child(backend):
    adapter, client = backend

    await adapter.set_group("esp32", ["esp32", "bt"])

    assert ("group_many", "esp32", ("bt",)) in client.players.calls


async def test_the_track_is_played_through_the_queue_not_as_an_announcement(backend):
    """The fault that made every round measure the same speaker.

    An announcement is addressed to one player and deliberately overrides its
    volume and mute so it is heard regardless — and mute is exactly what gives
    each round its solo. Under it the leader played through every round and the
    other speakers never sounded at all, so the report came back saying the
    system was already in perfect alignment."""
    adapter, client = backend

    await adapter.play_url("esp32", "http://host/signal.wav?chirps=20")

    assert client.player_queues.calls == [
        ("play_media", "esp32", "http://host/signal.wav?chirps=20", "replace")
    ]
    assert not [c for c in client.players.calls if c[0] == "play_announcement"]


async def test_an_unreachable_track_names_the_setting_to_change(backend):
    """The one command where Music Assistant connects back to us, so the one
    that exposes a wrong audio base URL — and it reports it as an ffmpeg probe
    failure, which says nothing about what to change."""
    adapter, client = backend
    url = "http://speaker-sync:8080/signal.wav?chirps=15"
    client.player_queues.refuse = f"Unable to retrieve info for {url} (Input/output error)"

    with pytest.raises(RuntimeError) as caught:
        await adapter.play_url("esp32", url)

    message = str(caught.value)
    assert "SPEAKER_SYNC_AUDIO_BASE_URL" in message
    assert url in message
    # The original wording survives, so the diagnosis is not thrown away.
    assert "Input/output error" in message


@pytest.mark.parametrize(
    "reported",
    [
        "Cannot connect to host speaker-sync:8080",
        "Temporary failure in name resolution",
        "Connection refused",
    ],
)
async def test_the_other_ways_a_fetch_fails_are_recognised_too(backend, reported):
    adapter, client = backend
    client.player_queues.refuse = reported

    with pytest.raises(RuntimeError, match="SPEAKER_SYNC_AUDIO_BASE_URL"):
        await adapter.play_url("esp32", "http://host/signal.wav?chirps=15")


async def test_an_unrelated_playback_failure_is_left_alone(backend):
    """Blaming the URL for every failed play would send the next person off
    reconfiguring a setting that was right all along."""
    adapter, client = backend
    client.player_queues.refuse = "Player is powered off"

    with pytest.raises(ValueError, match="powered off"):
        await adapter.play_url("esp32", "http://host/signal.wav?chirps=15")


async def test_stop_is_forwarded(backend):
    adapter, client = backend

    await adapter.stop("esp32")

    assert ("stop", "esp32") in client.players.calls


# ----------------------------------------------------------------- connecting


def _install_fake_library(monkeypatch, *, ready: bool, fail: Exception | None = None):
    """Put a stand-in library in place of the optional dependency."""
    started = {"listening": False}

    class StubClient:
        def __init__(self, server_url, aiohttp_session=None, token=None, ssl_context=None):
            self.server_url = server_url
            self.token = token
            self.players = FakePlayers([FakePlayer("esp32", "Кухня")])
            self.config = FakeConfig({"esp32": [delay_entry()]})

        async def start_listening(self, init_ready=None):
            started["listening"] = True
            if fail is not None:
                raise fail
            if ready and init_ready is not None:
                init_ready.set()
            await asyncio.sleep(3600)

        async def disconnect(self):
            pass

    module = types.ModuleType("music_assistant_client")
    module.MusicAssistantClient = StubClient
    monkeypatch.setitem(sys.modules, "music_assistant_client", module)
    return started


async def test_connect_starts_the_read_loop(monkeypatch):
    """Without the listener running, every later command would wait forever on
    a future nothing resolves."""
    started = _install_fake_library(monkeypatch, ready=True)

    adapter = await MusicAssistantBackend.connect("http://ma:8095", token="t")
    try:
        assert started["listening"]
        assert [p.player_id for p in await adapter.list_players()] == ["esp32"]
    finally:
        await adapter.close()


async def test_a_refused_connection_fails_at_once(monkeypatch):
    """Not after the whole timeout: the add-on page shows the reason, and it
    should not take half a minute to appear."""
    _install_fake_library(monkeypatch, ready=False, fail=ConnectionRefusedError("refused"))

    with pytest.raises(ConnectionRefusedError, match="refused"):
        await asyncio.wait_for(MusicAssistantBackend.connect("http://ma:8095", timeout=60), 1)


async def test_connect_gives_up_with_a_useful_message(monkeypatch):
    _install_fake_library(monkeypatch, ready=False)

    with pytest.raises(RuntimeError, match="did not become ready"):
        await MusicAssistantBackend.connect("http://ma:8095", timeout=0.2)


async def test_close_stops_the_listener(monkeypatch):
    _install_fake_library(monkeypatch, ready=True)
    adapter = await MusicAssistantBackend.connect("http://ma:8095")

    await adapter.close()

    assert adapter._listener.done()


async def test_polling_the_players_does_not_reread_every_setting(backend):
    """A measurement polls twice a second while mutes take effect; each poll
    used to cost one settings request per player."""
    adapter, client = backend

    await adapter.list_players()
    await adapter.list_players()
    await adapter.list_players()

    assert [c[0] for c in client.commands] == [
        "config/players/get_entries",
        "config/players/get",
    ] * 2


async def test_a_write_is_seen_by_the_next_listing(backend):
    adapter, client = backend
    await adapter.list_players()

    await adapter.set_sync_adjust("esp32", 42)
    players = {p.player_id: p for p in await adapter.list_players()}

    assert players["esp32"].sync_adjust_ms == 42


async def test_the_stored_delay_is_read_even_though_the_entries_leave_it_empty():
    """The live JBL: Music Assistant 2.10 answers get_entries with an empty
    value, while config/players/get holds the 772 ms it actually runs."""
    key = "AmxT||protocol||sendspin_static_delay"
    client = FakeClient(
        [FakePlayer("jbl", "JBL", output_protocols=(FakeProtocol("sendspin", output_protocol_id="AmxT"),))],
        entries={"jbl": [delay_entry(key=key, value=772)]},
        values_only_in_get=True,
    )

    (player,) = await MusicAssistantBackend(client).list_players()

    assert player.sync_adjust_ms == 772
    assert player.sync_adjust_stored
    assert player.delay_sign == -1


async def test_a_delay_never_saved_is_reported_as_not_stored():
    """A setting nobody ever saved reads as its default, 0, and is marked as
    not stored so it is never "restored" over whatever the speaker runs."""
    client = FakeClient(
        [FakePlayer("jbl", "JBL"), FakePlayer("edifier", "Edifier")],
        entries={
            "jbl": [delay_entry(value=None)],
            "edifier": [delay_entry(value=40)],
        },
    )

    players = {p.player_id: p for p in await MusicAssistantBackend(client).list_players()}

    assert players["jbl"].sync_adjust_ms == 0
    assert not players["jbl"].sync_adjust_stored
    assert players["edifier"].sync_adjust_stored
