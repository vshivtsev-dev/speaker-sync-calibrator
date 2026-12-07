"""The web layer: a phone holds the microphone, this holds everything else.

Plain HTTP on a single port. TLS is a reverse proxy's job. That matters more
than it sounds: browsers only grant ``getUserMedia`` in a secure context, so a
phone needs a trusted ``https://`` origin, and a properly issued certificate
from whatever sits in front beats a self-signed one the user has to click
past.

Two routes stay deliberately unauthenticated, and both have a reason:

* ``/signal.wav`` is fetched by Music Assistant itself, which takes a bare
  URL — a token there would leak into MA's logs and queue. The route is a
  pure function of its query parameters, with no side effects and nothing
  about the system in its response, and it only renders URLs this process
  signed, so nobody else can make it render a gigabyte of audio.
* ``/healthz`` is for the container and proxy health checks.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import json
import logging
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlencode, urlparse

import numpy as np
from aiohttp import WSMsgType, web

from speaker_sync import __version__, i18n
from speaker_sync.calibration.profiles import Profile, ProfileStore, apply_profile
from speaker_sync.calibration.reference import ReferenceReport, calibrate_to_reference
from speaker_sync.calibration.restore import preserving
from speaker_sync.calibration.session import (
    AlignmentCheck,
    CalibrationReport,
    SessionConfig,
    calibrate,
    check_alignment,
    play_listening_test,
)
from speaker_sync.calibration.validate import determine_sign
from speaker_sync.dsp.signals import (
    DEFAULT_SAMPLE_RATE,
    SUPPORTED_TRACK_RATES,
    TestSignal,
    build_click_signal,
    build_click_track,
    build_test_signal,
    to_wav_bytes,
)
from speaker_sync.i18n import resolve_language, say
from speaker_sync.ma.backend import SelectedSpeakers, SpeakerBackend

STATIC_DIR = Path(__file__).parent / "static"


MIN_PERIOD_SECONDS = 1.0
MAX_PERIOD_SECONDS = 5.0
"""Beat lengths the track route will render: the solo calibration's 1.3 s and
the reference calibration's slower metronome, with room either side."""

MAX_TRACK_SECONDS = 900.0
"""Longest track the route renders, as a second line of defence behind the
signature. Forty chirps a round for a dozen speakers still fits."""


@lru_cache(maxsize=8)
def track_wav(
    chirps: int,
    period_seconds: float,
    chirp_seconds: float,
    f_start: float,
    f_end: float,
    sample_rate: int,
    kind: str = "sweep",
) -> bytes:
    """The test track, rendered once per shape and then served as a file.

    Music Assistant fetches it at least twice per pass (a probe, then the
    stream) and a calibration is two passes, so rendering on every request
    only made the start of playback wait on numpy. The track is deterministic,
    so a cached copy is byte-for-byte what a fresh render would produce.
    """
    if kind == "click":
        clicks = build_click_signal(
            click_count=chirps, period_seconds=period_seconds, sample_rate=sample_rate
        )
        return to_wav_bytes(clicks.samples, clicks.sample_rate)
    signal = build_test_signal(
        chirp_count=chirps,
        period_seconds=period_seconds,
        chirp_seconds=chirp_seconds,
        f_start=f_start,
        f_end=f_end,
        sample_rate=sample_rate,
    )
    return to_wav_bytes(signal.samples, signal.sample_rate)


@lru_cache(maxsize=1)
def click_track_wav() -> bytes:
    """The listening test: clicks on every speaker at once, judged by ear."""
    track = build_click_track()
    return to_wav_bytes(track, DEFAULT_SAMPLE_RATE)

# Audio is uploaded as it is recorded, so by the time recording stops most of
# it has already arrived and this covers only the tail. It still scales with
# the recording, because a phone reaching the app through a tunnel uploads at
# whatever the tunnel allows, not at LAN speed.
RECORDING_TIMEOUT_FLOOR_SECONDS = 30.0
RECORDING_TIMEOUT_SHARE = 0.5
"""Tail allowance as a fraction of the recording's own length."""

MIN_BROWSER_RATE = 8000
MAX_BROWSER_RATE = 192000
RECORDING_SLACK_SECONDS = 30.0
"""Audio accepted beyond the track's own length before the upload is refused."""

# How many chirps each speaker gets. The floor is the settling guard plus one,
# so at least one reading survives; the ceiling only keeps a slip of the finger
# from starting a twenty-minute session.
MIN_CHIRPS_PER_ROUND = 3
MAX_CHIRPS_PER_ROUND = 40

TOKEN_COOKIE = "speaker_sync_token"
TOKEN_COOKIE_MAX_AGE = 30 * 24 * 3600
OPEN_PATHS = frozenset({"/signal.wav", "/listen.wav", "/healthz"})

logger = logging.getLogger("speaker_sync.web")


def _busy_message() -> str:
    return say(en="a measurement is already running", ru="уже идёт измерение")

STATE = web.AppKey("state", "AppState")

RETRY_SECONDS = 15.0
"""Pause between attempts to reach Music Assistant. At boot the add-ons
start in no particular order, so a first refusal is expected, not fatal."""


class NotConnected(RuntimeError):
    """Music Assistant has not been reached (yet)."""


class NeedsSetting(RuntimeError):
    """A connection failure that a setting fixes, and which setting.

    Raised by a ``connect`` that knows where its settings come from — the
    add-on does — so the page can point at the field rather than leave the
    user to work it out from a network error.
    """

    def __init__(self, message: str, setting: str) -> None:
        super().__init__(message)
        self.setting = setting


def _setting_hint(setting: str) -> str:
    """Where to fix it: the add-on's Configuration tab, and which field."""
    names = {
        "ma_token": say(en="Music Assistant token", ru="Токен Music Assistant"),
        "ma_url": say(en="Music Assistant URL", ru="Адрес Music Assistant"),
    }
    name = names.get(setting, setting)
    return say(
        en=f"Fill in “{name}” on the add-on's Configuration tab "
        "(Settings → Add-ons → Speaker Sync Calibrator → Configuration), then restart it.",
        ru=f"Заполните «{name}» на вкладке «Конфигурация» аддона "
        "(Настройки → Дополнения → Speaker Sync Calibrator → Конфигурация) и перезапустите его.",
    )


@dataclass
class AppState:
    backend: SpeakerBackend | None = None
    """``None`` until Music Assistant has been reached. The UI is served
    regardless, so that a missing token or an unreachable server is explained
    on the page rather than showing up as the proxy's bare 502."""

    connection_problem: str | None = None
    """Why the last attempt to reach Music Assistant failed."""

    connection_setting: str | None = None
    """The setting that would fix it, when the ``connect`` knows."""

    session_config: SessionConfig = field(default_factory=SessionConfig)
    audio_base_url: str = ""
    """How **Music Assistant** reaches our track endpoint.

    Deliberately not guessed. Inside a container the obvious guess is the
    bridge address, which Music Assistant often cannot route to, and the
    failure would surface halfway through a session with every speaker muted
    rather than at startup. This is a different address from the one the phone
    uses to reach the UI, which arrives via the proxy.
    """

    access_token: str | None = None
    """Shared secret for the UI, API and WebSocket. ``None`` disables the
    check, which is what local development and the simulator run with."""

    language: str = "auto"
    """``en``, ``ru``, or ``auto`` to follow each browser's own preference."""

    trusted_proxy: str | None = None
    """Address whose requests were already authenticated upstream.

    Home Assistant's ingress is the case this exists for: the Supervisor
    proxies to the add-on from ``172.30.32.2`` only after Home Assistant has
    checked the user's own login, so asking that user for a second secret adds
    nothing. Anything arriving by any other route still needs the token.
    """

    store: ProfileStore | None = None
    """Saved listening positions, and the remembered sign convention.

    Optional so tests and the simulator can run without touching disk; when it
    is absent the profile routes report themselves unavailable rather than
    pretending to save.
    """

    disabled_players: set[str] = field(default_factory=set)
    """Speakers switched off by hand, by player id.

    Held here as well as in the store so the switches work even when no state
    directory is configured — they are then simply forgotten on restart, the
    same deal the probed sign gets.
    """

    sign: int = 1
    sign_checked: bool = False
    busy: bool = False
    last_report: CalibrationReport | ReferenceReport | None = None
    """Kept so a position can be named and saved *after* its result is on
    screen, rather than having to be named before the run starts."""

    def require_backend(self) -> SpeakerBackend:
        if self.backend is None:
            raise NotConnected(self.not_connected_message())
        return self.backend

    def not_connected_message(self) -> str:
        if self.connection_setting:
            return say(
                en=f"Cannot reach Music Assistant: {self.connection_problem}",
                ru=f"Не удаётся подключиться к Music Assistant: {self.connection_problem}",
            ) + "\n\n" + _setting_hint(self.connection_setting)
        if self.connection_problem:
            return say(
                en="Cannot reach Music Assistant yet: "
                f"{self.connection_problem} Retrying every {RETRY_SECONDS:.0f} s.",
                ru="Пока не удаётся подключиться к Music Assistant: "
                f"{self.connection_problem} Повтор каждые {RETRY_SECONDS:.0f} с.",
            )
        return say(
            en="Connecting to Music Assistant …",
            ru="Подключение к Music Assistant …",
        )

    track_key: bytes = field(default_factory=lambda: secrets.token_bytes(16))
    """Signs the track URLs this process hands to Music Assistant.

    The track route has to stay free of the access token (Music Assistant
    fetches a bare URL), but rendering what anyone asks for let one request
    allocate gigabytes. Only URLs carrying this signature are rendered. A
    fresh key per process is enough: a URL is fetched within seconds of being
    made."""

    def track_signature(self, chirps: int, rate: int, period: float, kind: str) -> str:
        message = f"{chirps}|{rate}|{period:g}|{kind}".encode()
        return hmac.new(self.track_key, message, hashlib.sha256).hexdigest()[:20]

    def signal_url(self, signal: TestSignal) -> str:
        kind = "click" if signal.kind == "click" else "sweep"
        signature = self.track_signature(
            signal.chirp_count, signal.sample_rate, signal.period_seconds, kind
        )
        return (
            f"{self.audio_base_url}/signal.wav"
            f"?chirps={signal.chirp_count}&rate={signal.sample_rate}"
            f"&period={signal.period_seconds:g}"
            + ("&kind=click" if kind == "click" else "")
            + f"&sig={signature}"
        )

    @property
    def listen_url(self) -> str:
        return f"{self.audio_base_url}/listen.wav"

    @property
    def speakers(self) -> SpeakerBackend:
        """The backend with the manual switches applied.

        A snapshot per call, deliberately: a job then works from one consistent
        set of speakers for its whole run, so flipping a switch cannot change
        what is being measured half way through.
        """
        return SelectedSpeakers(self.require_backend(), frozenset(self.disabled_players))

    def adopt_store(self, store: ProfileStore) -> None:
        """Attach a store and take what it remembers as the starting point."""
        self.store = store
        self.sign = store.sign
        self.sign_checked = store.sign_checked
        self.disabled_players = set(store.disabled_players)
        if store.chirps_per_round:
            self.session_config = replace(
                self.session_config, chirps_per_round=store.chirps_per_round
            )

    def set_chirps_per_round(self, chirps: int) -> None:
        """Take the requested round length, clamped to what is measurable."""
        chirps = max(MIN_CHIRPS_PER_ROUND, min(MAX_CHIRPS_PER_ROUND, int(chirps)))
        self.session_config = replace(self.session_config, chirps_per_round=chirps)
        if self.store is not None:
            self.store.remember_chirps_per_round(chirps)

    def set_player_enabled(self, player_id: str, enabled: bool) -> None:
        if enabled:
            self.disabled_players.discard(player_id)
        else:
            self.disabled_players.add(player_id)
        if self.store is not None:
            self.store.set_player_enabled(player_id, enabled)

    def remember_sign(self, sign: int, checked: bool) -> None:
        self.sign = sign
        self.sign_checked = checked
        if self.store is not None:
            self.store.remember_sign(sign, checked)


class BrowserRecorder:
    """The ``Recorder`` port, backed by a phone's microphone over a WebSocket.

    Audio arrives as raw float32 frames rather than an encoded stream on
    purpose: ``MediaRecorder`` would hand back Opus, whose encoder delay is
    both unknown and variable, and the entire measurement is a timing one.
    """

    def __init__(self, socket: web.WebSocketResponse) -> None:
        self._socket = socket
        self._chunks: list[np.ndarray] = []
        self._sample_rate: int | None = None
        self._complete = asyncio.Event()
        self._timeout = RECORDING_TIMEOUT_FLOOR_SECONDS
        self._accepting = False
        self._samples = 0
        self._limit = 0
        self._overflow = False

    async def start(self, signal: TestSignal) -> None:
        self._chunks.clear()
        self._sample_rate = None
        self._complete.clear()
        self._timeout = max(
            RECORDING_TIMEOUT_FLOOR_SECONDS,
            signal.duration_seconds * RECORDING_TIMEOUT_SHARE,
        )
        # Room for the longest recording this could honestly be, at the
        # highest rate a browser records at; anything past it is not audio
        # for this measurement and is not kept.
        self._samples = 0
        self._overflow = False
        self._limit = int((signal.duration_seconds + RECORDING_SLACK_SECONDS) * MAX_BROWSER_RATE)
        self._accepting = True
        await self._socket.send_json(
            {
                "type": "record_start",
                "expected_seconds": round(signal.duration_seconds + 3.0, 2),
            }
        )

    async def stop(self) -> tuple[np.ndarray, int]:
        await self._socket.send_json({"type": "record_stop"})
        try:
            await asyncio.wait_for(self._complete.wait(), self._timeout)
        except TimeoutError as error:
            raise RuntimeError(
                say(
                    en="the browser did not finish uploading the recording "
                    f"within {self._timeout:.0f}s",
                    ru=f"браузер не успел загрузить запись за {self._timeout:.0f} с",
                )
            ) from error

        if self._overflow:
            raise RuntimeError(
                say(
                    en="the browser sent far more audio than the measurement lasted",
                    ru="браузер прислал гораздо больше звука, чем длился замер",
                )
            )
        if not self._chunks or not self._sample_rate:
            raise RuntimeError(
                say(en="the browser returned an empty recording", ru="браузер прислал пустую запись")
            )
        return np.concatenate(self._chunks).astype(np.float64), self._sample_rate

    def feed(self, payload: bytes) -> None:
        # Frames outside a recording (a late tail, a misbehaving client) are
        # dropped instead of piling up until the next measurement starts.
        if not self._accepting or len(payload) % 4:
            return
        chunk = np.frombuffer(payload, dtype=np.float32)
        if self._samples + len(chunk) > self._limit:
            self._overflow = True
            return
        self._samples += len(chunk)
        self._chunks.append(chunk)

    def complete(self, sample_rate: object) -> None:
        if not self._accepting:
            return
        try:
            rate = int(sample_rate)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            rate = 0
        self._sample_rate = rate if MIN_BROWSER_RATE <= rate <= MAX_BROWSER_RATE else None
        self._accepting = False
        self._complete.set()


def _supplied_token(request: web.Request) -> str | None:
    """Read the token from wherever this particular client can put it."""
    header = request.headers.get("Authorization", "")
    if header.startswith("Bearer "):
        return header[len("Bearer ") :]
    if "token" in request.query:
        return request.query["token"]
    return request.cookies.get(TOKEN_COOKIE)


def _is_secure(request: web.Request) -> bool:
    forwarded = request.headers.get("X-Forwarded-Proto", "")
    return forwarded.split(",")[0].strip() == "https" or request.scheme == "https"


def _redirect_without_token(request: web.Request, token: str) -> web.HTTPFound:
    """Park the token in a cookie and send the browser to a clean URL.

    A cookie rather than a header because a browser cannot set headers on a
    WebSocket handshake but does send cookies with it — so the same login
    covers the UI, the API and the audio upload socket with no special case on
    the client. Stripping the token from the URL keeps it out of the address
    bar, history and any referrer.
    """
    remaining = {k: v for k, v in request.query.items() if k != "token"}
    target = request.path + (f"?{urlencode(remaining)}" if remaining else "")

    response = web.HTTPFound(target)
    response.set_cookie(
        TOKEN_COOKIE,
        token,
        max_age=TOKEN_COOKIE_MAX_AGE,
        httponly=True,
        samesite="Lax",
        secure=_is_secure(request),
        path="/",
    )
    return response


@web.middleware
async def language_middleware(request: web.Request, handler):
    """Pick the language for everything this request produces.

    Set on the request's context, so a calibration started from a socket keeps
    the language of the browser that started it.
    """
    state: AppState = request.app[STATE]
    i18n.use(resolve_language(state.language, request.headers.get("Accept-Language")))
    return await handler(request)


@web.middleware
async def connection_middleware(request: web.Request, handler):
    """Answer 503 with the reason while Music Assistant is out of reach."""
    try:
        return await handler(request)
    except NotConnected as error:
        raise web.HTTPServiceUnavailable(text=str(error), content_type="text/plain") from None


@web.middleware
async def auth_middleware(request: web.Request, handler):
    state: AppState = request.app[STATE]
    expected = state.access_token

    if not expected or request.path in OPEN_PATHS:
        return await handler(request)
    if state.trusted_proxy and request.remote == state.trusted_proxy:
        return await handler(request)

    supplied = _supplied_token(request)
    if supplied is None or not secrets.compare_digest(
        supplied.encode("utf-8"), expected.encode("utf-8")
    ):
        raise web.HTTPUnauthorized(
            text=say(
                en="Access token required. Open this address with ?token=… once.",
                ru="Нужен токен доступа. Откройте этот адрес один раз с ?token=…",
            ),
            content_type="text/plain",
        )

    if "token" in request.query:
        raise _redirect_without_token(request, expected)
    return await handler(request)


def create_app(state: AppState) -> web.Application:
    """The whole surface on one port: UI, API, socket, track, health."""
    app = web.Application(
        middlewares=[language_middleware, auth_middleware, connection_middleware]
    )
    app[STATE] = state

    page = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    # The script's address carries its content hash in the *path*, so an
    # update is never answered with the previous version's script from a
    # cache — the browser's, or a CDN in front of Home Assistant such as
    # Cloudflare, which caches .js by extension and may ignore query strings.
    # An old script on the new page fails on its first missing element and
    # leaves the page blank.
    script_body = (STATIC_DIR / "app.js").read_bytes()
    script = hashlib.sha256(script_body).hexdigest()[:12]
    page = page.replace('src="static/app.js"', f'src="assets/{script}/app.js"', 1)
    page = page.replace("{{version}}", __version__)

    async def index(_: web.Request) -> web.Response:
        # The page's lang attribute is how the client learns which language
        # to draw itself in — resolved here, where the browser's preference
        # and the configured setting are both known.
        return web.Response(
            text=page.replace('<html lang="en">', f'<html lang="{i18n.current()}">', 1),
            content_type="text/html",
            # Always asked for again, so it always names the current script.
            headers={"Cache-Control": "no-cache"},
        )

    async def versioned_script(request: web.Request) -> web.Response:
        # A stale page asking for an older hash still gets the current script,
        # just not with permission to keep it under that name.
        current = request.match_info["digest"] == script
        return web.Response(
            body=script_body,
            content_type="application/javascript",
            headers={
                "Cache-Control": "public, max-age=31536000, immutable" if current else "no-store"
            },
        )

    async def healthz(_: web.Request) -> web.Response:
        # "ok" even while Music Assistant is unreachable: restarting this
        # process would not bring it any closer, and the page explains why.
        return web.json_response(
            {
                "status": "ok",
                "version": __version__,
                "music_assistant": state.backend is not None,
            }
        )

    async def players(_: web.Request) -> web.Response:
        found = await state.speakers.list_players()
        return web.json_response(
            {
                "players": [
                    {
                        "player_id": p.player_id,
                        "name": p.name,
                        "provider": p.provider,
                        "transport": p.transport,
                        "is_sendspin": p.is_sendspin,
                        "available": p.available,
                        "sync_adjust_ms": p.sync_adjust_ms,
                        # The manual switch, reported separately from the
                        # verdict: the UI has to draw the switch in the
                        # position the user left it, not in the position the
                        # rest of the checks would imply.
                        "enabled": p.user_enabled,
                        "calibratable": p.is_calibratable,
                        "excluded_because": p.exclusion_reason,
                        # A group never makes a sound of its own: it has no
                        # delay setting to miss and nothing to switch off.
                        "renders_audio": p.renders_audio,
                        "sync_adjust_key": p.sync_adjust_key,
                        # Shown when no delay setting was found, so the next
                        # round of diagnosis is a glance rather than a call.
                        "config_keys": list(p.config_keys),
                        "config_error": p.config_error,
                    }
                    for p in found
                ],
                "sign": state.sign,
                "sign_checked": state.sign_checked,
                "chirps_per_round": state.session_config.chirps_per_round,
                "chirps_range": [MIN_CHIRPS_PER_ROUND, MAX_CHIRPS_PER_ROUND],
                # So the UI can quote a duration without duplicating the
                # session's own arithmetic.
                "guard_chirps": state.session_config.guard_chirps,
                "period_seconds": state.session_config.period_seconds,
            }
        )

    async def player_enabled(request: web.Request) -> web.Response:
        """Flip one speaker's manual switch."""
        if state.busy:
            raise web.HTTPConflict(
                text=say(
                    en="A measurement is running — the set of speakers cannot change now.",
                    ru="Идёт измерение — состав колонок сейчас менять нельзя.",
                ),
                content_type="text/plain",
            )

        try:
            payload = await request.json()
        except json.JSONDecodeError:
            raise web.HTTPBadRequest(text="Expected JSON.", content_type="text/plain") from None
        if not isinstance(payload, dict) or not isinstance(payload.get("enabled"), bool):
            raise web.HTTPBadRequest(
                text="enabled must be true or false.", content_type="text/plain"
            )

        player_id = request.match_info["player_id"]
        # Checked against the server's own list, so a stale page cannot leave a
        # switch set for a player that no longer exists.
        known = {p.player_id for p in await state.require_backend().list_players()}
        if player_id not in known:
            raise web.HTTPNotFound(text="No such player.", content_type="text/plain")

        state.set_player_enabled(player_id, payload["enabled"])
        return web.json_response({"player_id": player_id, "enabled": payload["enabled"]})

    async def signal_wav(request: web.Request) -> web.Response:
        try:
            chirps = int(request.query.get("chirps", "20"))
        except ValueError:
            raise web.HTTPBadRequest(reason="chirps must be an integer") from None
        if not 1 <= chirps <= 512:
            raise web.HTTPBadRequest(reason="chirps out of range")

        cfg = state.session_config
        try:
            rate = int(request.query.get("rate", str(cfg.track_sample_rate)))
        except ValueError:
            raise web.HTTPBadRequest(reason="rate must be an integer") from None
        if rate not in SUPPORTED_TRACK_RATES:
            raise web.HTTPBadRequest(reason="unsupported rate")

        try:
            period = float(request.query.get("period", str(cfg.period_seconds)))
        except ValueError:
            raise web.HTTPBadRequest(reason="period must be a number") from None
        if not MIN_PERIOD_SECONDS <= period <= MAX_PERIOD_SECONDS:
            raise web.HTTPBadRequest(reason="period out of range")

        kind = request.query.get("kind", "sweep")
        if kind not in ("sweep", "click"):
            raise web.HTTPBadRequest(reason="kind must be sweep or click")

        if chirps * period > MAX_TRACK_SECONDS:
            raise web.HTTPBadRequest(reason="track too long")

        expected = state.track_signature(chirps, rate, period, kind)
        if not hmac.compare_digest(request.query.get("sig", ""), expected):
            raise web.HTTPForbidden(reason="unsigned track request")

        # Rendered off the event loop: a long track takes numpy a second or
        # two, and the loop is what times the mutes of a running measurement.
        body = await asyncio.to_thread(
            track_wav,
            chirps,
            period,
            cfg.chirp_seconds,
            cfg.f_start,
            cfg.f_end,
            rate,
            kind,
        )
        return web.Response(
            body=body,
            content_type="audio/wav",
            headers={"Cache-Control": "no-store"},
        )

    async def listen_wav(request: web.Request) -> web.Response:
        return web.Response(
            body=click_track_wav(),
            content_type="audio/wav",
            headers={"Cache-Control": "no-store"},
        )

    def store() -> ProfileStore:
        if state.store is None:
            raise web.HTTPServiceUnavailable(
                text=say(
                    en="No state directory configured, so positions cannot be saved.",
                    ru="Не задан каталог состояния, поэтому позиции не сохраняются.",
                ),
                content_type="text/plain",
            )
        return state.store

    async def profiles_list(_: web.Request) -> web.Response:
        return web.json_response(
            {
                "profiles": [_describe_profile(p) for p in store().list()],
                "can_save": state.last_report is not None,
            }
        )

    async def profiles_save(request: web.Request) -> web.Response:
        if state.last_report is None:
            raise web.HTTPBadRequest(
                text=say(
                    en="Nothing to save yet — run a calibration first.",
                    ru="Сохранять пока нечего — сначала проведите калибровку.",
                ),
                content_type="text/plain",
            )
        try:
            payload = await request.json()
        except json.JSONDecodeError:
            raise web.HTTPBadRequest(text="Expected JSON.", content_type="text/plain") from None
        if not isinstance(payload, dict):
            raise web.HTTPBadRequest(text="Expected a JSON object.", content_type="text/plain")
        name = str(payload.get("name", "")).strip()
        if not name:
            raise web.HTTPBadRequest(
                text=say(en="A position needs a name.", ru="У позиции должно быть имя."),
                content_type="text/plain",
            )

        report = state.last_report
        profile = store().save(
            Profile.from_reference(name, report)
            if isinstance(report, ReferenceReport)
            else Profile.from_report(name, report)
        )
        return web.json_response({"profile": _describe_profile(profile)}, status=201)

    async def profiles_apply(request: web.Request) -> web.Response:
        if state.busy:
            raise web.HTTPConflict(
                text=say(en="A measurement is running.", ru="Идёт измерение."),
                content_type="text/plain",
            )

        profile = store().get(request.match_info["name"])
        if profile is None:
            raise web.HTTPNotFound(
                text=say(en="No such position.", ru="Такой позиции нет."),
                content_type="text/plain",
            )

        state.busy = True
        try:
            outcome = await apply_profile(state.speakers, profile)
        except ValueError as error:
            raise web.HTTPBadRequest(text=str(error), content_type="text/plain") from error
        finally:
            state.busy = False

        return web.json_response(
            {
                "applied": [{"player_id": pid, "sync_adjust_ms": ms} for pid, ms in outcome.applied],
                "problems": list(outcome.problems),
                "spread_after_ms": round(outcome.solution.spread_after_ms, 1),
            }
        )

    async def profiles_delete(request: web.Request) -> web.Response:
        if not store().delete(request.match_info["name"]):
            raise web.HTTPNotFound(text="No such position.", content_type="text/plain")
        return web.Response(status=204)

    app.router.add_get("/", index)
    app.router.add_get("/healthz", healthz)
    app.router.add_get("/assets/{digest}/app.js", versioned_script)
    app.router.add_get("/api/players", players)
    app.router.add_post("/api/players/{player_id}/enabled", player_enabled)
    app.router.add_get("/api/profiles", profiles_list)
    app.router.add_post("/api/profiles", profiles_save)
    app.router.add_post("/api/profiles/{name}/apply", profiles_apply)
    app.router.add_delete("/api/profiles/{name}", profiles_delete)
    app.router.add_get("/signal.wav", signal_wav)
    app.router.add_get("/listen.wav", listen_wav)
    app.router.add_get("/ws", _websocket_handler)
    app.router.add_static("/static/", STATIC_DIR)
    return app


def _describe_profile(profile: Profile) -> dict:
    return {
        "name": profile.name,
        "saved_at": profile.saved_at,
        "speakers": len(profile.speakers),
        "spread_before_ms": profile.spread_before_ms,
        "spread_after_ms": profile.spread_after_ms,
    }


def _same_origin(request: web.Request, state: AppState) -> bool:
    """Whether a socket comes from this app's own page.

    A browser sends the login cookie with a socket opened by *any* page, so
    without this another site the user visits could start a calibration.
    Requests without an ``Origin`` (not a browser) and those through the
    trusted ingress proxy are let through; the token check still applies.
    """
    origin = request.headers.get("Origin")
    if not origin:
        return True
    if state.trusted_proxy and request.remote == state.trusted_proxy:
        return True
    hosts = {request.host.lower()}
    forwarded = request.headers.get("X-Forwarded-Host")
    if forwarded:
        hosts.add(forwarded.split(",")[0].strip().lower())
    return urlparse(origin).netloc.lower() in hosts


async def _websocket_handler(request: web.Request) -> web.WebSocketResponse:
    state = request.app[STATE]
    if not _same_origin(request, state):
        raise web.HTTPForbidden(text="Cross-origin socket refused.", content_type="text/plain")
    socket = web.WebSocketResponse(max_msg_size=64 * 1024 * 1024, heartbeat=20.0)
    await socket.prepare(request)

    recorder = BrowserRecorder(socket)
    outbox: asyncio.Queue[dict] = asyncio.Queue()
    running: asyncio.Task | None = None

    async def pump() -> None:
        while True:
            message = await outbox.get()
            with contextlib.suppress(ConnectionResetError):
                await socket.send_json(message)

    pump_task = asyncio.create_task(pump())

    try:
        async for message in socket:
            if message.type == WSMsgType.BINARY:
                recorder.feed(message.data)
                continue
            if message.type != WSMsgType.TEXT:
                continue

            try:
                payload = json.loads(message.data)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue

            kind = payload.get("type")
            if kind == "recording_done":
                recorder.complete(payload.get("sample_rate", 48000))
            elif kind in {"calibrate", "calibrate_reference", "probe_sign", "check", "listen"}:
                if running is not None and not running.done():
                    outbox.put_nowait({"type": "error", "message": _busy_message()})
                else:
                    if type(payload.get("chirps_per_round")) is int:
                        state.set_chirps_per_round(payload["chirps_per_round"])
                    reference = payload.get("reference_id")
                    running = asyncio.create_task(
                        _run_job(
                            kind,
                            state,
                            recorder,
                            outbox,
                            reference_id=reference if isinstance(reference, str) else None,
                        )
                    )
    finally:
        pump_task.cancel()
        if running is not None and not running.done():
            running.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await pump_task

    return socket


async def _run_job(
    kind: str,
    state: AppState,
    recorder: BrowserRecorder,
    outbox: "asyncio.Queue[dict]",
    *,
    reference_id: str | None = None,
) -> None:
    if state.busy:
        outbox.put_nowait({"type": "error", "message": _busy_message()})
        return

    state.busy = True
    try:
        # One view of the speakers for the whole job, switches already applied.
        speakers = state.speakers
        if kind == "listen":
            await play_listening_test(speakers, state.listen_url)
            outbox.put_nowait({"type": "listening"})
            return

        # Mutes and grouping go back to how the user left them whatever
        # happens, and so do the delays if the job does not finish.
        async with preserving(speakers):
            await _measure(kind, state, speakers, recorder, outbox, reference_id=reference_id)
    except Exception as error:  # surfaced to the user rather than swallowed
        logger.exception("calibration failed")
        outbox.put_nowait({"type": "error", "message": str(error)})
    finally:
        state.busy = False


async def _measure(
    kind: str,
    state: AppState,
    speakers: SpeakerBackend,
    recorder: BrowserRecorder,
    outbox: "asyncio.Queue[dict]",
    *,
    reference_id: str | None,
) -> None:
    progress = outbox.put_nowait
    if kind == "check":
        check = await check_alignment(
            speakers,
            recorder,
            config=state.session_config,
            signal_url=state.signal_url,
            progress=lambda event: progress({"type": "progress", **event}),
        )
        outbox.put_nowait({"type": "check", **describe_check(check)})
        return

    if kind == "probe_sign":
        check = await determine_sign(
            speakers,
            recorder,
            config=state.session_config,
            signal_url=state.signal_url,
        )
        state.remember_sign(check.sign, check.conclusive)
        outbox.put_nowait(
            {
                "type": "sign",
                "sign": check.sign,
                "conclusive": check.conclusive,
                "detail": check.detail,
                "observed_ms": round(check.observed_ms, 1),
            }
        )
        return

    if kind == "calibrate_reference":
        if not reference_id:
            raise ValueError(
                say(
                    en="choose the reference speaker first",
                    ru="сначала выберите опорную колонку",
                )
            )
        aligned = await calibrate_to_reference(
            speakers,
            recorder,
            reference_id=reference_id,
            config=state.session_config,
            signal_url=state.signal_url,
            sign=state.sign,
            progress=lambda event: progress({"type": "progress", **event}),
        )
        state.last_report = aligned
        if aligned.observed_sign is not None:
            state.remember_sign(aligned.observed_sign, checked=True)
        outbox.put_nowait({"type": "reference_report", **describe_reference(aligned)})
        return

    report = await calibrate(
        speakers,
        recorder,
        config=state.session_config,
        signal_url=state.signal_url,
        sign=state.sign,
        progress=lambda event: progress({"type": "progress", **event}),
    )
    state.last_report = report
    # A run that saw which way the corrections moved has established the
    # convention as firmly as the dedicated probe would have, and for free.
    if report.observed_sign is not None:
        state.remember_sign(report.observed_sign, checked=True)
    outbox.put_nowait({"type": "report", **describe(report)})


def describe_check(check: AlignmentCheck) -> dict:
    """Flatten a check into something the UI can render directly."""
    rates = list(check.passes)
    offsets = {rate: check.offsets_ms(rate) for rate in rates}
    together = check.together
    return {
        "spread_ms": round(check.spread_ms, 1),
        "in_sync": check.in_sync,
        "rates": rates,
        "problems": list(check.problems),
        "together": (
            None
            if together is None or not together.heard_ms
            else {"spread_ms": round(together.spread_ms, 2), "confirmed": together.confirmed}
        ),
        "players": [
            {
                "player_id": pid,
                "name": check.names.get(pid, pid),
                "offsets_ms": [
                    None if pid not in offsets[rate] else round(offsets[rate][pid], 1)
                    for rate in rates
                ],
            }
            for pid in check.names
        ],
    }


def describe(report: CalibrationReport) -> dict:
    """Flatten a report into something the UI can render directly."""
    return {
        "strategy": report.solution.strategy,
        "sign": report.sign,
        "fits": report.solution.fits,
        "spread_before_ms": round(report.spread_before_ms, 1),
        "spread_after_ms": (
            None if report.spread_after_ms is None else round(report.spread_after_ms, 1)
        ),
        "improved": report.improved,
        "problems": list(report.problems),
        "together": (
            None
            if report.together is None or not report.together.heard_ms
            else {
                "spread_ms": round(report.together.spread_ms, 2),
                "solo_spread_ms": round(report.together.solo_spread_ms, 2),
                "confirmed": report.together.confirmed,
            }
        ),
        "players": [
            {
                "player_id": c.player_id,
                "name": c.name,
                "measured_ms": round(c.measured_ms, 1),
                "current_adjust_ms": c.current_adjust_ms,
                "target_adjust_ms": c.target_adjust_ms,
                "residual_error_ms": round(c.residual_error_ms, 2),
                "clamped": c.clamped,
                "spread_ms": round(c.spread_ms, 2),
            }
            for c in report.solution.corrections
        ],
    }


def describe_reference(report: ReferenceReport) -> dict:
    """Flatten a reference run into something the UI can render directly."""
    return {
        "reference_id": report.reference_id,
        "reference_name": report.reference_name,
        "tolerance_ms": report.tolerance_ms,
        "converged": report.converged,
        "improved": report.improved,
        "worst_before_ms": round(report.worst_before_ms, 1),
        "worst_after_ms": round(report.worst_after_ms, 1),
        "history_ms": [round(value, 1) for value in report.history_ms],
        "together_clicks": report.together_clicks,
        "problems": list(report.problems),
        "players": [
            {
                "player_id": s.player_id,
                "name": s.name,
                "is_reference": s.player_id == report.reference_id,
                "start_adjust_ms": s.start_adjust_ms,
                "final_adjust_ms": s.final_adjust_ms,
                "first_offset_ms": None if s.first_offset_ms is None else round(s.first_offset_ms, 1),
                "final_offset_ms": None if s.final_offset_ms is None else round(s.final_offset_ms, 2),
                "limited": s.limited,
                "unresponsive": s.unresponsive,
            }
            for s in report.speakers
        ],
    }


Connect = Callable[[], Awaitable[SpeakerBackend]]


async def keep_trying(
    state: AppState,
    connect: Connect,
    *,
    retry_seconds: float = RETRY_SECONDS,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> None:
    """Call ``connect`` until it succeeds, keeping the reason it last failed."""
    while state.backend is None:
        try:
            state.backend = await connect()
        except Exception as error:
            state.connection_problem = str(error) or type(error).__name__
            state.connection_setting = getattr(error, "setting", None)
            logger.warning(
                "Music Assistant not reachable: %s — retrying in %.0fs",
                state.connection_problem,
                retry_seconds,
            )
            await sleep(retry_seconds)
        else:
            state.connection_problem = None
            state.connection_setting = None


async def serve(
    state: AppState,
    *,
    host: str = "0.0.0.0",
    port: int = 8080,
    connect: Connect | None = None,
) -> None:
    """Run the app until cancelled. TLS belongs to the reverse proxy.

    The port opens straight away. ``connect``, when given, is then retried in
    the background until Music Assistant answers, and until it does the UI
    says what is wrong instead of the page not loading at all.
    """
    if not state.audio_base_url:
        raise ValueError(
            "audio_base_url is not set. It must be the address Music Assistant "
            "can reach this app on — a service name on the Docker network, or "
            "the host's LAN address — not the address the browser uses. "
            "Set SPEAKER_SYNC_AUDIO_BASE_URL or pass --audio-base-url."
        )

    runner = web.AppRunner(create_app(state))
    await runner.setup()
    await web.TCPSite(runner, host, port).start()

    print(f"  listening on http://{host}:{port} (put TLS in front of it)")
    print(f"  Music Assistant will fetch {state.audio_base_url}/signal.wav")
    if state.store is not None:
        saved = len(state.store.list())
        print(f"  state in {state.store.path} ({saved} saved position(s))")
    else:
        print("  WARNING: no state directory, so positions and the probed sign")
        print("           are forgotten when this process stops.")
    if state.access_token:
        print("  open the UI once with ?token=… — it is then stored in a cookie")
    else:
        print("  WARNING: no access token set, anyone who reaches this can run a")
        print("           calibration. Set SPEAKER_SYNC_ACCESS_TOKEN when exposing it.")

    try:
        if connect is not None:
            await keep_trying(state, connect)
        await asyncio.Event().wait()
    finally:
        await runner.cleanup()
