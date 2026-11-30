# Speaker Sync Calibrator

Acoustic latency calibration for multi-room speakers on
[Music Assistant](https://music-assistant.io) and the
[Sendspin](https://www.sendspin-audio.com) protocol.

Put your phone where you actually listen, press one button, and every speaker
in the group ends up arriving at your ear at the same moment.

An independent project, not affiliated with Music Assistant, Sendspin or the
Open Home Foundation.

## Why

Sendspin synchronises playback *timestamps* to within a millisecond — between
two ESP32-S3 boards the measured error is around 50 microseconds. What no
protocol knows is how long the sound takes to get out of the hardware after
that, and there the spread is enormous:

| Device | Output latency |
| --- | --- |
| ESP32 with an I²S DAC | 10–30 ms |
| AVR or soundbar with DSP | 50–100 ms |
| Bluetooth speaker via a bridge | 150–250 ms |

On top of that, sound covers a metre of air in 2.9 ms, so where you sit
matters too. The timestamps agree and the room still sounds smeared.

Music Assistant already has the knob to fix it — a per-player `sync_adjust`,
integer milliseconds, −500 to +500 — but nothing measures what to put in it,
so people pick a number by ear. Speaker Sync Calibrator measures it.

## How it works

The app plays a single long track of chirps spaced on an exact grid, muting
all but one speaker per round, while the phone records continuously.

Because the recording is unbroken and the grid is exact, every round shares
one time base: the unknown offset between the phone's clock and the stream's
clock is the same for all of them and cancels when speakers are compared. And
because exactly one speaker is audible at a time, one speaker's reflections
can never be mistaken for another's direct sound.

Five details carry most of the accuracy:

- **First arrival, not loudest.** A wall bounce arriving 8 ms late is often
  louder than the direct sound. Taking the largest correlation peak would
  report a latency wrong by the reflection delay, so detection takes the first
  excursion above a fraction of the window peak instead.
- **A noise threshold that knows how big the window is.** The largest sample
  in a window of pure noise grows with the window, so a fixed peak-to-noise
  ratio let a *muted* speaker be "detected" at an arbitrary position. The
  threshold carries a `sqrt(2 ln n)` term, and a silent speaker now reports no
  signal instead of a plausible-looking number.
- **No wraparound in the envelope.** `scipy.signal.hilbert` is FFT-based and
  therefore circular; a strong peak at one end of the correlation reappeared
  at the other as a phantom arrival. The correlation is zero-padded so the
  wraparound lands outside the data.
- **A whitened correlation.** An exponential sweep has a pink spectrum, so its
  plain autocorrelation is a wide, rippled pulse, and the first-arrival walk
  could stop on a ripple ~0.2 ms early — or merge a table bounce 0.5 ms behind
  the direct sound into it. Dividing by the sweep's magnitude spectrum keeps
  the pulse clean without costing noise margin.
- **Distortion kept out of the search.** A sweep puts an overdriven speaker's
  harmonics *ahead* of its real arrival (94 ms for the 2nd). The search for the
  first arrival looks at most 30 ms ahead of the loudest peak, so they never
  pass for the direct sound.

Which way each delay setting runs is taken from the specification where
there is one, and **measured, not assumed** where there is not. After
corrections are written the app measures again, so the result is demonstrated
rather than asserted — and that pass ends with every speaker playing at once,
checked against the sum of the solo rounds, so the alignment is confirmed the
way you will actually hear it.

### Calibrating to a reference speaker

The way it is done by ear with a metronome, with the microphone as the ear.
Choose one speaker as the **reference**; its delay is never touched. It and
one other speaker play a beat *together*, one sweep every 2.5 s, and the
microphone hears two clicks per beat. The other speaker's delay is moved
until the two become one. No solo rounds, and no time base shared between
recordings: only the gap between two clicks heard in the same instant.

The gap does not say whose click is whose. Turning the knob does: every step
records the pair twice, with the speaker's delay 200 ms apart, and only one
reading of the two gaps moves by about that much. That gives the offset from
the reference and how far the speaker really moves per millisecond written,
so a setting that is not one-to-one is measured, not assumed. The delay is
set where the clicks coincide and the next step checks it the same way,
until it is within 1 ms. With more than two speakers the rest are muted while
a pair is worked on. At the end all of them play a short tick together, once
a second like a metronome, to confirm one click per beat.

The slow beat is what lets a Bluetooth bridge 700 ms behind be measured at
all: offsets up to ±1.2 s are unambiguous. The solo-round calibration repeats
every 1.3 s, so it could not tell 700 ms late from 600 ms early.

Pick the steadiest speaker as the reference: the one whose latency does not
wander between sessions, typically a wired one rather than Bluetooth. Every
step is measured against it, so its stability is what the whole alignment
rests on. Music Assistant's `sync_adjust` moves the others either way within
±500 ms; only an advance-only setting (Sendspin's `static_delay_ms`) cannot
delay a speaker that is faster than the reference. The report names any
speaker that could not reach the reference.

Why speakers are measured one at a time rather than all together on different
tones, and what the research says about the test signal, is in
[docs/methodology.md](docs/methodology.md).

## Accuracy

Against synthetic ground truth, error stays under 1 ms:

- down to −20 dB SNR (correlating over a 500 ms sweep buys ~30 dB)
- with reflections *louder* than the direct sound, and within 0.05 ms with a
  bounce less than a millisecond behind it
- with an overdriven, distorting speaker
- with 200 ppm microphone clock drift
- at 44.1 and 48 kHz, and on clipped recordings

Below roughly −30 dB SNR it reports no signal rather than a number it cannot
justify.

## Try it without hardware

```bash
pip install -e ".[dev]"
python -m speaker_sync.cli simulate
```

```
Simulated room:
  Кухня (ESP32)              20.0 ms hardware + 2.0 m =   25.8 ms
  Гостиная (ресивер)         80.0 ms hardware + 4.0 m =   91.7 ms
  Спальня (Bluetooth)       220.0 ms hardware + 3.0 m =  228.7 ms

Probing the sync_adjust convention …
  +100 ms moved the arrival +100.0 ms — positive sync_adjust delays the player

Calibrating …
  strategy        align_to_slowest
  spread before     202.9 ms
  spread after        0.2 ms
```

## Run it for real

The app speaks plain HTTP on one port and expects a reverse proxy in front of
it. That is not a limitation but the point: browsers only grant microphone
access in a secure context, so the phone needs a trusted `https://` origin,
and a certificate issued by the proxy beats one the user has to click past.

```bash
pip install -e ".[ma]"

export SPEAKER_SYNC_MA_URL=http://192.168.1.10:8095
export SPEAKER_SYNC_MA_TOKEN=<token with CONFIG_PLAYERS_READ/WRITE>
export SPEAKER_SYNC_AUDIO_BASE_URL=http://192.168.1.20:8080
export SPEAKER_SYNC_ACCESS_TOKEN=$(openssl rand -hex 24)

speaker-sync serve
```

| Variable | What it is |
| --- | --- |
| `SPEAKER_SYNC_MA_URL` | Music Assistant, as reachable **from the app** |
| `SPEAKER_SYNC_MA_TOKEN` | needs the `CONFIG_PLAYERS_READ` / `WRITE` scopes |
| `SPEAKER_SYNC_AUDIO_BASE_URL` | the app, as reachable **from Music Assistant** |
| `SPEAKER_SYNC_ACCESS_TOKEN` | shared secret for the UI, API and socket |
| `SPEAKER_SYNC_STATE_DIR` | saved positions and the probed sign; `/data` in the image |
| `SPEAKER_SYNC_HOST` / `SPEAKER_SYNC_PORT` | bind address, default `0.0.0.0:8080` |
| `SPEAKER_SYNC_TRUSTED_PROXY` | a proxy that authenticates users itself (HA ingress); its requests skip the token |
| `SPEAKER_SYNC_LANGUAGE` | `auto` (default: each browser's language, else English), `en` or `ru` |

`SPEAKER_SYNC_AUDIO_BASE_URL` is the one that catches people out, and it is
required rather than guessed. It is *not* the address the browser uses — it is
how Music Assistant reaches back to fetch the test track, which in a container
is a service name or the host's LAN address, never the bridge address the app
would otherwise infer. Guessing it wrong fails halfway through a calibration
with every speaker muted; requiring it fails at startup.

Open the public address once with `?token=…`. The token is exchanged for an
`HttpOnly` cookie and stripped from the URL — a cookie rather than a header
because a browser cannot set headers on a WebSocket handshake but does send
cookies with one, so the same login covers the UI, the API and the audio
upload socket.

Two routes stay open deliberately: `/healthz`, for container and proxy checks,
and `/signal.wav`, because Music Assistant fetches it with a bare URL from its
announcement command and a token there would land in MA's logs and queue. That
route is a pure function of its query parameters, with no side effects and
nothing about the system in its response.

### Which players take part

A player joins a calibration when it makes a sound and has a `sync_adjust`
setting to write. That is all the measurement needs, so the provider is not a
requirement: whatever synchronisation error a protocol introduces is part of
what gets measured and corrected, as long as it is stable — and an unstable
one shows up in the per-round outlier check rather than silently.

Sendspin gives the tightest guarantee and the UI says so when the group is
mixed, but *requiring* it turned out to exclude everything on real systems
where the same speakers are exposed through another provider.

Sync groups and other aggregates are excluded, along with disabled and hidden
players. When a speaker is unexpectedly sitting out, ask:

```bash
speaker-sync players --ma-url http://192.168.1.10:8095
```

which prints each player's provider, type, `sync_adjust` and the verdict.

### What the delay setting will accept

Its range comes from the server, not from an assumption. Music Assistant's own
`sync_adjust` is a symmetric ±500 ms, but a Sendspin player carries
`static_delay_ms`, which runs 0–5000: it is a latency compensation, so a
positive value makes the player run *early*, and a negative one is refused
outright rather than clamped.

That changes where the alignment can aim. Nothing can be delayed on such a
setting, so the target is the *fastest* speaker and everyone else is pulled
forward to meet it. The solver takes each speaker's own accepted range, works
out which arrival times are within everybody's reach, and picks from that —
which also means a group mixing both kinds of setting still lands together.

### Which way the delay runs

Known per speaker, from its setting and the protocol carrying it:

| setting | protocol | a larger value |
|---|---|---|
| `sendspin_static_delay` (Sendspin's `output_delay_ms`, 0–5000) | any | plays **earlier** |
| `sync_adjust` | AirPlay | plays later (added to the start instant) |
| `sync_adjust` | Squeezelite | plays **earlier** (subtracted from reported elapsed time, then skipped ahead) |

For anything else Music Assistant documents the setting as a millisecond
correction but not which direction is which. Getting it backwards is the worst
outcome available: every correction doubles the error rather than removing it,
and the run still writes its numbers into Music Assistant. On live hardware
229 ms of spread became 460.

The verification pass settles it without being asked. Corrections of known size
went in and the arrival times moved, so comparing two speakers — which cancels
each pass's arbitrary origin — says which way the setting runs. When it
contradicts what the run assumed, the corrections are re-applied the other way
round and verified again, and the convention is remembered for next time.

### How the track is played

Through the group's queue, as ordinary playback — not as an announcement.

An announcement looks like the obvious fit: it takes a plain URL and restores
whatever was playing afterwards. But it is addressed to one player, and it
deliberately overrides that player's volume and mute so that it is heard no
matter what. Those are exactly the controls this measurement steers with. On
live hardware the leader played through every round, the other speakers never
made a sound, and the report came back announcing a wired output and a
Bluetooth speaker aligned to within half a millisecond of each other.

The cost is that a calibration stops what was playing and does not put it back.

A speaker also has to be able to *mute*. Muting is what makes a round a solo,
and Music Assistant has a per-player setting for how — or whether — it may mute
at all. A speaker that accepts the command and plays on does not cost a
reading: every round then measures that one speaker, and the report comes back
saying the system is perfectly aligned. Both directions are checked before the
track starts, since a speaker that cannot be unmuted never sounds at all.

A speaker also has to be able to *join the group*. The whole method rests on
one stream reaching every speaker at once — that is what gives the rounds a
common time base — so a speaker Music Assistant will not sync with the others
receives nothing and records as silence. That is checked before the track
starts, and the speakers that failed to join are named, because the symptom
otherwise looks exactly like a microphone problem in the room.

Alongside those automatic checks there is a manual switch per speaker in the
UI. Being capable is not the same as being wanted: a subwoofer, a speaker in
another room, one whose delay you set by hand. A speaker switched off is not
measured, not put in the playback group, and not written to — the write is
refused at the boundary rather than left to a filter somewhere upstream to
remember. The switches live in the state file, so they survive a restart.

### Round length

Each speaker gets a run of chirps, of which the first couple are discarded —
they cover the gap between issuing a mute and it taking effect. The rest are
the readings the median is taken over, so the count is the session's main
trade-off: more readings are harder for one glitch to move and give the
per-round outlier check more to work with, at a directly proportional cost in
time, doubled because every run is measured and then verified.

Five is the default and leaves three readings per speaker. The UI takes any
value from 3 to 40 and quotes what it buys and what it costs before you start.
A noisy room or a speaker that wakes up slowly is the case for raising it.

### Listening positions

A calibration belongs to the spot the phone was standing in — the compensation
covers the flight of sound through the room as well as the hardware, at about
2.9 ms per metre. The sofa and the kitchen therefore want different
corrections. Save each as a named position and switch between them with one
click, no test tones.

What a position stores is each speaker's *intrinsic* latency, not the finished
correction. Applying one re-runs the solver over the speakers that are
actually present, so a system that has since lost or gained a speaker gets a
correct alignment rather than a replay of stale numbers.

The same file remembers which way `sync_adjust` runs on your server, which is
established by probing and costs two measurement passes — so
`SPEAKER_SYNC_STATE_DIR` wants to be a volume. Without one, every restart forgets
both.

### Docker

```bash
cp .env.example .env   # fill in the four variables above
docker compose up -d --build
```

The compose file defines the container and nothing else — routing, TLS and
certificates are left to whatever proxy you put in front. The service listens
on `8080`, and reads `X-Forwarded-Proto` to decide whether to mark its session
cookie `Secure`, so a proxy terminating TLS needs to pass that header.

The `/data` volume is the part not to skip: it holds the saved positions and
the probed sign, and without it both are gone on every restart.

### Home Assistant add-on

This repository is also a Home Assistant add-on repository. In Home Assistant:
**Settings → Add-ons → Add-on Store → ⋮ → Repositories**, add
`https://github.com/vshivtsev-dev/speaker-sync-calibrator`, and install **Speaker Sync Calibrator**.

Next to the Music Assistant add-on it needs no configuration beyond a Music
Assistant token, which is a required option:

- Music Assistant's address is looked up through the Supervisor.
- `SPEAKER_SYNC_AUDIO_BASE_URL` becomes the add-on's own address on the internal
  network, which the Music Assistant add-on can reach.
- The UI is served through ingress, so it opens from the sidebar behind the
  Home Assistant login and its HTTPS — the secure context the microphone
  needs. Requests from the ingress proxy skip the access token
  (`SPEAKER_SYNC_TRUSTED_PROXY`); the optional direct port still requires it.

The add-on lives in `addon/` and installs the package from this
repository's archive at the ref named by `SPEAKER_SYNC_REF` in
`addon/Dockerfile`. Its own documentation is `addon/DOCS.md`.

## Status

Complete and covered by 254 tests that need no hardware: Music Assistant sits
behind a narrow port, and a simulated room renders audio the detector
genuinely has to measure.

The adapter goes through `music-assistant-client`'s own typed controllers
rather than hand-written command strings, so the library is the authority on
what things are called. Two of its details are easy to get wrong and are
pinned by tests: `send_command` waits on a future that only the read loop
inside `start_listening` resolves, so an adapter that merely connects hangs on
its first call rather than failing; and `play_announcement` plays a chime
before the audio unless told not to, which would put unknown sound at an
unknown time right where the measurement starts.

Still unexercised against live hardware: the real acoustics. Everything up to
the speaker cone is tested.

## Layout

```
src/speaker_sync/
  dsp/          signal generation, arrival detection, robust statistics
  calibration/  round planning, analysis, solver, sign probe, saved positions
  ma/           the port, and the Music Assistant adapter behind it
  web/          UI, microphone capture, track endpoint, access token
  addon.py      Home Assistant add-on launcher: options and Supervisor discovery
addon/          the Home Assistant add-on (config, Dockerfile, docs)
sim/            fake Music Assistant and a virtual room, for tests
```
