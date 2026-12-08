# Changelog

## 0.2.3
- **The delay in force is read correctly.** Music Assistant 2.10 leaves the value out of the settings list, so a JBL running 772 ms read as 0. The stored values are now read separately.
- **Applying a saved position** now respects each speaker's own delay direction. With a Sendspin speaker it used to write the correction to the wrong speaker, the wrong way.
- A run that stops half way (phone locked, page closed, a command refused) puts the delays back as they were. After every run, mutes and grouping go back to how you left them. A speaker you had muted stays muted.
- "Calibrate to the reference" only reports "aligned" when the final position was measured, not just predicted.
- The test track is only served for addresses the app itself handed to Music Assistant. Before, anyone on the network could make it render gigabytes of audio.
- The access token is no longer printed in the add-on log. Set your own on the Configuration tab for direct access.
- Fewer requests to Music Assistant during a measurement, a socket from another site is refused, and the add-on installs the code its version names.

## 0.2.2
- The final check of "Calibrate to the reference" is a short tick, like a metronome, once a second on every speaker at once, instead of the sweeps. The result says whether one tick per beat was heard.

## 0.2.1
- **Calibrate to the reference** now works like tuning by ear with a metronome: the reference and one other speaker play a beat together, the microphone hears two clicks, and the other speaker's delay is moved until they become one. No solo rounds. Which click is whose is found by setting the delay twice, 200 ms apart, and seeing which click moves.
- A beat every 2.5 s, so a speaker up to ±1.2 s off (a Bluetooth bridge ~700 ms behind) is measured correctly. 0.2.0 misread such a gap and wrote a wrong delay.
- With more than two speakers they pair with the reference in turn; at the end all play together and the result says whether one click is heard.

## 0.2.0
- **Calibrate to the reference**: pick one speaker as the reference; it is never touched, and every other speaker is measured against it, its delay moved by the difference, and measured again — until all are within 1 ms (up to five passes). Catches a speaker whose delay setting does not move it exactly as far as written, or runs the other way, which a single correction misses.
- The version is shown at the bottom of the page (and in `/healthz`), so it is plain which code is installed.
- The result shows each speaker's offset from the reference before and after, and how the worst offset shrank pass by pass. It can be saved as a position like any other.

## 0.1.9
- Speaker list fits a phone screen: each speaker is a block, the name no longer squeezed into a narrow column.
- A group is no longer reported as missing its delay setting, and has no on/off switch (it is never measured anyway).
- Opened over plain http://, the page says up front that the microphone needs https:// instead of suggesting a separate tab, which would not help.
- The "open without the panel" link is readable in dark mode.

## 0.1.8
- **Check without changes**: measures the speakers as they are, at 44.1 and 48 kHz and all together, and writes nothing.
- **Listen to clicks**: clicks on every speaker at once to judge sync by ear.
- Calibration now uses 44.1 kHz, the format most music is in; the check warns about a speaker whose delay depends on the format.

## 0.1.7
- The verification pass ends with every speaker playing at once and checks that they line up together as they did one by one (about 6.5 s longer).

## 0.1.6
- Softer test sound: a longer, lower sweep (0.5 s, 150–6000 Hz) instead of the shrill whistle.
- More accurate with a reflection right behind the direct sound (e.g. phone on a table).
- An overdriven speaker's distortion can no longer be mistaken for its arrival.

## 0.1.5
- Fix blank panel after an update when a CDN (e.g. Cloudflare) cached the old script.

## 0.1.4
- Refresh button for the speaker list; player settings folded away.
- Updates now really rebuild with the new code (Docker cache fix).

## 0.1.3
- Delay direction known per speaker (Sendspin, AirPlay, Squeezelite); no manual sign check.
- Speaker list: setting names only when the delay setting is missing.

## 0.1.2
- Panel opens even when Music Assistant is unreachable, and says why.
- Music Assistant token is a required option.

## 0.1.1
- First add-on release.
