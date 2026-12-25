<p align="center">
  <img width="300" height="300" alt="Gemini_Generated_Image_zaovfjzaovfjzaov" src="https://github.com/user-attachments/assets/9c1496bd-3859-4466-93b1-2f796c96f2e9" />
</p>

# Quasar: spatial audio for games

Quasar plays a game's sounds and works out how they reach the listener: around corners, through doorways and portals,
over walls and weakly through them, with the echo of the place they are in, on speakers or headphones. It is the audio
engine of [Pulsar](https://github.com/Far-Beyond-Pulsar/Pulsar-Native), and knows nothing of it: no engine type, no
device, no thread of its own.

## Crates

| Crate | What it is |
|---|---|
| `quasar-audio` (`crates/quasar`) | Playback: reads WAV, Ogg Vorbis, MP3 and FLAC whole or as a stream, mixes thousands of voices of which the ones that matter are heard, a spread per sound, buses with filters, compressor and ducking, the shared reverberation, early reflections, speakers up to 7.1 and 9.1.6 or a layout of your own of up to 64, and headphones through a measured head |
| `quasar-space` | Propagation: cuts a level's open space into boxes, joins them at their openings, and finds the ways sound takes with one search from the listener. Doors, portals, what walls are made of, what a place echoes |
| `quasar-voice` | Voice chat: a microphone's sound cleaned of echo and noise and packed with Opus while somebody speaks, and the listener's end that plays those packets evenly however late they come, and without those that are lost. The network is its owner's |
| `quasar-dsp` | Signal processing: panning (VBAP, DBAP), object audio (spread, size, divergence, zones), ambisonics to order 7 (encode, rotate, AllRAD decode), the patch bay, the feedback delay network, the limiter and output safety, downmixes, bass management, speaker calibration, channel orders, delays, filters |
| `quasar-core` | What needs no processing: octave bands, air absorption, distance curves, directional speakers (patterns, measured balloons), the wait-free queue |

`quasar-audio` uses `quasar-dsp` and `quasar-core`, and `quasar-voice` gives it a player's speech as a `Sound::live`. `quasar-space` depends on nothing: its answers go into a voice as an
`Air` and its `Thrown` reflections.

Parts of `quasar-dsp` and `quasar-core` that playback does not use yet: DBAP, bass management, speaker calibration,
directional speakers, ambisonics, and the object renderer (playback has the spread only,
`VoiceControl::set_spread`).

## Playing a sound

See the example at the top of [`crates/quasar/src/lib.rs`](crates/quasar/src/lib.rs): `Mixer::new` gives a mixer for the
device's thread and a handle for the game, `Output::fill` writes what the device asks for, and a `VoiceControl` changes a
sound while it plays.

For the ways through a level, make a `Tile` from what is solid in each 16 m square, join them in a `Map`, and ask a
`Search` how each sound is heard ([`crates/quasar-space/tests/level`](crates/quasar-space/tests/level) is the shortest
whole example).

## What it holds itself to

- The mixer allocates, locks and waits for nothing: `crates/quasar/tests/realtime.rs` counts.
- So does hearing another player: `crates/quasar-voice/tests/realtime.rs`. What late, lost, doubled and harmful packets do
  to speech is measured in `tests/network.rs` beside it.
- Ways are compared with the exact shortest ones through random rooms: `crates/quasar-space/tests/ways.rs`.
- Headphones are compared with the head they were measured from: `crates/quasar/head/README.md`.
- Reverberation times, panning, resampling and the limiter against their published formulas: `crates/quasar-dsp/tests`.

```
cargo test --workspace
cargo run --release -p quasar-audio --example crowd     what 1,000 sounds cost
cargo run --release -p quasar-space --example cost      what a level's ways cost
```

## The engine before 0.2

Until 0.2 Quasar was a scene of outputs and listeners traced by a compute thread, with ray tracing on the CPU and GPU,
acoustic material models, probes baked by [Nebula](https://github.com/Far-Beyond-Pulsar/Nebula) and a cathedral to walk
through. It is on the branch
[`old-engine`](https://github.com/Far-Beyond-Pulsar/Quasar/tree/old-engine).
Its panning, patch bay, reverberation, limiter, resampler and speaker models are the ones used here.

https://github.com/user-attachments/assets/b06229b1-589d-4fb2-ba1e-74ac4bad6793

## License

Copyright (c) 2026 Tristan Poland. [Mozilla Public License 2.0](LICENSE), as Pulsar and its plugins.

The measured head (`crates/quasar/head`) comes from the SADIE II database and stays under the Apache License 2.0, with its
own [`LICENSE.txt`](crates/quasar/head/LICENSE.txt). The branch `old-engine` is under the licence it was published with.
