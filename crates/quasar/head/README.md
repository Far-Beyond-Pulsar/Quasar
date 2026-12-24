# The head sounds are heard through on headphones

`head.bin` (9,392 bytes, little-endian `f32`) holds, for the left ear:

1. 26 filters of 64 samples at 48 kHz, one for each speaker around the head (`quasar_audio::head::speakers`).
2. 684 delays in samples: for every 10 degrees from below to above, every 10 degrees around by the right.

The right ear is its mirror image.

## Where it comes from

The SADIE II database, subject D1 (a Neumann KU100 dummy head), measured from 9,201 directions at the University of
York: C. Armstrong, L. Thresh, D. Murphy, G. Kearney, "A Perceptual Evaluation of Individual and Non-Individual HRTFs:
A Case Study of the SADIE II Database", Applied Sciences 8(11), 2018. <https://doi.org/10.5281/zenodo.12092466>.

It is under the Apache License 2.0 (`LICENSE.txt`). `head.bin` is a changed form of it: the filters and delays were
fitted to the measurements.

## Making it again

Unpack `D1.zip`, then from the root of this repository:

```
cargo run --release -p quasar-audio --example fit_head <D1/D1_HRIR_WAV/48K_24bit> crates/quasar/head/head.bin
```

It says how far the result is from the measurements, over all directions, in sixths of an octave:

| Frequencies | Off by (RMS) |
|---|---|
| 0.1 to 1 kHz | 0.40 dB |
| 1 to 4 kHz | 0.66 dB |
| 4 to 8 kHz | 0.98 dB |
| 8 to 16 kHz | 1.40 dB |

The time between the ears is off by 2 microseconds in half of the directions, and by 11 in the worst twentieth.
