//! What a crowded scene costs the device's thread: many looping sounds, the
//! loudest of them mixed.
//!
//! `cargo run --release -p quasar-audio --example crowd [playing] [mixed] [buses] [walls] [shared] [stage] [thrown]`
//!
//! Every bus filters, equalises and compresses what it holds. With `walls` 1
//! every sound comes through one, into a room. With `shared` 8, every 8 of them
//! are speakers of one file, each with a channel of it. With `stage` 1 all are
//! around the listener, who turns, on headphones, with 2 on 7.1 speakers and with
//! 3 on 9.1.6. With `thrown` 16, seven walls throw back each of the first 16.

use std::sync::Arc;
use std::time::Instant;

use quasar_audio::{
    Air, BLOCK, Bus, BusControl, Clip, Compressor, Desk, Feed, MOST_THROWN, Mixer, Placed, RATE,
    Range, Sound, Stage, Start, Surround, Thrown, Tone, Voice, VoiceControl,
};

/// `count` buses in a chain of groups of four, each with all it can have.
fn desk(count: usize) -> Desk {
    let bus = |at: usize| {
        let mut bus = Bus::new(BusControl::new(at as u32), at.saturating_sub(1) / 4);
        bus.range = Range {
            high_pass: 60.0,
            low_pass: 12_000.0,
        };
        bus.tone = Tone {
            low: 2.0,
            middle: -2.0,
            middle_hz: 800.0,
            high: 1.0,
        };
        bus.compressor = Some(Compressor {
            above: -18.0,
            ratio: 3.0,
            attack: 0.01,
            release: 0.2,
            makeup: 2.0,
        });
        bus
    };
    Desk::new((0..count).map(bus).collect(), Vec::new(), Vec::new())
}

fn main() {
    // As on a device's thread ([`quasar_audio::Output`]).
    quasar_dsp::set_flush_to_zero();
    let mut args = std::env::args().skip(1).map_while(|arg| arg.parse().ok());
    let playing: usize = args.next().unwrap_or(1000);
    let mixed: usize = args.next().unwrap_or(256);
    let buses: usize = args.next().unwrap_or(0);
    let walls = args.next().unwrap_or(0) > 0;
    let shared: usize = args.next().unwrap_or(0).min(32);
    let stage = match args.next().unwrap_or(0) {
        0 => Stage::Speakers,
        1 => Stage::Headphones,
        2 => Stage::Surround(Surround::Eight),
        _ => Stage::Surround(Surround::Sixteen),
    };
    let thrown: usize = args.next().unwrap_or(0);
    // Where sound `n` is after `block` blocks.
    let place = |n: usize, block: usize, level: f32| {
        if stage == Stage::Speakers {
            return Placed::centred(level);
        }
        let angle = n as f32 * 2.4 + block as f32 * 0.02;
        let up = (n % 19) as f32 / 9.5 - 0.95;
        let flat = (1.0 - up * up).sqrt();
        Placed {
            level,
            to: [angle.sin() * flat, up, -angle.cos() * flat],
        }
    };

    // A few seconds each of 32 different sounds, as a level shares them.
    let clips: Vec<Arc<Clip>> = (0..32)
        .map(|n| {
            let hum = |i: usize| (i as f32 * (n + 5) as f32 * 0.002).sin() * 0.1;
            let wave: Vec<f32> = (0..(2 + n % 5) * RATE as usize).map(hum).collect();
            Arc::new(Clip::new(&vec![&wave[..]; shared.max(1)]))
        })
        .collect();
    for (what, pitched) in [
        ("at their own pitch", false),
        ("each at another pitch", true),
    ] {
        let (mut mixer, handle) = Mixer::new(playing.max(1));
        handle.set_most_heard(mixed);
        handle.set_stage(stage);
        if buses > 0 {
            handle.set_desk(desk(buses));
        }
        let mut controls = Vec::new();
        let mut speakers = Vec::new();
        for n in 0..playing {
            let gain = place(n, 0, 0.01 + (n * 7919 % 1000) as f32 / 1.0e4);
            let pitch = if pitched {
                0.8 + (n / shared.max(1) % 41) as f32 * 0.01
            } else {
                1.0
            };
            let control = VoiceControl::new(gain, pitch, 1.0);
            if walls {
                control.set_air(Air {
                    middle: 0.5,
                    high: 0.4,
                    room: 0.01,
                });
            }
            for at in 0..if n < thrown { MOST_THROWN } else { 0 } {
                let placed = place(n + 7 * at, 0, 0.1);
                let late = 0.005 + 0.004 * at as f32;
                let air = Air {
                    middle: 0.9,
                    high: 0.8,
                    room: 0.0,
                };
                control.set_thrown(at, Thrown { placed, late, air });
            }
            control.set_bus((n % buses.max(1)) as u32);
            controls.push(Arc::clone(&control));
            let start = Start {
                looping: true,
                mono: true,
                ..Start::default()
            };
            let sound = Sound::Clip(Arc::clone(&clips[n % clips.len()]));
            if shared == 0 {
                handle.play(Voice::new(control, sound, start));
                continue;
            }
            control.set_channel(speakers.len() as u32 + 1);
            speakers.push((control, start));
            if speakers.len() == shared || n + 1 == playing {
                handle.play_feed(Feed::new(sound, shared, std::mem::take(&mut speakers)));
            }
        }
        let mut times: Vec<f64> = (0..10 * RATE as usize / BLOCK)
            .map(|block| {
                // The view moves: every sound's level changes sixty times a second.
                if block % 3 == 0 {
                    for (n, control) in controls.iter().enumerate() {
                        let sway = ((block + n) as f32 * 0.01).sin() * 0.004;
                        let level = 0.01 + (n * 7919 % 1000) as f32 / 1.0e4 + sway;
                        control.place(place(n, block, level.max(0.0)));
                    }
                }
                let began = Instant::now();
                std::hint::black_box(mixer.block());
                began.elapsed().as_secs_f64()
            })
            .collect();
        let block = BLOCK as f64 / f64::from(RATE);
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        times.sort_by(f64::total_cmp);
        println!(
            "{playing} sounds, {} mixed, {buses} buses, {shared} to a file, {what}: {:.1}% of a core ({:.0} us of {:.0} a block, 99th percentile {:.0} us)",
            handle.stats().mixed,
            mean / block * 100.0,
            mean * 1e6,
            block * 1e6,
            times[times.len() * 99 / 100] * 1e6,
        );
    }
}
