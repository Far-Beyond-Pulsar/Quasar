//! The mixer allocates and frees nothing, whatever plays: a device's thread
//! that waits for the allocator is heard as a crackle.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::Arc;

use quasar_audio::{
    Bus, BusControl, Change, Clip, Compressor, CustomLayout, Desk, Feed, Mix, MixControl, Mixer,
    Output, Placed, RATE, Range, Sound, Stage, Start, Surround, Thrown, Voice, VoiceControl,
};

thread_local! {
    /// Calls to the allocator while it is watched.
    static CALLS: Cell<Option<usize>> = const { Cell::new(None) };
}

struct Watched;

fn count() {
    CALLS.with(|calls| calls.set(calls.get().map(|n| n + 1)));
}

// SAFETY: every call is the system allocator's own.
unsafe impl GlobalAlloc for Watched {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, at: *mut u8, layout: Layout) {
        count();
        unsafe { System.dealloc(at, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Watched = Watched;

#[test]
fn mixing_never_calls_the_allocator() {
    let (mut mixer, handle) = Mixer::new(512);
    handle.set_most_heard(32);
    let clip = Arc::new(Clip::new(&[&vec![0.1; RATE as usize / 20]]));
    let wave = vec![0.1; RATE as usize / 20];
    let eight = Arc::new(Clip::new(&[&wave[..]; 8]));
    let speech = BusControl::new(1);
    let quiet = Arc::new(MixControl::default());
    let desk = || {
        let mut bus = Bus::new(Arc::clone(&speech), 0);
        bus.range.low_pass = 3_000.0;
        bus.compressor = Some(Compressor {
            above: -20.0,
            ratio: 4.0,
            attack: 0.01,
            release: 0.1,
            makeup: 3.0,
        });
        let buses = vec![Bus::new(BusControl::new(0), 0), bus];
        let changes = vec![Change {
            bus: 1,
            volume: -12.0,
            range: Range::default(),
            pauses: true,
        }];
        let mix = Mix {
            control: Arc::clone(&quiet),
            changes,
            fade_in: 0.1,
            fade_out: 0.1,
        };
        Desk::new(buses, vec![mix], Vec::new())
    };
    let mut heard = None;
    let mut controls = Vec::new();
    let mut output = Output::new(44_100, 2);
    let mut out = vec![0.0; 2048];
    for round in 0..200u32 {
        for i in 0..3 {
            let gain = Placed::centred((i + 1) as f32 * 0.1);
            let control = VoiceControl::new(gain, 0.5 + (round % 7) as f32 * 0.3, 1.0);
            // More of them than walls are lent to, that come and go.
            control.set_thrown(
                (round % 5) as usize,
                Thrown {
                    placed: gain,
                    late: 0.01 * i as f32,
                    ..Thrown::NOTHING
                },
            );
            let start = Start {
                looping: round % 5 == 0,
                mono: true,
                ..Start::default()
            };
            controls.push(Arc::clone(&control));
            handle.play(Voice::new(control, Sound::Clip(Arc::clone(&clip)), start));
        }
        // And three that share a reading of eight channels.
        let shared = (0..3).map(|i| {
            let control = VoiceControl::new(Placed::centred(0.3), 1.0, 1.0);
            control.set_channel(i);
            controls.push(Arc::clone(&control));
            let start = Start {
                looping: round % 5 == 0,
                mono: i > 0,
                ..Start::default()
            };
            (control, start)
        });
        let shared = shared.collect();
        handle.play_feed(Feed::new(Sound::Clip(Arc::clone(&eight)), 8, shared));
        for (i, control) in controls.iter().enumerate() {
            control.set_channel((round + i as u32) % 9);
        }
        controls
            .iter()
            .step_by(2)
            .for_each(|c| c.set_bus(round % 3));
        if round % 8 == 0 {
            handle.set_desk(desk());
            quiet.set_on(round % 16 == 0);
        }
        if round % 50 == 0 {
            heard = handle.tap(1024);
        }
        if round % 10 == 9 {
            controls.drain(..10).for_each(|control| control.stop(0.0));
        }
        CALLS.set(Some(0));
        output.fill(&mut mixer, &mut out);
        assert_eq!(CALLS.take(), Some(0), "round {round}");
    }
    assert!(heard.is_some_and(|heard| !heard.is_empty()));
}

#[test]
fn ambisonic_sounds_never_call_the_allocator() {
    let (mut mixer, handle) = Mixer::new(64);
    let wave = vec![0.05; RATE as usize / 20];
    let third = Arc::new(Clip::new(&[&wave[..]; 16]));
    let mut output = Output::new(48_000, 8);
    let mut out = vec![0.0; 8 * 512];
    // As many speakers as there can be, in two rings.
    let places: Vec<[f32; 3]> = (0..64)
        .map(|at| {
            let around = (at / 2) as f32 * std::f32::consts::TAU / 32.0;
            let (sin, cos) = around.sin_cos();
            [sin, (at % 2) as f32 * 0.7, -cos]
        })
        .collect();
    let stages = [
        Stage::Speakers,
        Stage::Headphones,
        Stage::Surround(Surround::Eight),
        Stage::Custom(CustomLayout::new(&places, &[3]).unwrap()),
    ];
    let mut many = Output::new(44_100, 64);
    let mut heard = vec![0.0; 64 * 512];
    handle.set_room([1.0; 3]);
    for round in 0..160u32 {
        if round % 40 == 0 {
            handle.set_stage(stages[(round / 40) as usize]);
        }
        let control = VoiceControl::new(Placed::centred(0.5), 1.0, 1.0);
        let start = Start {
            looping: round % 3 == 0,
            ..Start::default()
        };
        let sound = Sound::Clip(Arc::clone(&third));
        let voice = Voice::ambisonic(Arc::clone(&control), sound, start).unwrap();
        handle.play(voice);
        let (sin, cos) = (round as f32 * 0.3).sin_cos();
        control.set_rotation([[cos, 0.0, -sin], [0.0, 1.0, 0.0], [sin, 0.0, cos]]);
        CALLS.set(Some(0));
        if round < 120 {
            output.fill(&mut mixer, &mut out);
        } else {
            many.fill(&mut mixer, &mut heard);
        }
        assert_eq!(CALLS.take(), Some(0), "round {round}");
        if round % 10 == 9 {
            control.stop(0.0);
        }
        handle.sweep();
    }
}
