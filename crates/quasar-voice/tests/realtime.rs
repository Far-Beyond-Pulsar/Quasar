//! Hearing a voice allocates and frees nothing, whatever the network does: it
//! happens on the device's thread.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use common::{BLOCK, Chance, MS, packets, vowel};
use quasar_audio::Live;
use quasar_voice::{Opens, hearing};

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
fn hearing_never_calls_the_allocator() {
    let mut chance = Chance(9);
    let mut sent = packets(&vowel(8_000), Opens::Always);
    sent.retain(|_| chance.next() > 0.15);
    for (at, packet) in &mut sent {
        *at += (chance.next() * 80.0) as usize * MS;
        if chance.next() < 0.1 {
            // Not what Opus wrote.
            let place = 5 + (chance.next() * (packet.len() - 5) as f32) as usize;
            packet[place] ^= 0x55;
        }
    }
    sent.sort_by_key(|(at, _)| *at);
    let mut sent = sent.into_iter().peekable();
    let (mut incoming, mut heard) = hearing();
    let mut block = [0.0; BLOCK];
    for at in 0..8_000 * MS / BLOCK {
        while let Some((_, packet)) = sent.next_if(|(when, _)| *when <= at * BLOCK) {
            assert!(incoming.push(&packet));
        }
        CALLS.set(Some(0));
        if at % 400 < 370 {
            heard.fill(&mut block);
        } else {
            heard.pass(BLOCK);
        }
        let calls = CALLS.take();
        assert_eq!(calls, Some(0), "in block {at}");
    }
}
