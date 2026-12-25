//! The listener's end: packets, whatever the network did to them, played as
//! even speech.
//!
//! Packets wait until nearly all have arrived, however unevenly they come,
//! and not longer. When the network changes, the speech is played a little
//! faster or slower at the same pitch until it fits again, or a silence takes
//! the difference. A lost packet is played from the copy the next one has of
//! it, or made up by Opus from what came before.
//!
//! All of it happens on the mixer's thread, in time with what is played, so
//! the clock is the sound itself. It allocates, locks and waits for nothing.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use opus1::{Channels, OpusDecoder, SampleRate};
use quasar_audio::Live;
use quasar_core::spsc::{SpscConsumer, SpscProducer, spsc_channel};

use crate::FRAME;
use crate::delays::{Delays, start};
use crate::packet::Packet;
use crate::stretch::{LONGEST, lengthen, shorten};

/// Packets that can wait to be played, a power of two: over a second.
const SHELF: usize = 64;
/// Samples made up at a time while nothing comes: 10 ms.
const HALF: usize = FRAME / 2;
/// Samples made up in a row before it is given up: 120 ms. By then Opus has
/// faded them out.
const MOST_MADE_UP: usize = 6 * FRAME;
/// How much longer than it has to a packet may wait before the speech is
/// shortened: 15 ms, the longest period that is taken out.
const LATE: i64 = FRAME as i64 * 3 / 4;
/// Later than this, 80 ms, any piece of it is taken out, alike or not.
const TOO_LATE: i64 = 4 * FRAME as i64;
/// Later than this, 300 ms, some is left out.
const FAR_TOO_LATE: i64 = 15 * FRAME as i64;
/// Packets that a number may go back before it is another talker's: 10 s.
const BACK: u32 = 500;

/// What both ends know.
#[derive(Default)]
struct Shared {
    talking: AtomicBool,
    /// Bits of an `f32`.
    level: AtomicU32,
    /// Samples.
    wait: AtomicU32,
    lost: AtomicU32,
}

/// The two ends of one player's speech: packets go into the one, and the
/// mixer plays the other.
pub fn hearing() -> (Incoming, Hearing) {
    let shared = Arc::new(Shared::default());
    let (packets, waiting) = spsc_channel(SHELF);
    let incoming = Incoming {
        packets,
        shared: Arc::clone(&shared),
    };
    let decoder = OpusDecoder::new(SampleRate::Hz48000, Channels::Mono);
    let hearing = Hearing {
        packets: waiting,
        shared,
        // It is the rate and the channels that could be wrong.
        decoder: decoder.expect("Opus decodes one channel at 48 kHz"),
        shelf: Box::new([None; SHELF]),
        delays: Delays::default(),
        clock: 0,
        heard_from: i64::MIN / 2,
        next: 0,
        talks: false,
        made_up: 0,
        ready: Box::new([0.0; LONGEST]),
        given: 0,
        made: 0,
        level: 0.0,
    };
    (incoming, hearing)
}

/// Where a player's packets go in.
pub struct Incoming {
    packets: SpscProducer<Packet>,
    shared: Arc<Shared>,
}

impl Incoming {
    /// Take a packet as it came. `false` for one that is none of a
    /// [`Talker`](crate::Talker)'s, and when over a second of them waits:
    /// nothing plays them.
    pub fn push(&mut self, packet: &[u8]) -> bool {
        Packet::read(packet).is_some_and(|packet| self.packets.push(packet).is_ok())
    }

    /// Whether the player speaks, heard or not.
    pub fn is_talking(&self) -> bool {
        self.shared.talking.load(Ordering::Relaxed)
    }

    /// How loud the speech is now, as it was spoken: 0 to 1, for a mouth to
    /// move by. 0 where it is not heard.
    pub fn level(&self) -> f32 {
        f32::from_bits(self.shared.level.load(Ordering::Relaxed))
    }

    /// Seconds that packets wait for later ones.
    pub fn wait(&self) -> f32 {
        self.shared.wait.load(Ordering::Relaxed) as f32 / quasar_audio::RATE as f32
    }

    /// The share of the last seconds' packets that did not come in time.
    pub fn lost(&self) -> f32 {
        f32::from_bits(self.shared.lost.load(Ordering::Relaxed))
    }
}

/// The mixer's end: see the module.
pub struct Hearing {
    packets: SpscConsumer<Packet>,
    shared: Arc<Shared>,
    decoder: OpusDecoder,
    /// Each at its number, modulo the size.
    shelf: Box<[Option<Packet>; SHELF]>,
    delays: Delays,
    /// Samples played so far.
    clock: i64,
    /// When the last packet came.
    heard_from: i64,
    /// The packet to play next.
    next: u32,
    talks: bool,
    /// Samples made up in place of `next` so far.
    made_up: usize,
    /// Samples made, of which the first are given out.
    ready: Box<[f32; LONGEST]>,
    given: usize,
    made: usize,
    level: f32,
}

impl Live for Hearing {
    fn fill(&mut self, out: &mut [f32]) {
        self.receive();
        let mut rest = &mut *out;
        while !rest.is_empty() {
            if self.given == self.made {
                self.given = 0;
                self.made = self.make(rest.len()).min(LONGEST);
                continue;
            }
            let count = rest.len().min(self.made - self.given);
            let (now, later) = rest.split_at_mut(count);
            now.copy_from_slice(&self.ready[self.given..self.given + count]);
            self.given += count;
            self.clock += count as i64;
            rest = later;
        }
        let square: f32 = out.iter().map(|sample| sample * sample).sum();
        let level = (square / out.len().max(1) as f32).sqrt();
        // It falls over a tenth of a second: a mouth does not flutter.
        let fall = out.len() as f32 / (quasar_audio::RATE / 10) as f32;
        self.level = level.max(self.level * (1.0 - fall).max(0.0));
        self.tell();
    }

    fn pass(&mut self, frames: usize) {
        self.receive();
        self.clock += frames as i64;
        self.talks = false;
        (self.given, self.made, self.made_up) = (0, 0, 0);
        // Its time went by unheard.
        while let Some(first) = self.first()
            && self.due(first) + (FRAME as i64) < self.clock
        {
            self.next = first + 1;
        }
        self.level = 0.0;
        self.tell();
    }
}

impl Hearing {
    /// Put what has come on the shelf.
    fn receive(&mut self) {
        while let Some(packet) = self.packets.pop() {
            let number = packet.number;
            if self.next.saturating_sub(number) > BACK {
                self.shelf.fill(None);
                self.delays = Delays::default();
                self.decoder.reset_state();
                self.talks = false;
                self.next = number;
            }
            self.delays.arrived(number, self.clock, packet.held);
            self.heard_from = if packet.last {
                i64::MIN / 2
            } else {
                self.clock
            };
            let place = &mut self.shelf[number as usize % SHELF];
            if number >= self.next && place.is_none_or(|old| old.number < number) {
                *place = Some(packet);
            }
        }
    }

    fn tell(&self) {
        let is_talking = self.clock - self.heard_from < MOST_MADE_UP as i64;
        self.shared.talking.store(is_talking, Ordering::Relaxed);
        self.shared
            .level
            .store(self.level.to_bits(), Ordering::Relaxed);
        self.shared
            .wait
            .store(self.delays.wait() as u32, Ordering::Relaxed);
        self.shared
            .lost
            .store(self.delays.lost().to_bits(), Ordering::Relaxed);
    }

    fn get(&self, number: u32) -> Option<Packet> {
        self.shelf[number as usize % SHELF].filter(|packet| packet.number == number)
    }

    /// The first packet still to be played.
    fn first(&self) -> Option<u32> {
        let numbers = self.shelf.iter().flatten().map(|packet| packet.number);
        numbers.filter(|number| *number >= self.next).min()
    }

    /// When packet `number` is to be played.
    fn due(&self, number: u32) -> i64 {
        self.delays.wait() - self.delays.waited(start(number), 0)
    }

    /// Make some samples, of silence no more than `wanted`. How many.
    fn make(&mut self, wanted: usize) -> usize {
        // Some steps only pass a packet by; there are no more than these.
        for _ in 0..2 * SHELF {
            let made = if self.talks {
                self.go_on()
            } else {
                match self.first() {
                    Some(first) if self.due(first) <= self.clock => {
                        self.next = first;
                        self.talks = true;
                        self.made_up = 0;
                        continue;
                    }
                    first => {
                        let left = first.map_or(i64::MAX, |first| self.due(first) - self.clock);
                        let count = left.min(wanted.min(LONGEST) as i64) as usize;
                        self.ready[..count].fill(0.0);
                        count
                    }
                }
            };
            if made > 0 {
                return made;
            }
        }
        self.ready[..HALF].fill(0.0);
        HALF
    }

    /// Make the next samples of speech, or take a step without any.
    fn go_on(&mut self) -> usize {
        let late = self.delays.waited(start(self.next), self.clock) - self.delays.wait();
        let first = self.first();
        if late > FAR_TOO_LATE && first.is_some() {
            // Go on from what is due now, or the last there is.
            let due = self.next + (late / FRAME as i64) as u32;
            while let Some(first) = self.first()
                && first < due
                && self.shelf.iter().flatten().any(|p| p.number > first)
            {
                self.next = first + 1;
            }
            self.next = self.first().unwrap_or(self.next);
            self.made_up = 0;
            return self.make_up(HALF);
        }
        if let Some(packet) = self.get(self.next) {
            self.next += 1;
            self.made_up = 0;
            self.delays.was_there(true);
            self.talks = !packet.last;
            let mut frame = [0.0; FRAME];
            let decoded = self.decoder.decode(packet.opus(), FRAME, &mut frame);
            self.clean(decoded.is_ok_and(|count| count == FRAME), &mut frame);
            if late < 0 {
                return lengthen(&frame, &mut self.ready);
            }
            let left = if late > LATE {
                shorten(&mut frame, late > TOO_LATE)
            } else {
                FRAME
            };
            self.ready[..left].copy_from_slice(&frame[..left]);
            return left;
        }
        let Some(first) = first else {
            // Late, lost or never said: what comes next will tell.
            if self.made_up == 0 {
                self.delays.was_there(false);
            }
            self.made_up += HALF;
            self.talks = self.made_up < MOST_MADE_UP;
            return self.make_up(HALF);
        };
        if (first - self.next) as usize * FRAME >= MOST_MADE_UP {
            // There was a silence between them, and what said so is lost.
            self.talks = false;
            return self.make_up(HALF);
        }
        self.next += 1;
        if self.made_up == 0 {
            self.delays.was_there(false);
        }
        if self.made_up >= FRAME {
            self.made_up -= FRAME;
            return 0;
        }
        self.made_up = 0;
        let Some(after) = self.get(self.next) else {
            return self.make_up(FRAME);
        };
        let mut frame = [0.0; FRAME];
        let decoded = self.decoder.decode_fec(after.opus(), FRAME, &mut frame);
        self.clean(decoded.is_ok(), &mut frame);
        self.ready[..FRAME].copy_from_slice(&frame);
        FRAME
    }

    /// Let Opus go on with what it played last.
    fn make_up(&mut self, count: usize) -> usize {
        let mut frame = [0.0; FRAME];
        let decoded = self.decoder.decode(&[], count, &mut frame[..count]);
        self.clean(decoded.is_ok(), &mut frame);
        if !self.talks {
            for (at, sample) in frame[..count].iter_mut().enumerate() {
                *sample *= 1.0 - (at as f32 + 0.5) / count as f32;
            }
        }
        self.ready[..count].copy_from_slice(&frame[..count]);
        count
    }

    /// Packets of a player who means harm decode to anything at all.
    fn clean(&mut self, is_decoded: bool, frame: &mut [f32; FRAME]) {
        if !is_decoded || frame.iter().any(|sample| !sample.is_finite()) {
            self.decoder.reset_state();
            frame.fill(0.0);
        }
        for sample in frame {
            *sample = sample.clamp(-1.0, 1.0);
        }
    }
}
