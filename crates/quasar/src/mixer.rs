//! Every playing sound into what the listener hears.
//!
//! The mixer holds all sounds of a session, heard or not. Each block it
//! ranks them by how loud they are where the listener is and mixes the
//! loudest; the others only keep their place, which costs next to nothing.
//! So a sound that is far away, or crowded out, comes back exactly where it
//! would be, and no sound is ever refused because others play.
//!
//! The [`Mixer`] runs on the device's thread: it never waits, allocates or
//! frees. Sounds reach it, and ended ones leave it, through wait-free queues
//! held by the [`MixerHandle`]. So does its [`Desk`]: the buses the sounds
//! play into on their way out.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Instant;

use quasar_core::spsc::{SpscConsumer, SpscProducer, spsc_channel};
use quasar_dsp::{OutputMeter, OutputSafety, OutputSafetyConfig};

use crate::desk::Desk;
use crate::feed::Feed;
use crate::room::{Room, RoomControl};
use crate::stage::{Stage, Stand};
use crate::thrown::Walls;
use crate::voice::{Around, Scratch, Step, Voice, approach, per_block};
use crate::wave::{Wave, ramp};
use crate::{BLOCK, RATE};

/// Level under which a sound is not worth mixing: -80 dB.
pub const INAUDIBLE: f32 = 1.0e-4;
/// How much louder an unheard sound must be to take a heard one's place, so
/// two equal ones do not trade it every block.
const TAKES_OVER: f32 = 1.25;
/// How many can listen to what is put out at once ([`MixerHandle::tap`]).
const MOST_TAPS: usize = 4;

/// What the mixer works with that is made elsewhere. What it replaces goes
/// back the same way, to be freed there.
enum Part {
    Desk(Box<Desk>),
    Stand(Box<Stand>),
    Tap(SpscProducer<[f32; 2]>),
}

/// What plays, on its way to the mixer, and back when it has ended.
// A voice is moved by value into the mixer's own list: boxed, it would be
// freed on the audio thread.
#[allow(clippy::large_enum_variant)]
enum Item {
    Voice(Voice),
    /// With its voices on the way there, and after the last of them on the
    /// way back.
    Feed(Feed),
}

impl Item {
    fn voices(&self) -> &[Voice] {
        match self {
            Item::Voice(voice) => std::slice::from_ref(voice),
            Item::Feed(feed) => &feed.voices,
        }
    }
}

/// The game's end of the parts' queues.
struct Parts {
    new: SpscProducer<Part>,
    replaced: SpscConsumer<Part>,
    /// The last ones made while there was no room: nothing mixes.
    desk: Option<Part>,
    stand: Option<Part>,
}

impl Parts {
    /// More than are ever changed in a block.
    const MOST: usize = 8;

    fn sweep(&mut self) {
        while self.replaced.pop().is_some() {}
        for part in [self.desk.take(), self.stand.take()].into_iter().flatten() {
            self.set(part);
        }
    }

    fn set(&mut self, part: Part) {
        match self.new.push(part) {
            Err(desk @ Part::Desk(_)) => self.desk = Some(desk),
            Err(stand @ Part::Stand(_)) => self.stand = Some(stand),
            Err(Part::Tap(_)) | Ok(()) => {}
        }
    }
}

struct Shared {
    held: AtomicBool,
    most_heard: AtomicUsize,
    /// Voices that are on their way to the mixer.
    coming: AtomicUsize,
    /// Grows as a [`Batch`] begins and as it ends: odd while one is sent.
    batches: AtomicUsize,
    playing: AtomicUsize,
    mixed: AtomicUsize,
    /// Share of a block's time its mixing took, as `f32` bits.
    load: AtomicU32,
    room: RoomControl,
}

/// What the mixer is doing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MixerStats {
    /// Sounds playing, heard or not.
    pub playing: usize,
    /// Sounds mixed in the last block.
    pub mixed: usize,
    /// Share of the time a block lasts that mixing it took, lately.
    pub load: f32,
    /// The loudest sample put out so far.
    pub peak: f32,
    /// Every sound is silent where it is ([`MixerHandle::hold`]).
    pub held: bool,
}

/// Where the game reaches the mixer from, on any thread but the mixer's.
#[derive(Clone)]
pub struct MixerHandle {
    /// The locks are between the game's threads; the mixer takes none.
    new: Arc<Mutex<SpscProducer<Item>>>,
    ended: Arc<Mutex<SpscConsumer<Item>>>,
    parts: Arc<Mutex<Parts>>,
    shared: Arc<Shared>,
    meter: Arc<OutputMeter>,
    most_playing: usize,
}

impl MixerHandle {
    /// Start `voice`. One too many (see [`Mixer::new`]) ends at once, and
    /// `false` is returned.
    pub fn play(&self, voice: Voice) -> bool {
        self.batch().play(voice)
    }

    /// Start all the voices of `feed` in the same block, or none of them, as
    /// [`play`](Self::play) does.
    pub fn play_feed(&self, feed: Feed) -> bool {
        self.batch().play_feed(feed)
    }

    /// Start several sounds on the same sample: the mixer takes what is
    /// played through the batch once that is dropped. Until then it takes
    /// nothing else either, and no other thread can play a sound.
    pub fn batch(&self) -> Batch<'_> {
        self.sweep();
        let new = self.new.lock().unwrap_or_else(PoisonError::into_inner);
        self.shared.batches.fetch_add(1, Ordering::SeqCst);
        Batch { handle: self, new }
    }

    /// Free the sounds that have ended, and what the mixer no longer uses.
    pub fn sweep(&self) {
        self.parts().sweep();
        let mut ended = self.ended.lock().unwrap_or_else(PoisonError::into_inner);
        while ended.pop().is_some() {}
    }

    fn parts(&self) -> MutexGuard<'_, Parts> {
        self.parts.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Play through `desk` from the next block on.
    pub fn set_desk(&self, desk: Desk) {
        let mut parts = self.parts();
        parts.sweep();
        parts.set(Part::Desk(Box::new(desk)));
    }

    /// Mix for `stage` from now on. What plays fades out and in again, in two
    /// hundredths of a second.
    pub fn set_stage(&self, stage: Stage) {
        let stand = Box::new(Stand::new(stage));
        let mut parts = self.parts();
        parts.sweep();
        parts.set(Part::Stand(stand));
    }

    /// The left and right samples put out from now on, for a meter, or to take
    /// them out of what a microphone hears: up to `frames` of them wait to be
    /// taken, and what finds no room is lost. There are four at once; one more
    /// ends the first. `None` while nothing mixes.
    pub fn tap(&self, frames: usize) -> Option<SpscConsumer<[f32; 2]>> {
        let (tap, tapped) = spsc_channel(frames);
        let mut parts = self.parts();
        parts.sweep();
        parts.new.push(Part::Tap(tap)).is_ok().then_some(tapped)
    }

    /// While held every sound is silent and keeps its place.
    pub fn hold(&self, held: bool) {
        self.shared.held.store(held, Ordering::Relaxed);
    }

    pub fn is_held(&self) -> bool {
        self.shared.held.load(Ordering::Relaxed)
    }

    /// How long sound stays in the room the listener is in: seconds until it
    /// is 60 dB down, for low, middle and high pitches. How much of each
    /// sound fills it is the sound's ([`Air::room`](crate::Air::room)).
    pub fn set_room(&self, decay: [f32; 3]) {
        self.shared.room.set_decay(decay);
    }

    /// Mix at most this many sounds at once.
    pub fn set_most_heard(&self, count: usize) {
        self.shared.most_heard.store(count, Ordering::Relaxed);
    }

    pub fn stats(&self) -> MixerStats {
        MixerStats {
            playing: self.shared.playing.load(Ordering::Relaxed),
            mixed: self.shared.mixed.load(Ordering::Relaxed),
            load: f32::from_bits(self.shared.load.load(Ordering::Relaxed)),
            peak: self.meter.peak(),
            held: self.is_held(),
        }
    }
}

/// Sounds that start together ([`MixerHandle::batch`]).
pub struct Batch<'a> {
    handle: &'a MixerHandle,
    new: MutexGuard<'a, SpscProducer<Item>>,
}

impl Batch<'_> {
    /// As [`MixerHandle::play`].
    pub fn play(&mut self, voice: Voice) -> bool {
        self.send(Item::Voice(voice))
    }

    /// As [`MixerHandle::play_feed`].
    pub fn play_feed(&mut self, feed: Feed) -> bool {
        self.send(Item::Feed(feed))
    }

    fn send(&mut self, item: Item) -> bool {
        let shared = &self.handle.shared;
        let count = item.voices().len();
        // In this order: what arrives in between then counts twice, not
        // never.
        let coming = shared.coming.load(Ordering::Acquire);
        let playing = coming + shared.playing.load(Ordering::Acquire);
        let refused = if playing + count <= self.handle.most_playing {
            shared.coming.fetch_add(count, Ordering::Relaxed);
            self.new.push(item).err()
        } else {
            Some(item)
        };
        for voice in refused.iter().flat_map(Item::voices) {
            voice.control.finish();
        }
        refused.is_none()
    }
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        self.handle.shared.batches.fetch_add(1, Ordering::SeqCst);
    }
}

/// See the module.
pub struct Mixer {
    new: SpscConsumer<Item>,
    ended: SpscProducer<Item>,
    parts: SpscConsumer<Part>,
    replaced: SpscProducer<Part>,
    desk: Box<Desk>,
    taps: [Option<SpscProducer<[f32; 2]>>; MOST_TAPS],
    shared: Arc<Shared>,
    voices: Vec<Voice>,
    /// By the place their voices' taps know them by.
    feeds: Vec<Option<Feed>>,
    /// Audible sounds as (rank, index), to choose from.
    ranks: Vec<(f32, u32)>,
    mix: Wave,
    stand: Box<Stand>,
    /// The one that is to take its place, once nothing is heard.
    next: Option<Box<Stand>>,
    /// How loud all is: it is faded out for that.
    open: f32,
    room: Box<Room>,
    walls: Box<Walls>,
    scratch: Box<Scratch>,
    limiter: OutputSafety,
}

impl Mixer {
    /// A mixer that can hold `most_playing` sounds, heard or not, with a desk
    /// of one bus that changes nothing. All its memory is made here.
    pub fn new(most_playing: usize) -> (Self, MixerHandle) {
        let (new, incoming) = spsc_channel(most_playing);
        // Every voice, and a feed for each.
        let (outgoing, ended) = spsc_channel(2 * most_playing);
        let (new_parts, parts) = spsc_channel(Parts::MOST);
        let (replaced, replaced_parts) = spsc_channel(2 * Parts::MOST);
        let shared = Arc::new(Shared {
            held: AtomicBool::new(false),
            most_heard: AtomicUsize::new(usize::MAX),
            coming: AtomicUsize::new(0),
            batches: AtomicUsize::new(0),
            playing: AtomicUsize::new(0),
            mixed: AtomicUsize::new(0),
            load: AtomicU32::new(0),
            room: RoomControl::default(),
        });
        let limiter = OutputSafety::new(
            RATE as f32,
            OutputSafetyConfig {
                lookahead_ms: 1.0,
                ..OutputSafetyConfig::default()
            },
        );
        let handle = MixerHandle {
            new: Arc::new(Mutex::new(new)),
            ended: Arc::new(Mutex::new(ended)),
            parts: Arc::new(Mutex::new(Parts {
                new: new_parts,
                replaced: replaced_parts,
                desk: None,
                stand: None,
            })),
            shared: Arc::clone(&shared),
            meter: Arc::clone(limiter.meter()),
            most_playing,
        };
        let mixer = Self {
            new: incoming,
            ended: outgoing,
            parts,
            replaced,
            desk: Box::new(Desk::new(Vec::new(), Vec::new(), Vec::new())),
            taps: std::array::from_fn(|_| None),
            shared,
            voices: Vec::with_capacity(most_playing),
            feeds: Vec::with_capacity(most_playing),
            ranks: Vec::with_capacity(most_playing),
            mix: Wave::new(),
            stand: Box::new(Stand::new(Stage::default())),
            next: None,
            open: 1.0,
            room: Box::new(Room::new()),
            walls: Box::new(Walls::new()),
            scratch: Box::default(),
            limiter,
        };
        (mixer, handle)
    }

    /// Mix the next [`BLOCK`] frames: those of the left and the right, which
    /// are the two in front with [`Surround`](crate::stage::Surround).
    pub fn block(&mut self) -> [&[f32]; 2] {
        let began = Instant::now();
        self.play(true);
        self.limiter.process(&mut self.stand.out);
        for tap in self.taps.iter_mut().flatten() {
            let [left, right] = self.stand.folded();
            for (left, right) in left.into_iter().zip(right) {
                let _ = tap.push([left, right]);
            }
        }
        let load = began.elapsed().as_secs_f32() * RATE as f32 / BLOCK as f32;
        let before = f32::from_bits(self.shared.load.load(Ordering::Relaxed));
        // A second's memory or so: the figure is for people.
        let load = before + (load - before) * 0.02;
        self.shared.load.store(load.to_bits(), Ordering::Relaxed);
        [0, 1].map(|channel| self.stand.out.channel(channel))
    }

    /// What the speaker `at` plays of the last [`block`](Self::block), in the
    /// order of [`Surround`](crate::stage::Surround) or of the
    /// [`CustomLayout`](crate::stage::CustomLayout). `None` past the last one
    /// of the stage.
    pub fn speaker(&self, at: usize) -> Option<&[f32]> {
        let out = &self.stand.out;
        (at < usize::from(out.channels())).then(|| out.channel(at as u16))
    }

    /// How many frames (at [`RATE`]) what [`block`](Self::block) gives lags
    /// behind what was mixed: the output limiter looks that far ahead.
    pub fn latency_frames(&self) -> usize {
        self.limiter.latency_samples()
    }

    /// Let the time of one block pass with nothing heard: there is no device.
    pub fn pass(&mut self) {
        self.play(false);
    }

    /// Take the parts that were sent.
    fn refit(&mut self) {
        while self.replaced.len() < self.replaced.capacity()
            && let Some(part) = self.parts.pop()
        {
            let before = match part {
                Part::Desk(mut desk) => {
                    desk.follow(&mut self.desk);
                    Some(Part::Desk(std::mem::replace(&mut self.desk, desk)))
                }
                Part::Stand(stand) => self.next.replace(stand).map(Part::Stand),
                Part::Tap(tap) => {
                    let is_free = |tap: &Option<SpscProducer<_>>| {
                        tap.as_ref().is_none_or(SpscProducer::is_abandoned)
                    };
                    let free = self.taps.iter().position(is_free).unwrap_or(0);
                    self.taps[free].replace(tap).map(Part::Tap)
                }
            };
            if let Some(before) = before {
                // There is room: it was looked for.
                let _ = self.replaced.push(before);
            }
        }
    }

    /// Take the stand that waits, once nothing is heard any more.
    fn change_stand(&mut self) {
        if self.open <= 0.0
            && self.replaced.len() < self.replaced.capacity()
            && let Some(next) = self.next.take()
        {
            let before = std::mem::replace(&mut self.stand, next);
            let _ = self.replaced.push(Part::Stand(before));
            for voice in &mut self.voices {
                voice.stand_on(&self.stand);
            }
            self.walls.stand_on(&self.stand);
        }
    }

    /// Fade out while a stand waits, and in again after it was taken.
    fn fade(&mut self) {
        let from = self.open;
        let to = if self.next.is_some() { 0.0 } else { 1.0 };
        self.open = approach(from, to, per_block(0.0));
        if (from, self.open) != (1.0, 1.0) {
            for channel in 0..self.stand.out.channels() {
                ramp(self.stand.out.channel_mut(channel), from, self.open);
            }
        }
    }

    /// The next block of every sound into `mix`.
    fn play(&mut self, heard: bool) {
        self.refit();
        self.change_stand();
        self.desk.begin(self.shared.held.load(Ordering::Relaxed));
        self.take_new();
        self.choose(if heard {
            self.shared.most_heard.load(Ordering::Relaxed)
        } else {
            0
        });
        self.play_feeds();
        let mut mixed = 0;
        let mut at = 0;
        while at < self.voices.len() {
            let voice = &mut self.voices[at];
            let place = self.desk.place(voice.bus);
            if !self.desk.goes(place) {
                at += 1;
                continue;
            }
            let bus = self.desk.level_at(place);
            let feed = voice.tap().map(|tap| tap.feed);
            let shared = feed.and_then(|at| self.feeds[at].as_ref());
            let step = self.desk.feed(place, |wave| {
                let around = Around {
                    room: &mut self.room,
                    bus,
                    walls: &mut self.walls,
                };
                let step = voice.play(wave, around, &self.stand, shared, &mut self.scratch);
                (step, step != Step::Unheard)
            });
            match step {
                Step::Mixed => mixed += 1,
                Step::Unheard => {}
                Step::Ended => {
                    // With no room to send it back, it ends again next block.
                    let ended = Item::Voice(self.voices.swap_remove(at));
                    if let Err(Item::Voice(voice)) = self.ended.push(ended) {
                        self.voices.push(voice);
                        let last = self.voices.len() - 1;
                        self.voices.swap(at, last);
                    } else {
                        if let Some(feed) = feed.and_then(|at| self.feeds[at].as_mut()) {
                            feed.left -= 1;
                        }
                        continue;
                    }
                }
            }
            at += 1;
        }
        self.walls.play(&mut self.desk, &self.stand);
        self.desk.feed(0, |wave| {
            let rings = self.room.play(&self.shared.room, &self.stand, wave);
            ((), rings)
        });
        self.mix.clear();
        self.desk.mix(&mut self.mix, self.stand.loudness());
        self.stand.play(&mut self.mix);
        self.fade();
        self.shared.mixed.store(mixed, Ordering::Relaxed);
        self.shared
            .playing
            .store(self.voices.len(), Ordering::Release);
    }

    /// How many items were sent, of whole batches only.
    fn sent(&self) -> usize {
        let before = self.shared.batches.load(Ordering::SeqCst);
        let sent = self.new.len();
        // With the same batches after as before, those that `sent` has any
        // items of had ended.
        let is_whole =
            before.is_multiple_of(2) && self.shared.batches.load(Ordering::SeqCst) == before;
        if is_whole { sent } else { 0 }
    }

    /// Take what was started, once the feeds whose voices have all ended have
    /// made way. There is room: the handle counts.
    fn take_new(&mut self) {
        for place in &mut self.feeds {
            if let Some(feed) = place.take_if(|feed| feed.left == 0)
                && let Err(Item::Feed(feed)) = self.ended.push(Item::Feed(feed))
            {
                *place = Some(feed);
            }
        }
        while self.feeds.pop_if(|last| last.is_none()).is_some() {}
        let before = self.voices.len();
        for _ in 0..self.sent() {
            let Some(item) = self.new.pop() else { break };
            match item {
                Item::Voice(voice) => {
                    voice.control.keep_pace();
                    self.voices.push(voice);
                }
                Item::Feed(mut feed) => {
                    let free = self.feeds.iter().position(Option::is_none);
                    let place = free.unwrap_or(self.feeds.len());
                    for mut voice in feed.voices.drain(..) {
                        if let Some(tap) = voice.tap() {
                            tap.feed = place;
                        }
                        voice.control.keep_pace();
                        self.voices.push(voice);
                    }
                    if place == self.feeds.len() {
                        self.feeds.push(Some(feed));
                    } else {
                        self.feeds[place] = Some(feed);
                    }
                }
            }
        }
        let count = self.voices.len() - before;
        if count > 0 {
            let shared = &self.shared;
            shared.playing.store(self.voices.len(), Ordering::Release);
            shared.coming.fetch_sub(count, Ordering::Release);
        }
    }

    /// The next block of every feed, as its voices want it, once it is known
    /// which of them are heard.
    fn play_feeds(&mut self) {
        if self.feeds.is_empty() {
            return;
        }
        for voice in &mut self.voices {
            let (is_heard, was_heard) = (voice.heard, voice.was_heard());
            let place = self.desk.place(voice.bus);
            let (channel, pitch) = (voice.control.channel(), voice.control.pace());
            if let Some(tap) = voice.tap()
                && let Some(feed) = &mut self.feeds[tap.feed]
                && self.desk.goes(place)
            {
                feed.wanted.goes = true;
                feed.wanted.pitch = pitch;
                feed.wanted.was_heard |= was_heard;
                if is_heard || was_heard {
                    feed.wanted.channels |= tap.choose(feed, channel);
                }
            }
        }
        for feed in self.feeds.iter_mut().flatten() {
            feed.play(&mut self.scratch.samples);
        }
    }

    /// Mark the `most` loudest audible sounds as heard, of those that begin or
    /// go on in this block.
    fn choose(&mut self, most: usize) {
        self.ranks.clear();
        for feed in self.feeds.iter_mut().flatten() {
            feed.look_ahead();
        }
        for (index, voice) in self.voices.iter_mut().enumerate() {
            let feed = voice.tap().map(|tap| tap.feed);
            let is_due = voice.look_ahead(feed.and_then(|at| self.feeds[at].as_ref()));
            let place = self.desk.place(voice.bus);
            let rank = voice.control.score() * self.desk.heard_at(place);
            if voice.follow_bus() && rank > INAUDIBLE && self.desk.goes(place) && is_due {
                let rank = if voice.heard { rank * TAKES_OVER } else { rank };
                self.ranks.push((rank, index as u32));
            }
            voice.heard = false;
        }
        if self.ranks.len() > most {
            if most > 0 {
                self.ranks
                    .select_nth_unstable_by(most - 1, |a, b| b.0.total_cmp(&a.0));
            }
            self.ranks.truncate(most);
        }
        for (_, index) in &self.ranks {
            self.voices[*index as usize].heard = true;
        }
    }
}
