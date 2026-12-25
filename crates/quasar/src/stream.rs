//! A long sound on its way from the thread that decodes it to the mixer, in
//! pieces a few hundredths of a second long.
//!
//! [`stream`] makes the two ends. The mixer's [`StreamReader`] never waits,
//! allocates or frees: pieces come through a wait-free queue and go back
//! through another to be filled again. The [`StreamFeeder`] belongs to a
//! thread that may block on a disk; it keeps the queue full.
//!
//! A sound nobody hears is not decoded: the reader suspends the stream, the
//! feeder closes the file, and when the sound is heard again the feeder
//! starts from where the sound has got to.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use quasar_core::spsc::{SpscConsumer, SpscProducer, spsc_channel};

use crate::SoundReader;
use crate::decode::Playback;
use crate::reel::READ;

/// Frames of a piece. Two always cover what a block reads.
const PIECE: usize = 2048;
/// Pieces decoded ahead: a third of a second at a sound's own speed.
const AHEAD: usize = 8;
/// Pieces the mixer reads from at once.
const OPEN: usize = 3;
const _: () = assert!(READ <= PIECE);

/// Frames of a sound at one place in it.
struct Piece {
    /// Which run of pieces it belongs to; a seek starts a new one.
    run: u32,
    start: u64,
    frames: usize,
    /// One row per channel.
    samples: Vec<[f32; PIECE]>,
}

impl Piece {
    fn new(channels: usize) -> Self {
        Self {
            run: 0,
            start: 0,
            frames: 0,
            samples: vec![[0.0; PIECE]; channels],
        }
    }

    fn end(&self) -> u64 {
        self.start + self.frames as u64
    }
}

/// Not known yet, for a length.
const UNKNOWN: u64 = u64::MAX;

struct Shared {
    /// Frames of the sound (a loop's, once round).
    length: AtomicU64,
    /// 0 until the file has been opened.
    channels: AtomicU32,
    /// Where the current run starts.
    from: AtomicU64,
    /// The current run; odd while the sound is not heard.
    run: AtomicU32,
    /// The mixer let go of the sound.
    closed: AtomicBool,
}

/// The two ends of a sound decoded while it plays. `open` opens the file; it
/// runs on the feeder's thread, again each time the sound is heard again.
pub fn stream(
    looping: bool,
    open: impl Fn() -> Result<SoundReader, String> + Send + 'static,
) -> (StreamReader, StreamFeeder) {
    let shared = Arc::new(Shared {
        length: AtomicU64::new(UNKNOWN),
        channels: AtomicU32::new(0),
        from: AtomicU64::new(0),
        run: AtomicU32::new(0),
        closed: AtomicBool::new(false),
    });
    let (filled, pieces) = spsc_channel(AHEAD);
    // Room for every piece, so giving one back never fails.
    let (used, spare) = spsc_channel(AHEAD + OPEN + 1);
    let reader = StreamReader {
        shared: Arc::clone(&shared),
        pieces,
        used,
        open: Default::default(),
    };
    let feeder = StreamFeeder {
        shared,
        filled,
        spare,
        made: 0,
        source: Box::new(open),
        looping,
        playback: None,
        run: 0,
        next: 0,
        ended: false,
    };
    (reader, feeder)
}

/// The mixer's end.
pub struct StreamReader {
    shared: Arc<Shared>,
    pieces: SpscConsumer<Piece>,
    used: SpscProducer<Piece>,
    /// The pieces being read, in order from the front.
    open: [Option<Piece>; OPEN],
}

impl StreamReader {
    /// Frames of the sound, once its file is open.
    pub(crate) fn length(&self) -> Option<u64> {
        let length = self.shared.length.load(Ordering::Acquire);
        (length != UNKNOWN).then_some(length)
    }

    /// 0 while the file has yet to be opened.
    pub(crate) fn channels(&self) -> usize {
        self.shared.channels.load(Ordering::Acquire) as usize
    }

    fn suspended(&self) -> bool {
        self.shared.run.load(Ordering::Relaxed) % 2 == 1
    }

    /// Nobody hears the sound: stop decoding it.
    pub(crate) fn suspend(&mut self) {
        if self.suspended() {
            return;
        }
        self.shared.run.fetch_add(1, Ordering::Release);
        for place in 0..OPEN {
            self.give_back(place);
        }
        while let Some(piece) = self.pieces.pop() {
            self.open[0] = Some(piece);
            self.give_back(0);
        }
    }

    fn give_back(&mut self, place: usize) {
        if let Some(piece) = self.open[place].take()
            // The queue has room for every piece there is.
            && let Err(piece) = self.used.push(piece)
        {
            self.open[place] = Some(piece);
        }
    }

    /// Whether the `count` frames from `start` are here for [`copy`](Self::copy)
    /// to read. `false` when some are not decoded yet.
    pub(crate) fn reach(&mut self, start: i64, count: usize) -> bool {
        let from = start.max(0) as u64;
        if self.suspended() {
            self.shared.from.store(from, Ordering::Relaxed);
            self.shared.run.fetch_add(1, Ordering::Release);
        }
        let run = self.shared.run.load(Ordering::Relaxed);
        let to = (start + count as i64).max(0) as u64;
        // Take pieces until the block is covered, passing over old ones.
        loop {
            while self.open[0].as_ref().is_some_and(|p| p.end() <= from) {
                self.give_back(0);
                self.open.rotate_left(1);
            }
            let covered = self
                .open
                .iter()
                .flatten()
                .last()
                .is_some_and(|piece| piece.end() >= to || piece.frames < PIECE);
            let Some(place) = self.open.iter().position(Option::is_none) else {
                break;
            };
            if covered {
                break;
            }
            let Some(piece) = self.pieces.pop() else {
                return false;
            };
            let old = piece.run != run;
            self.open[place] = Some(piece);
            if old {
                self.give_back(place);
            }
        }
        // Unless it is from further on: the sound has yet to get there.
        self.open[0].as_ref().is_none_or(|p| p.start <= from)
    }

    /// Whether the frames up to `to` are here or waiting to be taken, after
    /// those that were [reached](Self::reach) last.
    pub(crate) fn holds(&self, to: u64) -> bool {
        let last = self.open.iter().flatten().last();
        last.is_some_and(|piece| piece.end() >= to || piece.frames < PIECE)
            || !self.pieces.is_empty()
    }

    /// Copy one channel's frames from `start` into `out`; those before the
    /// sound and after its end are silence.
    pub(crate) fn copy(&self, channel: usize, start: i64, out: &mut [f32]) {
        let (from, to) = (
            start.max(0) as u64,
            (start + out.len() as i64).max(0) as u64,
        );
        out.fill(0.0);
        for piece in self.open.iter().flatten() {
            let (first, last) = (piece.start.max(from), piece.end().min(to));
            if let Some(samples) = piece.samples.get(channel)
                && first < last
            {
                let source = (first - piece.start) as usize..(last - piece.start) as usize;
                let out = &mut out[(first as i64 - start) as usize..(last as i64 - start) as usize];
                out.copy_from_slice(&samples[source]);
            }
        }
    }
}

impl Drop for StreamReader {
    fn drop(&mut self) {
        self.shared.closed.store(true, Ordering::Release);
    }
}

/// What [`StreamFeeder::feed`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamStep {
    /// Decoded a piece; there may be room for another.
    Fed,
    /// Nothing to do until the mixer has played some.
    Full,
    /// The sound is over: drop the feeder.
    Closed,
}

/// The decoding thread's end.
pub struct StreamFeeder {
    shared: Arc<Shared>,
    filled: SpscProducer<Piece>,
    spare: SpscConsumer<Piece>,
    /// Pieces made so far; more than the queue and the mixer hold is never
    /// needed.
    made: usize,
    source: Box<dyn Fn() -> Result<SoundReader, String> + Send>,
    looping: bool,
    playback: Option<Playback>,
    run: u32,
    /// The frame the next piece starts at.
    next: u64,
    ended: bool,
}

impl StreamFeeder {
    /// Decode one piece if there is room for it. An error ends the sound.
    pub fn feed(&mut self) -> Result<StreamStep, String> {
        if self.shared.closed.load(Ordering::Acquire) {
            return Ok(StreamStep::Closed);
        }
        let step = self.step();
        if step.is_err() {
            // The voice ends where its sound does.
            self.shared.length.store(0, Ordering::Release);
        }
        step
    }

    fn step(&mut self) -> Result<StreamStep, String> {
        let run = self.shared.run.load(Ordering::Acquire);
        if self.shared.length.load(Ordering::Relaxed) == UNKNOWN && self.playback.is_none() {
            self.open()?;
        }
        if run != self.run {
            self.run = run;
            self.ended = false;
            self.next = self.shared.from.load(Ordering::Relaxed);
            if run % 2 == 1 {
                self.playback = None;
            } else {
                let from = self.next;
                self.open()?.seek(from)?;
            }
        }
        if run % 2 == 1 {
            // An unheard sound holds no memory either.
            while self.spare.pop().is_some() {
                self.made -= 1;
            }
            return Ok(StreamStep::Full);
        }
        if self.ended || self.filled.len() >= self.filled.capacity() {
            return Ok(StreamStep::Full);
        }
        let Some(playback) = self.playback.as_mut() else {
            return Ok(StreamStep::Full);
        };
        let channels = playback.channels();
        let mut piece = match self.spare.pop() {
            Some(piece) if piece.samples.len() == channels => piece,
            // The file is another one by now.
            Some(_) => Piece::new(channels),
            None if self.made <= AHEAD + OPEN => {
                self.made += 1;
                Piece::new(channels)
            }
            None => return Ok(StreamStep::Full),
        };
        let mut out: Vec<&mut [f32]> = piece.samples.iter_mut().map(|s| &mut s[..]).collect();
        piece.frames = playback.fill(&mut out);
        piece.start = self.next;
        piece.run = run;
        self.next += piece.frames as u64;
        if piece.frames < PIECE {
            self.ended = true;
            // The end is where the frames ran out, whatever the file said.
            self.shared.length.store(self.next, Ordering::Release);
        }
        // There is room: only this end fills the queue.
        let _ = self.filled.push(piece);
        Ok(StreamStep::Fed)
    }

    fn open(&mut self) -> Result<&mut Playback, String> {
        let reader = (self.source)()?;
        let info = reader.info();
        self.shared
            .channels
            .store(info.channels.max(1) as u32, Ordering::Release);
        if let Some(frames) = info.frames {
            self.shared.length.store(frames.max(1), Ordering::Release);
        }
        Ok(self.playback.insert(Playback::new(reader, self.looping)))
    }
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;
    use std::sync::atomic::AtomicUsize;

    use super::*;
    use crate::decode::tests::wav;

    /// A sound whose every frame says where it is.
    fn ramp(frames: usize) -> Vec<f32> {
        (0..frames).map(|i| i as f32 / 32768.0).collect()
    }

    fn pair(frames: usize, looping: bool) -> (StreamReader, StreamFeeder, Arc<AtomicUsize>) {
        let file = wav(48_000, 1, &ramp(frames));
        let opened = Arc::new(AtomicUsize::new(0));
        let count = Arc::clone(&opened);
        let (reader, feeder) = stream(looping, move || {
            count.fetch_add(1, Ordering::Relaxed);
            SoundReader::open(Cursor::new(file.clone()), Some("wav"))
        });
        (reader, feeder, opened)
    }

    fn fill(feeder: &mut StreamFeeder) {
        while feeder.feed().unwrap() == StreamStep::Fed {}
    }

    /// The frame numbers read from `start`.
    fn read(reader: &mut StreamReader, start: i64, count: usize) -> Option<Vec<i64>> {
        reader.reach(start, count).then(|| {
            let mut out = vec![0.0; count];
            reader.copy(0, start, &mut out);
            out.iter().map(|s| (s * 32768.0).round() as i64).collect()
        })
    }

    #[test]
    fn a_stream_gives_every_frame_in_order_and_silence_after_the_last() {
        let (mut reader, mut feeder, opened) = pair(30_000, false);
        assert!(read(&mut reader, -1, 260).is_none(), "nothing decoded yet");
        let mut start = -1i64;
        while start < 30_000 {
            fill(&mut feeder);
            let want: Vec<i64> = (start..start + 260)
                .map(|f| if (0..30_000).contains(&f) { f } else { 0 })
                .collect();
            assert_eq!(read(&mut reader, start, 260).unwrap(), want, "{start}");
            start += 256;
        }
        assert_eq!(reader.length(), Some(30_000));
        assert_eq!(opened.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn a_loop_runs_on_past_its_end() {
        let (mut reader, mut feeder, _) = pair(1000, true);
        let mut start = 0i64;
        while start < 20_000 {
            fill(&mut feeder);
            let want: Vec<i64> = (start..start + 260).map(|f| f % 1000).collect();
            assert_eq!(read(&mut reader, start, 260).unwrap(), want, "{start}");
            start += 256;
        }
    }

    #[test]
    fn an_unheard_stream_decodes_nothing_and_comes_back_where_it_would_be() {
        let (mut reader, mut feeder, opened) = pair(30_000, true);
        fill(&mut feeder);
        assert!(read(&mut reader, 0, 260).is_some());
        reader.suspend();
        assert_eq!(feeder.feed(), Ok(StreamStep::Full));
        assert!(feeder.playback.is_none(), "the file stays open");
        assert_eq!(feeder.made, 0, "its pieces stay");
        // Heard again two turns and a bit later; the old pieces are passed by.
        let mut at = 65_000;
        assert!(read(&mut reader, at, 260).is_none());
        fill(&mut feeder);
        at += 256;
        assert_eq!(read(&mut reader, at, 260).unwrap()[0], at % 30_000);
        assert_eq!(opened.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn a_stream_makes_no_more_pieces_than_it_needs() {
        let (mut reader, mut feeder, _) = pair(1000, true);
        for block in 0..2000 {
            fill(&mut feeder);
            assert!(read(&mut reader, block * 256, 260).is_some());
        }
        assert!(feeder.made <= AHEAD + OPEN + 1, "{}", feeder.made);
        drop(reader);
        assert_eq!(feeder.feed(), Ok(StreamStep::Closed));
    }

    #[test]
    fn a_file_that_cannot_be_opened_ends_the_sound() {
        let (reader, mut feeder) = stream(true, || Err("gone".to_owned()));
        assert!(feeder.feed().is_err());
        assert_eq!(reader.length(), Some(0));
    }
}
