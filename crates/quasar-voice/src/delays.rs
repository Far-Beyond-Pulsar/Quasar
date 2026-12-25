//! How long to wait for packets.
//!
//! The first to arrive of the last few seconds set the pace, and how much
//! later than that the others came says how long one has to wait for nearly
//! all. Waiting longer is heard as an answer that comes late, waiting less as
//! holes in the speech.

use crate::FRAME;

/// Samples to a step of the count: 5 ms.
const STEP: usize = FRAME / 4;
const STEPS: usize = 100;
/// The share of packets to wait for. The others are replaced.
const SHARE: f32 = 0.97;
/// How much each packet weighs against those before: one from a second ago
/// counts half.
const WEIGHT: f32 = 1.0 / 70.0;
/// What is waited before anything is known, 40 ms, and how many packets that
/// guess counts for.
const FIRST: usize = 2 * FRAME;
const GUESS: f32 = 4.0;
/// Packets the pace is taken from, in as many parts: 4 seconds of speech. The
/// oldest is let go of as the next is full, so two clocks that differ do not
/// go apart.
const PART: u32 = 50;
const PARTS: usize = 4;
/// Samples from the pace at which it is not the same call any more: the game
/// was paused, or the talker began again.
const ANOTHER: i64 = 50 * FRAME as i64;

pub(crate) struct Delays {
    /// How late packets came, as shares that add up to one.
    late: [f32; STEPS],
    /// The packets those are of, and the guess.
    count: f32,
    /// The least of each part, the one being filled first.
    least: [i64; PARTS],
    filled: u32,
    is_new: bool,
    /// How often one is missing, 0 to 1.
    lost: f32,
}

impl Default for Delays {
    fn default() -> Self {
        let mut late = [0.0; STEPS];
        late[FIRST / STEP - 1] = 1.0;
        Self {
            late,
            count: GUESS,
            least: [i64::MAX; PARTS],
            filled: 0,
            is_new: true,
            lost: 0.0,
        }
    }
}

impl Delays {
    /// Packet `number` came at `now`, in samples played. One the talker
    /// `held` back says nothing about the network.
    pub fn arrived(&mut self, number: u32, now: i64, held: bool) {
        let at = now - start(number);
        let is_another = self.is_new || (at - self.pace()).abs() > ANOTHER;
        if held && !is_another {
            return;
        }
        if is_another {
            self.is_new = false;
            self.least = [i64::MAX; PARTS];
            self.filled = 0;
        }
        if self.filled == PART {
            self.least.rotate_right(1);
            self.least[0] = i64::MAX;
            self.filled = 0;
        }
        self.filled += 1;
        self.least[0] = self.least[0].min(at);
        let step = ((at - self.pace()) as usize / STEP).min(STEPS - 1);
        self.count += 1.0;
        let weight = WEIGHT.max(1.0 / self.count);
        for share in &mut self.late {
            *share *= 1.0 - weight;
        }
        self.late[step] += weight;
    }

    /// A packet was there when it was its turn, or was not.
    pub fn was_there(&mut self, there: bool) {
        self.lost += (if there { 0.0 } else { 1.0 } - self.lost) * WEIGHT;
    }

    /// The share of packets that were not there when it was their turn.
    pub fn lost(&self) -> f32 {
        self.lost
    }

    /// When the first sample of packet 0 would be played with no wait.
    fn pace(&self) -> i64 {
        if self.is_new {
            return 0;
        }
        self.least.iter().copied().min().unwrap_or(0)
    }

    /// Samples to wait.
    pub fn wait(&self) -> i64 {
        let mut left = 1.0 - SHARE;
        let mut step = STEPS;
        while step > 1 && left >= self.late[step - 1] {
            left -= self.late[step - 1];
            step -= 1;
        }
        // The copy of a lost packet is in the next one.
        let copy = if self.lost > 0.01 { FRAME } else { 0 };
        (step * STEP + copy) as i64
    }

    /// How long the sample `at` of the speech has been waited for if it is
    /// played `now`.
    pub fn waited(&self, at: i64, now: i64) -> i64 {
        now - at - self.pace()
    }
}

/// The first sample of packet `number`.
pub(crate) fn start(number: u32) -> i64 {
    i64::from(number) * FRAME as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: i64 = FRAME as i64 / 20;

    #[test]
    fn it_waits_for_what_comes_late_and_no_longer() {
        let mut delays = Delays::default();
        assert_eq!(delays.wait(), 40 * MS);
        // An even network: nothing to wait for.
        for number in 0..400 {
            delays.arrived(number, start(number) + 1000, false);
        }
        assert_eq!(delays.wait(), 5 * MS);
        // One packet in five comes 60 ms late.
        for number in 400..700 {
            let late = if number % 5 == 0 { 60 * MS } else { 0 };
            delays.arrived(number, start(number) + 1000 + late, false);
        }
        assert_eq!(delays.wait(), 65 * MS);
        // And no more.
        for number in 700..1100 {
            delays.arrived(number, start(number) + 1000, false);
        }
        assert_eq!(delays.wait(), 5 * MS);
    }

    #[test]
    fn clocks_that_differ_do_not_add_up() {
        let mut delays = Delays::default();
        // 200 millionths slower than the talker's, for an hour.
        for number in 0..180_000 {
            let now = start(number) as f64 * 1.0002;
            delays.arrived(number, now as i64, false);
        }
        assert_eq!(delays.wait(), 5 * MS);
        let last = start(179_999);
        let waited = delays.waited(last, (last as f64 * 1.0002) as i64);
        assert!((0..=MS).contains(&waited), "{waited}");
    }

    #[test]
    fn a_pause_is_not_taken_for_a_slow_network() {
        let mut delays = Delays::default();
        for number in 0..100 {
            delays.arrived(number, start(number), false);
        }
        // The game stood still for a minute: 3000 packets went by.
        for number in 3100..3200 {
            delays.arrived(number, start(number - 3000), false);
        }
        assert_eq!(delays.wait(), 5 * MS);
        assert_eq!(delays.waited(start(3200), start(200)), 0);
    }
}
