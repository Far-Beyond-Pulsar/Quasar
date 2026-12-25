//! What a network does to packets, and what is heard of it.

mod common;

use common::{Chance, FRAME_MS, MS, deepest_hole, loudness, packets, play, vowel};
use quasar_audio::{Live, RATE};
use quasar_voice::{FRAME, MOST_BYTES, Opens, Talker, hearing};

/// How much later `heard` is than `said`, in ms, by where they are most alike
/// around `at`.
fn delay(said: &[f32], heard: &[f32], at: usize) -> usize {
    let piece = &said[at..at + 200 * MS];
    let alike = |late: &usize| {
        let other = &heard[at + late..at + late + piece.len()];
        let both: f32 = piece.iter().zip(other).map(|(a, b)| a * b).sum();
        both / loudness(other).max(1.0e-6)
    };
    let best = (0..300 * MS)
        .step_by(12)
        .max_by(|a, b| alike(a).total_cmp(&alike(b)));
    best.unwrap_or(0) / MS
}

#[test]
fn over_an_even_network_speech_is_heard_soon_and_as_it_was() {
    let said = vowel(6_000);
    let heard = play(packets(&said, Opens::Always), 5_900, |_, _, _| {});
    // 20 to fill a packet, 7 in Opus, 5 to wait and up to 15 more before it
    // is worth a change.
    let late = delay(&said, &heard, 5_000 * MS);
    assert!((30..=50).contains(&late), "{late} ms");
    let (from, to) = (1_000 * MS, 5_800 * MS);
    let louder = loudness(&heard[from..to]) / loudness(&said[from..to]);
    assert!((0.8..1.1).contains(&louder), "{louder}");
    assert!(deepest_hole(&heard[from..to]) > 0.7);
}

#[test]
fn an_uneven_network_makes_it_wait_longer_and_leaves_no_holes() {
    let said = vowel(8_000);
    let mut chance = Chance(7);
    let mut sent = packets(&said, Opens::Always);
    for (at, _) in &mut sent {
        *at += (chance.next() * 60.0) as usize * MS;
    }
    // Some come twice.
    let again: Vec<_> = sent.iter().step_by(7).cloned().collect();
    sent.extend(again.into_iter().map(|(at, packet)| (at + 30 * MS, packet)));
    let mut waits = 0.0f32;
    let heard = play(sent, 7_800, |_, incoming, _| waits = incoming.wait());
    assert!((0.05..0.09).contains(&waits), "{waits} s");
    let hole = deepest_hole(&heard[1_500 * MS..]);
    assert!(hole > 0.6, "{hole}");
}

#[test]
fn a_tenth_of_the_packets_can_be_lost() {
    let said = vowel(10_000);
    let mut chance = Chance(11);
    let mut sent = packets(&said, Opens::Always);
    sent.retain(|_| chance.next() > 0.1);
    let mut lost = 0.0f32;
    let heard = play(sent, 9_800, |_, incoming, _| {
        lost = lost.max(incoming.lost())
    });
    assert!((0.05..0.3).contains(&lost), "{lost}");
    let heard = &heard[1_500 * MS..];
    let hole = deepest_hole(heard);
    assert!(hole > 0.2, "{hole}");
    // One in a hundred is lost with the one after it, which has its copy.
    let half = 0.5 * loudness(heard);
    let pieces = heard.as_chunks::<{ 15 * MS }>().0.iter();
    let low = pieces.filter(|piece| loudness(*piece) < half).count();
    assert!(low * 40 < heard.len() / (15 * MS), "{low}");
}

#[test]
fn a_network_that_stops_is_silent_and_soon_back_in_time() {
    let said = vowel(8_000);
    let mut sent = packets(&said, Opens::Always);
    // For half a second nothing gets through, and then all of it at once.
    let (stop, go) = (3_000 * MS, 3_500 * MS);
    for (at, _) in &mut sent {
        if (stop..go).contains(at) {
            *at = go;
        }
    }
    let mut talked_in_between = true;
    let heard = play(sent, 7_900, |now, incoming, _| {
        if (3_300 * MS..3_310 * MS).contains(&now) {
            talked_in_between = incoming.is_talking();
        }
    });
    assert!(!talked_in_between);
    assert_eq!(loudness(&heard[3_250 * MS..3_490 * MS]), 0.0);
    // It does not lag behind by what it missed.
    let late = delay(&said, &heard, 5_000 * MS);
    assert!(late <= 130, "{late} ms");
    assert!(deepest_hole(&heard[3_700 * MS..]) > 0.4);
}

#[test]
fn silence_is_silent_and_not_taken_for_a_loss() {
    let mut said = vowel(1_000);
    said.resize(3_000 * MS, 0.0);
    said.extend(vowel(1_000));
    let mut sent = packets(&said, Opens::Always);
    // As a talker does who falls silent: the last packet says so.
    sent.retain(|(at, _)| *at <= 1_000 * MS || *at > 3_000 * MS);
    let last = sent.partition_point(|(at, _)| *at <= 1_000 * MS) - 1;
    sent[last].1[0] |= 1;
    let (mut talks, mut lost) = (Vec::new(), 0.0f32);
    let heard = play(sent, 3_900, |now, incoming, _| {
        if now / (100 * MS) != talks.len().wrapping_sub(1) {
            talks.push(incoming.is_talking());
        }
        lost = lost.max(incoming.lost());
    });
    assert_eq!(lost, 0.0);
    assert!(talks[2..10].iter().all(|talks| *talks), "{talks:?}");
    assert!(talks[12..30].iter().all(|talks| !talks), "{talks:?}");
    assert!(talks[32..].iter().all(|talks| *talks), "{talks:?}");
    assert_eq!(loudness(&heard[1_200 * MS..3_000 * MS]), 0.0);
    assert!(loudness(&heard[3_200 * MS..]) > 0.5 * loudness(&said[..1_000 * MS]));
}

#[test]
fn a_player_who_comes_back_and_one_who_walks_up_are_heard_at_once() {
    let said = vowel(2_000);
    let sent = packets(&said, Opens::Always);
    let (mut incoming, mut heard) = hearing();
    let mut block = [0.0; common::BLOCK];
    let mut go = |numbers: std::ops::Range<usize>, is_heard: bool| {
        let mut loud = 0.0f32;
        let mut now = 0;
        for (at, (_, packet)) in sent[numbers].iter().enumerate() {
            assert!(incoming.push(packet));
            while now < (at + 1) * FRAME_MS * MS {
                if is_heard {
                    heard.fill(&mut block);
                    loud = loud.max(loudness(&block));
                } else {
                    heard.pass(block.len());
                }
                now += block.len();
            }
        }
        (loud, incoming.is_talking())
    };
    // Too far away to be heard, but seen to talk.
    assert_eq!(go(0..50, false), (0.0, true));
    let (near, _) = go(50..60, true);
    assert!(near > 0.5 * loudness(&said), "{near} {}", loudness(&said));
    // The game starts again there, and counts from the start.
    drop(go);
    let old = {
        let mut packet = sent[0].1.clone();
        packet[..4].copy_from_slice(&(100_000u32 << 2).to_le_bytes());
        packet
    };
    assert!(incoming.push(&old));
    heard.fill(&mut block);
    let mut loud = 0.0f32;
    for (_, packet) in &sent[..20] {
        assert!(incoming.push(packet));
        for _ in 0..4 {
            heard.fill(&mut block);
            loud = loud.max(loudness(&block));
        }
    }
    assert!(loud > 0.5 * loudness(&said), "{loud}");
}

/// They plug in a headset after 3 seconds, which takes them another.
#[test]
fn a_player_with_another_microphone_goes_on_talking() {
    let said = vowel(2_000);
    let mut sent = packets(&said, Opens::Always);
    let mut other = Talker::new(RATE);
    other.set_opens(Opens::Always);
    other.set_clean(common::AS_IT_IS);
    other.go_on_at((3_000 / FRAME_MS) as u32);
    for (at, piece) in said.chunks(FRAME).enumerate() {
        other.say(piece, |packet| {
            sent.push((3_000 * MS + (at + 1) * FRAME, packet.to_vec()));
        });
    }
    let heard = play(sent, 4_900, |_, _, _| {});
    let after = &heard[3_100 * MS..4_800 * MS];
    let before = loudness(&heard[500 * MS..1_900 * MS]);
    assert!(loudness(after) > 0.9 * before, "{before}");
    assert!(deepest_hole(after) > 0.5, "{}", deepest_hole(after));
}

#[test]
fn packets_meant_to_do_harm_are_refused_or_heard_as_noise() {
    let real = packets(&vowel(1_000), Opens::Always);
    let mut chance = Chance(3);
    let (mut incoming, mut heard) = hearing();
    let mut block = [0.0; common::BLOCK];
    let (mut taken, mut refused) = (0, 0);
    for round in 0..20_000 {
        let mut packet = if round % 3 == 0 {
            let bytes = (chance.next() * (MOST_BYTES + 20) as f32) as usize;
            (0..bytes).map(|_| (chance.next() * 256.0) as u8).collect()
        } else {
            real[(chance.next() * real.len() as f32) as usize].1.clone()
        };
        for _ in 0..(chance.next() * 6.0) as usize {
            let at = (chance.next() * packet.len() as f32) as usize;
            if let Some(byte) = packet.get_mut(at) {
                *byte = (chance.next() * 256.0) as u8;
            }
        }
        if incoming.push(&packet) {
            taken += 1;
        } else {
            refused += 1;
        }
        heard.fill(&mut block);
        assert!(block.iter().all(|sample| sample.abs() <= 1.0), "{packet:?}");
    }
    assert!(taken > 5_000 && refused > 2_000, "{taken}, {refused}");
}

#[test]
fn a_word_whose_beginning_was_held_back_begins_at_its_beginning() {
    let said = vowel(2_000);
    let mut sent = packets(&said, Opens::Always);
    // As a talker does who notices speech after 60 ms.
    let noticed = sent[3].0;
    for (at, packet) in &mut sent[..3] {
        *at = noticed;
        packet[0] |= 2;
    }
    // The network splits them up.
    sent[3].0 += 10 * MS;
    let mut waits = 0.0f32;
    let heard = play(sent, 1_900, |_, incoming, _| {
        waits = waits.max(incoming.wait())
    });
    assert!(waits <= 0.04, "{waits}");
    let first = heard.iter().position(|sample| sample.abs() > 0.01);
    let first = first.unwrap_or(heard.len()) / MS;
    let own = said
        .iter()
        .position(|sample| sample.abs() > 0.01)
        .unwrap_or(0)
        / MS;
    assert!((70..150).contains(&(first - own)), "{first} ms, {own}");
    let late = delay(&said, &heard, 1_000 * MS);
    // 27 for the packet and Opus, 40 to wait until more is known, and 15.
    assert!(late <= 82, "{late} ms");
}
