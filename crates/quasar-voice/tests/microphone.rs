//! What is sent of what a microphone hears.

mod common;

use common::{Chance, MS, loudness, play, speech, vowel};
use quasar_audio::RATE;
use quasar_voice::{Clean, FRAME, Opens, Talker};

/// Give `sound` to a talker with what it is to clean, 10 ms at a time, and
/// how loud it is after each.
fn say(talker: &mut Talker, sound: &[f32], mut each: impl FnMut(&Talker, usize)) -> usize {
    let mut sent = 0;
    for piece in sound.chunks(FRAME / 2) {
        let mut now = 0;
        talker.say(piece, |_| now += 1);
        each(talker, now);
        sent += now;
    }
    sent
}

#[test]
fn speech_is_sent_and_noise_and_silence_are_not() {
    let mut talker = Talker::new(RATE);
    assert_eq!(say(&mut talker, &vec![0.0; 1_000 * MS], |_, _| {}), 0);
    let mut chance = Chance(5);
    let fan: Vec<f32> = (0..4_000 * MS)
        .map(|_| 0.02 * (chance.next() - 0.5))
        .collect();
    assert_eq!(say(&mut talker, &fan, |_, _| {}), 0);
    // Somebody types: from three to eleven keys a second.
    let (mut key, mut next) = (0.0f32, 0);
    let keys: Vec<f32> = (0..6_000 * MS)
        .map(|at| {
            if at == next {
                key = 0.1 + 0.2 * chance.next();
                next += ((90.0 + 260.0 * chance.next()) * MS as f32) as usize;
            }
            key *= 1.0 - 1.0 / 300.0;
            (key + 2.0e-4) * (chance.next() - 0.5)
        })
        .collect();
    let clicks = say(&mut talker, &keys, |_, _| {});
    // A key now and then sounds like a "t".
    assert!(clicks < 75, "{clicks} of 300 packets");

    let said = speech(3_000);
    let sent = say(&mut talker, &said, |_, _| {});
    assert!(sent > 130, "{sent} of 150 packets");
    // It goes on for less than half a second after.
    let after = say(&mut talker, &vec![0.0; 2_000 * MS], |_, _| {});
    assert!((5..=25).contains(&after), "{after}");
    assert!(!talker.is_talking());
}

#[test]
fn the_beginning_of_a_word_is_sent_though_it_is_noticed_later() {
    let mut talker = Talker::new(RATE);
    say(&mut talker, &vec![0.0; 500 * MS], |_, _| {});
    let mut first = 0;
    say(&mut talker, &speech(1_000), |_, sent| {
        if first == 0 {
            first = sent;
        }
    });
    assert_eq!(first, 4, "three from before and the one it is noticed in");
}

#[test]
fn with_a_key_only_what_is_said_while_it_is_held_is_sent() {
    let mut talker = Talker::new(RATE);
    talker.set_opens(Opens::Never);
    let said = vowel(500);
    assert_eq!(say(&mut talker, &said, |_, _| {}), 0);
    talker.set_opens(Opens::Always);
    // Nothing from before either.
    assert_eq!(say(&mut talker, &said, |_, _| {}), 25);
    talker.set_opens(Opens::Never);
    // The one that says it is over, which fades out.
    assert_eq!(say(&mut talker, &said, |_, _| {}), 1);
}

#[test]
fn the_game_s_own_sound_is_taken_out_of_the_microphone_s() {
    let game = speech(6_000);
    // The room: 30 ms later, from two walls.
    let mut room = vec![0.0; game.len()];
    for (at, out) in room.iter_mut().enumerate().skip(50 * MS) {
        *out = 0.3 * game[at - 30 * MS] + 0.1 * game[at - 41 * MS];
    }
    let hear = |echo: bool| {
        let mut talker = Talker::new(RATE);
        talker.set_clean(Clean {
            echo,
            ..common::AS_IT_IS
        });
        let mut square = 0.0;
        let mut at = 0;
        for (room, game) in room.chunks(FRAME / 2).zip(game.chunks(FRAME / 2)) {
            talker.hear(game);
            talker.say(room, |_| {});
            at += room.len();
            if at > 3_000 * MS {
                square += talker.level().powi(2);
            }
        }
        square
    };
    let left = 10.0 * (hear(true) / hear(false)).log10();
    assert!(left < -25.0, "{left} dB");
}

#[test]
fn a_microphone_of_any_rate_is_heard_at_its_pitch() {
    for rate in [16_000u32, 44_100, 96_000] {
        let mut talker = Talker::new(rate);
        talker.set_opens(Opens::Always);
        talker.set_clean(common::AS_IT_IS);
        let tone: Vec<f32> = (0..2 * rate)
            .map(|at| 0.3 * (at as f32 * 440.0 / rate as f32 * std::f32::consts::TAU).sin())
            .collect();
        let (mut packets, mut at) = (Vec::new(), 0);
        for piece in tone.chunks(rate as usize / 100) {
            at += 10 * MS;
            talker.say(piece, |packet| packets.push((at, packet.to_vec())));
        }
        let heard = play(packets, 1_900, |_, _, _| {});
        let heard = &heard[800 * MS..1_800 * MS];
        let rises = heard.windows(2).filter(|w| w[0] < 0.0 && w[1] >= 0.0);
        let turns = rises.count();
        assert!((437..=443).contains(&turns), "{rate}: {turns} Hz");
        let loud = loudness(heard);
        assert!((0.18..0.24).contains(&loud), "{rate}: {loud}");
    }
}

#[test]
fn what_a_device_gives_at_once_is_all_said() {
    let sound = vowel(1_000);
    for pieces in [240, 960, 5_000, sound.len()] {
        let mut talker = Talker::new(RATE);
        let first = talker.number();
        for piece in sound.chunks(pieces) {
            talker.say(piece, |_| {});
        }
        assert_eq!(talker.number() - first, 50, "{pieces} at once");
    }
}
