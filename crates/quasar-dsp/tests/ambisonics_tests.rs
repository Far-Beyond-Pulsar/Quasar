//! Higher-order ambisonics (`quasar_dsp::ambisonics`).

use quasar_dsp::ambisonics::{
    channels, encode, encode_direction, AmbisonicDecoder, AmbisonicRotator, MAX_CHANNELS,
};

fn dir(az: f32, el: f32) -> [f32; 3] {
    let (az, el) = (az.to_radians(), el.to_radians());
    [az.sin() * el.cos(), el.sin(), -az.cos() * el.cos()]
}

/// Directions spread over the sphere.
fn directions() -> Vec<[f32; 3]> {
    let mut all = Vec::new();
    for el in [-70.0, -40.0, -13.0, 0.0, 22.0, 51.0, 80.0] {
        for step in 0..19 {
            all.push(dir(step as f32 * 360.0 / 19.0 + 3.0, el));
        }
    }
    all
}

/// The 12 corners of an icosahedron, one straight up and one straight down.
fn icosahedron() -> Vec<[f32; 3]> {
    let up = 0.5_f32.atan().to_degrees();
    let mut speakers = vec![dir(0.0, 90.0), dir(0.0, -90.0)];
    for i in 0..5 {
        speakers.push(dir(72.0 * i as f32, up));
        speakers.push(dir(72.0 * i as f32 + 36.0, -up));
    }
    speakers
}

#[test]
fn first_order_is_ambix() {
    let mut out = [0.0; 4];
    // W, Y (left), Z (up), X (front).
    for (to, want) in [
        (dir(0.0, 0.0), [1.0, 0.0, 0.0, 1.0]),
        (dir(-90.0, 0.0), [1.0, 1.0, 0.0, 0.0]),
        (dir(0.0, 90.0), [1.0, 0.0, 1.0, 0.0]),
    ] {
        encode_direction(1, to, &mut out);
        for (got, want) in out.iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{out:?}");
        }
    }
    encode(1, 90.0_f32.to_radians(), 0.0, &mut out);
    assert!((out[1] + 1.0).abs() < 1e-6, "right is minus Y: {out:?}");
}

#[test]
fn every_order_has_the_power_of_sn3d() {
    // The squares of one degree sum to 1 from every direction.
    let mut out = [0.0; MAX_CHANNELS];
    for to in directions() {
        encode_direction(7, to, &mut out);
        for l in 0..=7 {
            let power: f32 = out[l * l..channels(l)].iter().map(|v| v * v).sum();
            assert!((power - 1.0).abs() < 1e-4, "degree {l}: {power}");
        }
    }
}

#[test]
fn encode_and_decode_keep_the_direction() {
    let speakers = icosahedron();
    // Order, the most the energy vector may miss by in degrees, its least length.
    let mut before = 0.0;
    for (order, miss, least) in [(1, 2.0, 0.53), (2, 2.0, 0.71), (3, 6.0, 0.75)] {
        let decoder = AmbisonicDecoder::new(order, &speakers, &[]);
        let mut field = vec![0.0; channels(order)];
        let mut gains = vec![0.0; speakers.len()];
        let mut mean = 0.0;
        for to in directions() {
            encode_direction(order, to, &mut field);
            decoder.gains(&field, &mut gains);
            let power: f32 = gains.iter().map(|g| g * g).sum();
            assert!((power - 1.0).abs() < 0.08, "order {order}: power {power}");
            let vector: [f32; 3] = std::array::from_fn(|i| {
                let sum: f32 = gains.iter().zip(&speakers).map(|(g, s)| g * g * s[i]).sum();
                sum / power
            });
            let long = vector.iter().map(|v| v * v).sum::<f32>().sqrt();
            assert!(long > least, "order {order}: {long} towards {to:?}");
            let along: f32 = vector.iter().zip(to).map(|(v, t)| v * t).sum::<f32>() / long;
            let off = along.clamp(-1.0, 1.0).acos().to_degrees();
            assert!(off < miss, "order {order}: {off} degrees off at {to:?}");
            mean += long / directions().len() as f32;
        }
        assert!(mean > before, "a higher order is sharper");
        before = mean;
    }
}

#[test]
fn a_block_is_decoded_as_its_gains_say() {
    let speakers = icosahedron();
    let decoder = AmbisonicDecoder::new(2, &speakers, &[]);
    let mut field = [0.0; 9];
    encode_direction(2, dir(40.0, 10.0), &mut field);
    let blocks: Vec<Vec<f32>> = field.iter().map(|g| vec![*g; 16]).collect();
    let input: Vec<&[f32]> = blocks.iter().map(Vec::as_slice).collect();
    let mut out = vec![vec![7.0; 16]; speakers.len()];
    let mut output: Vec<&mut [f32]> = out.iter_mut().map(Vec::as_mut_slice).collect();
    decoder.decode(&input, &mut output);
    let mut gains = [0.0; 12];
    decoder.gains(&field, &mut gains);
    for (out, gain) in out.iter().zip(gains) {
        assert!(out.iter().all(|v| (v - gain).abs() < 1e-5));
    }
}

/// Yaw about the up axis, then pitch about the right one.
fn turn(yaw: f32, pitch: f32) -> [[f32; 3]; 3] {
    let ((sy, cy), (sp, cp)) = (yaw.to_radians().sin_cos(), pitch.to_radians().sin_cos());
    [
        [cy, 0.0, -sy],
        [-sp * sy, cp, -sp * cy],
        [cp * sy, sp, cp * cy],
    ]
}

#[test]
fn rotating_is_encoding_the_rotated_direction_and_keeps_energy() {
    let matrix = turn(73.0, -31.0);
    for order in 1..=3 {
        let mut rotator = AmbisonicRotator::new(order);
        rotator.set_rotation(matrix);
        for to in directions() {
            let moved = matrix.map(|row| row[0] * to[0] + row[1] * to[1] + row[2] * to[2]);
            let mut field = vec![0.0; channels(order)];
            let mut want = field.clone();
            encode_direction(order, to, &mut field);
            encode_direction(order, moved, &mut want);
            rotator.rotate(&mut field);
            for (got, want) in field.iter().zip(&want) {
                assert!((got - want).abs() < 1e-4, "order {order}: {got} {want}");
            }
        }
        // A field that is not one source.
        let mut field: Vec<f32> = (0..channels(order))
            .map(|i| (i as f32 * 1.7).sin())
            .collect();
        let before: f32 = field.iter().map(|v| v * v).sum();
        rotator.rotate(&mut field);
        let after: f32 = field.iter().map(|v| v * v).sum();
        assert!((after / before - 1.0).abs() < 1e-4, "{before} {after}");
    }
}

#[test]
fn a_block_ends_at_the_new_rotation() {
    let mut rotator = AmbisonicRotator::new(1);
    let mut field = [0.0; 4];
    encode_direction(1, dir(0.0, 0.0), &mut field);
    let mut blocks: Vec<Vec<f32>> = field.iter().map(|g| vec![*g; 8]).collect();
    // A quarter turn: ahead goes to the right.
    rotator.set_rotation(turn(90.0, 0.0));
    let mut block: Vec<&mut [f32]> = blocks.iter_mut().map(Vec::as_mut_slice).collect();
    rotator.process(&mut block);
    let last: Vec<f32> = blocks.iter().map(|channel| channel[7]).collect();
    for (got, want) in last.iter().zip([1.0, -1.0, 0.0, 0.0]) {
        assert!((got - want).abs() < 1e-5, "{last:?}");
    }
    // Half way through it was half way there.
    assert!((blocks[1][3] + 0.5).abs() < 1e-5 && (blocks[3][3] - 0.5).abs() < 1e-5);
}
