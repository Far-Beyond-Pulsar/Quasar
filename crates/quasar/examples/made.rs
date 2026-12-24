//! Writes what is made of each matter to WAV files, to listen to, and says
//! what each took.
//!
//! `cargo run --release -p quasar-audio --example made -- <folder>`

use std::path::Path;
use std::time::Instant;

use quasar_audio::made::{Body, Matter, Step, Strike};
use quasar_audio::{Clip, RATE};

const MATTERS: [(&str, Matter); 18] = [
    ("unknown", Matter::UNKNOWN),
    ("concrete", Matter::CONCRETE),
    ("stone", Matter::STONE),
    ("wood", Matter::WOOD),
    ("metal", Matter::METAL),
    ("glass", Matter::GLASS),
    ("plastic", Matter::PLASTIC),
    ("rubber", Matter::RUBBER),
    ("ice", Matter::ICE),
    ("asphalt", Matter::ASPHALT),
    ("cloth", Matter::CLOTH),
    ("flesh", Matter::FLESH),
    ("earth", Matter::EARTH),
    ("sand", Matter::SAND),
    ("grass", Matter::GRASS),
    ("gravel", Matter::GRAVEL),
    ("mud", Matter::MUD),
    ("snow", Matter::SNOW),
];

fn write(path: &Path, clip: &Clip) -> std::io::Result<f32> {
    let samples = clip.channel(0);
    let bytes: Vec<u8> = samples
        .iter()
        .flat_map(|s| ((s * 32767.0) as i16).to_le_bytes())
        .collect();
    let mut file = Vec::from(*b"RIFF");
    file.extend((36 + bytes.len() as u32).to_le_bytes());
    file.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    file.extend(RATE.to_le_bytes());
    file.extend((2 * RATE).to_le_bytes());
    file.extend(b"\x02\0\x10\0data");
    file.extend((bytes.len() as u32).to_le_bytes());
    file.extend(bytes);
    std::fs::write(path, file)?;
    Ok(samples.iter().fold(0.0f32, |most, s| most.max(s.abs())))
}

fn main() -> std::io::Result<()> {
    let folder = std::env::args().nth(1).unwrap_or_else(|| "made".into());
    let folder = Path::new(&folder);
    std::fs::create_dir_all(folder)?;
    let tell = |name: String, make: &dyn Fn() -> Clip| {
        let began = Instant::now();
        let clip = make();
        let took = began.elapsed().as_secs_f32() * 1000.0;
        let peak = write(&folder.join(format!("{name}.wav")), &clip)?;
        let seconds = clip.frames() as f32 / RATE as f32;
        println!("{name:24} {seconds:5.2} s  peak {peak:4.2}  made in {took:5.2} ms");
        std::io::Result::Ok(())
    };
    for (name, matter) in MATTERS {
        // A box of half a metre with walls of 2 cm, or as thick as it can be.
        let kilograms = matter.density * 1.5 * matter.built.min(0.02);
        let body = Body {
            matter,
            size: [0.6, 0.5, 0.5],
            kilograms,
            held: false,
        };
        for speed in [1.0, 5.0] {
            let bodies = [body, Body::ground(Matter::CONCRETE)];
            let strike = Strike {
                bodies,
                speed,
                seed: 1,
            };
            tell(format!("box-{name}-{speed}"), &|| strike.sound())?;
        }
        for (way, force) in [("walk", 0.5), ("run", 1.0)] {
            let step = Step {
                ground: matter,
                force,
                seed: 1,
            };
            tell(format!("step-{name}-{way}"), &|| step.sound())?;
        }
    }
    Ok(())
}
