//! Downloads a model and prints its folder:
//!
//! ```sh
//! cargo run --release --example fetch -- Qwen/Qwen3-0.6B
//! ```

use std::{env, sync::Mutex, time::Instant};

use hf::Progress;

fn main() -> hf::Result<()> {
    let name: hf::Name = env::args().nth(1).unwrap_or_default().parse()?;
    // At most two lines per second
    let last = Mutex::new(None::<Instant>);
    let folder = hf::options()
        .progress(move |progress| {
            let mut last = last.lock().unwrap();
            let is_new = last.is_none_or(|last| last.elapsed().as_millis() > 500);
            if is_new || !matches!(progress, Progress::Bytes { .. }) {
                *last = Some(Instant::now());
                eprintln!("{progress}");
            }
        })
        .fetch(name)?;
    println!("{}", folder.display());
    Ok(())
}
