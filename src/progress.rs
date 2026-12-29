use std::{fmt, time::Duration};

/// What happens during a download.
///
/// It can be printed as it is:
///
/// ```no_run
/// # fn main() -> hf::Result<()> {
/// hf::options()
///     .progress(|progress| eprintln!("{progress}"))
///     .fetch("Qwen/Qwen3-0.6B")?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Progress {
    /// Weights are being downloaded.
    Bytes {
        /// How many bytes are here
        done: u64,
        /// How many there will be
        total: u64,
    },
    /// Another program downloads the same model. This one waits for it.
    Locked,
    /// There were too many requests. Hugging Face wants a pause of this length.
    Limited(Duration),
    /// Hugging Face cannot be reached. The copy in the cache is used, which may
    /// not be the newest version.
    Unreachable,
}

impl fmt::Display for Progress {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bytes { done, total } => {
                let (unit, size) = match total {
                    0..1_000_000_000 => ("MB", 1e6),
                    _ => ("GB", 1e9),
                };
                let (done, total) = (*done as f64 / size, *total as f64 / size);
                write!(f, "{done:.2} of {total:.2} {unit}")
            }
            Self::Locked => f.write_str("waiting for another download of this model"),
            Self::Limited(pause) => {
                let seconds = pause.as_secs();
                write!(f, "too many requests, waiting for {seconds} s")
            }
            Self::Unreachable => {
                f.write_str("Hugging Face cannot be reached, using the copy in the cache")
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prints_sizes() {
        let text = |done, total| Progress::Bytes { done, total }.to_string();
        assert_eq!(text(0, 4_131_280), "0.00 of 4.13 MB");
        assert_eq!(text(500_000_000, 4_063_000_000), "0.50 of 4.06 GB");
    }
}
