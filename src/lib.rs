#![doc = include_str!("../README.md")]

mod cache;
mod client;
mod error;
mod files;
mod name;
mod options;
mod progress;
mod remove;
mod runner;
mod settings;

use std::path::PathBuf;

pub use error::{Error, Result};
pub use name::Name;
pub use options::{Config, Options, options};
pub use progress::Progress;
pub use remove::Part;

/// The folder of a model, after downloading what is missing.
///
/// If the name has an exact version that is already here, this needs no network.
/// Otherwise it asks Hugging Face for the newest version. If that does not work, it
/// uses the copy in the cache.
///
/// It returns when everything is there, which can take a while. This also works
/// inside of async code, but there it belongs in a blocking task.
pub fn fetch<N>(name: N) -> Result<PathBuf>
where
    N: TryInto<Name>,
    Error: From<N::Error>,
{
    options().fetch(name)
}

/// The folder of a model if it is completely in the cache. This never uses the
/// network.
///
/// Complete means that `config.json` and all weights are there. A branch such as
/// `main` is what it was during the last download.
pub fn cached<N>(name: N) -> Result<Option<PathBuf>>
where
    N: TryInto<Name>,
    Error: From<N::Error>,
{
    options().cached(name)
}

/// Downloads only the small files of a model, such as its `config.json`.
///
/// This tells what a model is before downloading many gigabytes.
pub fn config<N>(name: N) -> Result<Config>
where
    N: TryInto<Name>,
    Error: From<N::Error>,
{
    options().config(name)
}
