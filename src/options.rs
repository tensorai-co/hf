use std::{
    fmt,
    path::{Path, PathBuf},
    sync::Arc,
};

use crate::{
    Error, Name, Progress, Result,
    cache::{self, Found},
    client::{Client, Report},
    files::{self, Names},
    remove::{self, Part},
    runner::Check,
    settings::Settings,
};

/// The small files of a model.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Config {
    /// The model with its exact version. [`fetch`](crate::fetch) with this name
    /// gets the weights that belong to these files.
    pub name: Name,
    /// Where the files are
    pub folder: PathBuf,
}

/// Settings for a download. They come before those from the environment.
#[derive(Clone, Default)]
#[must_use]
pub struct Options {
    cache: Option<PathBuf>,
    token: Option<String>,
    endpoint: Option<String>,
    offline: Option<bool>,
    report: Option<Report>,
    stop: Option<Check>,
}

/// Starts with the usual settings.
pub fn options() -> Options {
    Options::default()
}

impl Options {
    /// The folder of the cache. The default is the one that all tools for Hugging
    /// Face share.
    pub fn cache(mut self, folder: impl Into<PathBuf>) -> Self {
        self.cache = Some(folder.into());
        self
    }

    /// An access token, for models that need permission.
    pub fn token(mut self, token: impl Into<String>) -> Self {
        self.token = Some(token.into());
        self
    }

    /// Another server that works like Hugging Face, such as a mirror.
    pub fn endpoint(mut self, address: impl Into<String>) -> Self {
        self.endpoint = Some(address.into());
        self
    }

    /// Whether to leave the network alone, and use only the cache.
    pub fn offline(mut self, offline: bool) -> Self {
        self.offline = Some(offline);
        self
    }

    /// Calls a function while something happens, from another thread.
    pub fn progress(mut self, report: impl Fn(Progress) + Send + Sync + 'static) -> Self {
        self.report = Some(Arc::new(report));
        self
    }

    /// Asks this function during a download whether to stop, about ten times in a second.
    /// If it says yes, the result is [`Error::Stopped`].
    ///
    /// What is finished stays in the cache. [`remove`](Self::remove) deletes it.
    pub fn stop_when(mut self, stop: impl Fn() -> bool + Send + Sync + 'static) -> Self {
        self.stop = Some(Arc::new(stop));
        self
    }

    /// See [`fetch`](crate::fetch).
    pub fn fetch<N>(&self, name: N) -> Result<PathBuf>
    where
        N: TryInto<Name>,
        Error: From<N::Error>,
    {
        let name = name.try_into()?;
        let run = self.with_env();
        let cache = run.place()?;
        let found = cache::find(cache, &name)?;
        if let Some(found) = &found
            && found.is_complete()
            && (run.is_offline() || (name.is_exact() && found.tokenizer))
        {
            return Ok(found.folder.clone());
        }
        if run.is_offline() {
            return Err(offline(name, found));
        }
        let usable = found.as_ref().is_some_and(Found::is_complete);
        match run.download(cache, &name, usable) {
            Err(Error::Unreachable(_)) if usable => {
                run.tell(Progress::Unreachable);
                Ok(found.map(|found| found.folder).unwrap_or_default())
            }
            result => result,
        }
    }

    /// See [`cached`](crate::cached).
    pub fn cached<N>(&self, name: N) -> Result<Option<PathBuf>>
    where
        N: TryInto<Name>,
        Error: From<N::Error>,
    {
        let name = name.try_into()?;
        let found = cache::find(self.with_env().place()?, &name)?;
        Ok(found.filter(Found::is_complete).map(|found| found.folder))
    }

    /// The path of one GGUF file, after downloading it if needed. If the weights are in
    /// several files, such as `model-00001-of-00003.gguf`, this gets all of them.
    ///
    /// Everything else, such as the tokenizer, comes from [`config`](Self::config).
    pub fn file<N>(&self, name: N, file: &str) -> Result<PathBuf>
    where
        N: TryInto<Name>,
        Error: From<N::Error>,
    {
        let mut paths = self.files(name, &[file])?;
        Ok(paths.swap_remove(0))
    }

    /// The same for several GGUF files that belong together. The [progress](Self::progress) is
    /// that of all of them.
    pub fn files<N>(&self, name: N, files: &[&str]) -> Result<Vec<PathBuf>>
    where
        N: TryInto<Name>,
        Error: From<N::Error>,
    {
        let name = name.try_into()?;
        let parts: Result<Vec<_>> = files.iter().map(|file| gguf(file)).collect();
        let parts = parts?.concat();
        let run = self.with_env();
        let cache = run.place()?;
        let place = || {
            let (folder, missing) = cache::files(cache, &name, &parts)?;
            let paths: Vec<_> = files.iter().map(|file| folder.join(file)).collect();
            Ok::<_, Error>((paths, missing))
        };
        let (paths, missing) = place()?;
        let is_here = missing.is_empty();
        if is_here && (name.is_exact() || run.is_offline()) {
            return Ok(paths);
        }
        if run.is_offline() {
            return Err(Error::Offline { name, missing });
        }
        // Files of a branch can be there and old.
        let wanted = if name.is_exact() { &missing } else { &parts };
        let client = run.client(cache, &name, is_here)?;
        match client.large(name.version().unwrap_or("main"), wanted) {
            Err(Error::Unreachable(_)) if is_here => run.tell(Progress::Unreachable),
            result => result?,
        }
        match place()? {
            (paths, missing) if missing.is_empty() => Ok(paths),
            (_, missing) => Err(Error::Files { name, missing }),
        }
    }

    /// The path of a GGUF file if it is in the cache with all of its parts. This never
    /// uses the network.
    pub fn cached_file<N>(&self, name: N, file: &str) -> Result<Option<PathBuf>>
    where
        N: TryInto<Name>,
        Error: From<N::Error>,
    {
        let (name, files) = (name.try_into()?, gguf(file)?);
        let (folder, missing) = cache::files(self.with_env().place()?, &name, &files)?;
        Ok(missing.is_empty().then(|| folder.join(file)))
    }

    /// Deletes a model from the cache, or a part of it, and returns how many bytes that gives
    /// back. If nothing is there, these are 0.
    ///
    /// The files of other versions stay, and so does what another program downloads now.
    /// The version has to be exact, or a branch that was downloaded.
    pub fn remove<N>(&self, name: N, part: Part<'_>) -> Result<u64>
    where
        N: TryInto<Name>,
        Error: From<N::Error>,
    {
        remove::remove(self.with_env().place()?, &name.try_into()?, part)
    }

    /// How many bytes of a model, or of a part of it, are in the cache. Files that are not
    /// complete don't count.
    pub fn size<N>(&self, name: N, part: Part<'_>) -> Result<u64>
    where
        N: TryInto<Name>,
        Error: From<N::Error>,
    {
        remove::size(self.with_env().place()?, &name.try_into()?, part)
    }

    /// The folder of the cache, which may not exist yet.
    pub fn folder(&self) -> Result<PathBuf> {
        self.with_env().place().map(Path::to_owned)
    }

    /// See [`config`](crate::config).
    pub fn config<N>(&self, name: N) -> Result<Config>
    where
        N: TryInto<Name>,
        Error: From<N::Error>,
    {
        let name = name.try_into()?;
        let run = self.with_env();
        let cache = run.place()?;
        let found = cache::find(cache, &name)?.filter(Found::has_config);
        let here = |found: Found| {
            Ok(Config {
                name: name.at(&found.version)?,
                folder: found.folder,
            })
        };
        match found {
            Some(found) if name.is_exact() || run.is_offline() => here(found),
            None if run.is_offline() => Err(offline(name, None)),
            found => {
                let client = run.client(cache, &name, found.is_some())?;
                match (run.small(&client, &name), found) {
                    (Err(Error::Unreachable(_)), Some(found)) => {
                        run.tell(Progress::Unreachable);
                        here(found)
                    }
                    (result, _) => result,
                }
            }
        }
    }

    /// Adds the settings from the environment.
    fn with_env(&self) -> Self {
        let env = Settings::from_env();
        Self {
            cache: self.cache.clone().or(env.cache),
            token: self.token.clone().or(env.token),
            endpoint: self.endpoint.clone().or(env.endpoint),
            offline: self.offline.or(Some(env.offline)),
            report: self.report.clone(),
            stop: self.stop.clone(),
        }
    }

    fn place(&self) -> Result<&Path> {
        self.cache.as_deref().ok_or(Error::NoHome)
    }

    fn is_offline(&self) -> bool {
        self.offline.unwrap_or(false)
    }

    fn tell(&self, progress: Progress) {
        if let Some(report) = &self.report {
            report(progress);
        }
    }

    fn client(&self, cache: &Path, name: &Name, can_fail: bool) -> Result<Client> {
        let (token, endpoint) = (self.token.clone(), self.endpoint.clone());
        let report = self.report.clone();
        let stop = self.stop.clone();
        Client::new(name, cache, token, endpoint, report, stop, can_fail)
    }

    /// Gets the small files. This decides on the version.
    fn small(&self, client: &Client, name: &Name) -> Result<Config> {
        let folder = client.small()?;
        let version = folder.file_name().and_then(|name| name.to_str());
        let config = Config {
            name: name.at(version.unwrap_or_default())?,
            folder,
        };
        if config
            .folder
            .join(Names::of(&config.folder).config)
            .exists()
        {
            return Ok(config);
        }
        Err(Error::Files {
            name: config.name,
            missing: vec![files::USUAL.config.into()],
        })
    }

    fn download(&self, cache: &Path, name: &Name, can_fail: bool) -> Result<PathBuf> {
        let client = self.client(cache, name, can_fail)?;
        let config = self.small(&client, name)?;
        let missing = || match cache::find(cache, &config.name)? {
            Some(found) => Ok::<_, Error>(found.missing),
            None => Ok(vec![files::USUAL.config.into()]),
        };
        let wanted = missing()?;
        if wanted.is_empty() {
            return Ok(config.folder);
        }
        client.large(config.name.version().unwrap_or_default(), &wanted)?;
        let missing = missing()?;
        if !missing.is_empty() {
            let name = config.name;
            return Err(Error::Files { name, missing });
        }
        Ok(config.folder)
    }
}

pub(crate) fn gguf(file: &str) -> Result<Vec<String>> {
    let wrong = || Error::Name(format!("`{file}` is not the name of a GGUF file"));
    files::gguf(file).ok_or_else(wrong)
}

fn offline(name: Name, found: Option<Found>) -> Error {
    let missing = match found {
        Some(found) => found.missing,
        None => vec![files::USUAL.config.into()],
    };
    Error::Offline { name, missing }
}

/// Without the token.
impl fmt::Debug for Options {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Options")
            .field("cache", &self.cache)
            .field("token", &self.token.as_ref().map(|_| "(hidden)"))
            .field("endpoint", &self.endpoint)
            .field("offline", &self.offline)
            .finish_non_exhaustive()
    }
}
