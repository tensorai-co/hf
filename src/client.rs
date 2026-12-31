//! The only part that uses `hf-hub`.

use std::{
    collections::HashMap,
    fs::{File, TryLockError},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::Duration,
};

use futures_util::TryStreamExt;
use hf_hub::{
    HFClientBuilder, HFError, HFResult,
    progress::{DownloadEvent, ProgressEvent, ProgressHandler},
    repository::{HFRepository, RepoTreeEntry, RepoTypeModel},
};

use crate::{
    Error, Name, Progress, Result, files,
    runner::{Check, Runner},
};

pub(crate) type Report = Arc<dyn Fn(Progress) + Send + Sync>;

/// How often to wait after too many requests, if nothing is in the cache
const PAUSES: usize = 3;
/// If Hugging Face does not say how long
const PAUSE: Duration = Duration::from_secs(60);
/// How often to look whether another program is done
const LOOK: Duration = Duration::from_millis(200);

pub(crate) struct Client {
    model: HFRepository<RepoTypeModel>,
    runner: Runner,
    name: Name,
    report: Option<Report>,
    pauses: usize,
}

impl Client {
    /// If it can fail, it does not wait for long.
    pub fn new(
        name: &Name,
        cache: &Path,
        token: Option<String>,
        endpoint: Option<String>,
        report: Option<Report>,
        stop: Option<Check>,
        can_fail: bool,
    ) -> Result<Self> {
        let mut client = HFClientBuilder::new()
            .cache_dir(cache)
            .user_agent(concat!("tensorai-hf/", env!("CARGO_PKG_VERSION")));
        if let Some(token) = token {
            client = client.token(token);
        }
        if let Some(endpoint) = endpoint {
            client = client.endpoint(endpoint);
        }
        let client = client.build().map_err(|error| fail(name, error))?;
        Ok(Self {
            model: client.model(name.publisher(), name.model()),
            runner: Runner::new(stop)?,
            name: name.clone(),
            report,
            pauses: if can_fail { 0 } else { PAUSES },
        })
    }

    /// Downloads the small files, and returns their folder. Its name is the commit.
    pub fn small(&self) -> Result<PathBuf> {
        let version = self.name.version().unwrap_or("main");
        let small: Vec<_> = files::SMALL.iter().map(|&files| files.into()).collect();
        self.patiently(|| {
            let download = self.model.snapshot_download().revision(version);
            download
                .allow_patterns(small.clone())
                .ignore_patterns(vec![files::FOLDERS.into()])
                .send()
        })
    }

    /// Downloads these files of a commit.
    ///
    /// They come one after the other, so what is finished stays finished if the
    /// download stops. `hf-hub` would keep several files only when all are done.
    pub fn large(&self, version: &str, wanted: &[String]) -> Result<()> {
        let sizes = self.sizes(version)?;
        let size = |file: &String| sizes.get(file).copied();
        let missing = wanted.iter().filter(|file| !sizes.contains_key(*file));
        let missing: Vec<_> = missing.cloned().collect();
        if !missing.is_empty() {
            let name = self.name.clone();
            return Err(Error::Files { name, missing });
        }

        let total = wanted.iter().filter_map(size).sum();
        let mut before = 0;
        for file in wanted {
            let size = size(file).unwrap_or(0);
            let counter = self.report.clone().map(|report| {
                Arc::new(Counter {
                    report,
                    before,
                    size,
                    total,
                    done: AtomicU64::new(0),
                })
            });
            self.patiently(|| {
                let download = self.model.download_file().filename(file).revision(version);
                let counter = counter.clone();
                async move {
                    match counter {
                        Some(counter) => download.progress(counter).send().await,
                        None => download.send().await,
                    }
                }
            })?;
            before += size;
        }
        Ok(())
    }

    /// All files of a commit.
    fn sizes(&self, version: &str) -> Result<HashMap<String, u64>> {
        let entries: Vec<_> = self.patiently(|| async {
            let list = self.model.list_tree().revision(version);
            list.recursive(true).send()?.try_collect().await
        })?;
        let files = entries.into_iter().filter_map(|entry| match entry {
            RepoTreeEntry::File { path, size, .. } => Some((path, size)),
            _ => None,
        });
        Ok(files.collect())
    }

    /// Waits for other programs and for Hugging Face when needed.
    fn patiently<T: Send, F>(&self, mut start: impl FnMut() -> F) -> Result<T>
    where
        F: Future<Output = HFResult<T>> + Send,
    {
        let report = |progress| {
            if let Some(report) = &self.report {
                report(progress);
            }
        };
        let mut pauses = 0;
        loop {
            let error = match self.runner.run(start())? {
                Ok(result) => return Ok(result),
                Err(error) => error,
            };
            if let HFError::CacheLockTimeout { path } = error {
                report(Progress::Locked);
                // Returns when the other program is done, or is not there anymore.
                self.wait_for(&path)?;
            } else if let Some(pause) = pause(&error)
                && pauses < self.pauses
            {
                report(Progress::Limited(pause));
                self.runner.sleep(pause)?;
                pauses += 1;
            } else {
                return Err(fail(&self.name, error));
            }
        }
    }

    /// Waits until nobody has locked this file.
    fn wait_for(&self, path: &Path) -> Result<()> {
        let fail = |source| Error::Io {
            path: path.to_owned(),
            source,
        };
        let file = File::open(path).map_err(fail)?;
        loop {
            match file.try_lock_shared() {
                Ok(()) => return Ok(()),
                Err(TryLockError::WouldBlock) => self.runner.sleep(LOOK)?,
                Err(TryLockError::Error(source)) => return Err(fail(source)),
            }
        }
    }
}

/// The number of an error from the server, and its name if there is one.
fn status(error: &HFError) -> Option<(u16, Option<&str>)> {
    let context = match error {
        HFError::Http { context }
        | HFError::AuthRequired { context }
        | HFError::Forbidden { context }
        | HFError::RateLimited { context, .. } => context,
        HFError::RepoNotFound { .. } | HFError::RevisionNotFound { .. } => {
            return Some((404, None));
        }
        _ => return None,
    };
    Some((context.status.as_u16(), context.error_code.as_deref()))
}

fn pause(error: &HFError) -> Option<Duration> {
    match error {
        HFError::RateLimited { retry_after, .. } => Some(retry_after.unwrap_or(PAUSE)),
        _ => (status(error)?.0 == 429).then_some(PAUSE),
    }
}

fn fail(name: &Name, error: HFError) -> Error {
    let name = name.clone();
    match status(&error) {
        Some((_, Some("GatedRepo")) | (403, _)) => return Error::Access(name),
        // Hugging Face does not say which one it is.
        Some((401 | 404, _)) => return Error::NotFound(name),
        Some((429 | 500.., _)) => return Error::Unreachable(error.into()),
        _ => {}
    }
    match error {
        HFError::Request { .. } => Error::Unreachable(error.into()),
        error => Error::Unexpected(error.into()),
    }
}

/// Turns the progress of one file into that of all files.
struct Counter {
    report: Report,
    /// The bytes of the files before this one
    before: u64,
    size: u64,
    total: u64,
    /// The bytes of this file
    done: AtomicU64,
}

impl ProgressHandler for Counter {
    fn on_progress(&self, event: &ProgressEvent) {
        let ProgressEvent::Download(event) = event else {
            return;
        };
        let done = match event {
            DownloadEvent::Start { .. } => 0,
            DownloadEvent::Progress { files } => {
                let files = files.iter().map(|file| file.bytes_completed);
                files.max().unwrap_or(0)
            }
            DownloadEvent::AggregateProgress {
                bytes_completed, ..
            } => *bytes_completed,
            DownloadEvent::Complete => self.size,
        };
        // It never goes back, not even when a part has to be repeated.
        let done = done.min(self.size);
        let done = self.done.fetch_max(done, Ordering::Relaxed).max(done);
        (self.report)(Progress::Bytes {
            done: self.before + done,
            total: self.total,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[test]
    fn progress_never_goes_back() {
        let seen = Arc::new(Mutex::new(Vec::new()));
        let sink = seen.clone();
        let counter = Counter {
            report: Arc::new(move |progress| sink.lock().unwrap().push(progress)),
            before: 100,
            size: 50,
            total: 200,
            done: AtomicU64::new(0),
        };
        for bytes_completed in [20, 10, 60] {
            counter.on_progress(&ProgressEvent::Download(DownloadEvent::AggregateProgress {
                bytes_completed,
                total_bytes: 50,
                bytes_per_sec: None,
            }));
        }
        let expected = [120, 120, 150].map(|done| Progress::Bytes { done, total: 200 });
        assert_eq!(*seen.lock().unwrap(), expected);
    }
}
