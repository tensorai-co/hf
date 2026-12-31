use std::{
    panic::resume_unwind,
    sync::Arc,
    thread,
    time::{Duration, Instant},
};

use tokio::runtime::{Builder, Runtime};

use crate::{Error, Result};

/// Says whether to stop.
pub(crate) type Check = Arc<dyn Fn() -> bool + Send + Sync>;

/// How often to ask whether to stop
const ASK: Duration = Duration::from_millis(100);
/// How long the last write to the disk can take
const END: Duration = Duration::from_secs(5);

/// Runs downloads so that they can be stopped.
///
/// `hf-hub` cannot stop them by itself. But everything it starts is on this runtime, also the
/// transfer of large files, and ends with it.
pub(crate) struct Runner {
    runtime: Option<Runtime>,
    stop: Option<Check>,
}

impl Runner {
    pub fn new(stop: Option<Check>) -> Result<Self> {
        // The transfer of large files needs more than one thread, or it would start its own.
        let runtime = Builder::new_multi_thread()
            .thread_name("hf-download")
            .enable_all()
            .build();
        Ok(Self {
            runtime: Some(runtime.map_err(|error| Error::Unexpected(error.into()))?),
            stop,
        })
    }

    fn check(&self) -> Result<()> {
        match &self.stop {
            Some(stop) if stop() => Err(Error::Stopped),
            _ => Ok(()),
        }
    }

    /// Waits for the result, or until it has to stop.
    pub fn run<T: Send>(&self, task: impl Future<Output = T> + Send) -> Result<T> {
        self.check()?;
        let Some(runtime) = &self.runtime else {
            return Err(Error::Stopped);
        };
        let watched = async {
            let mut task = std::pin::pin!(task);
            loop {
                if let Ok(result) = tokio::time::timeout(ASK, &mut task).await {
                    return Ok(result);
                }
                self.check()?;
            }
        };
        // Whoever calls this may be on another runtime, where nothing can wait.
        thread::scope(|scope| {
            let result = scope.spawn(|| runtime.block_on(watched)).join();
            result.unwrap_or_else(|panic| resume_unwind(panic))
        })
    }

    pub fn sleep(&self, time: Duration) -> Result<()> {
        let end = Instant::now() + time;
        loop {
            self.check()?;
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(());
            }
            thread::sleep(left.min(ASK));
        }
    }
}

impl Drop for Runner {
    fn drop(&mut self) {
        if let Some(runtime) = self.runtime.take() {
            // This would also not work on another runtime.
            let _ = thread::spawn(move || runtime.shutdown_timeout(END)).join();
        }
    }
}
