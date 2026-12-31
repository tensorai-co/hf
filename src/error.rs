use std::{fmt, io, path::PathBuf};

use crate::Name;

/// The result of most functions here.
pub type Result<T> = std::result::Result<T, Error>;

/// What can go wrong.
#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    /// The text is not the name of a model.
    Name(String),
    /// There is no such model or version, or it is private.
    NotFound(Name),
    /// The model has to be unlocked on its page first, or the token has no
    /// access.
    Access(Name),
    /// Files are missing, and the network is turned off.
    Offline {
        /// The model
        name: Name,
        /// Some of the missing files
        missing: Vec<String>,
    },
    /// The model does not have its weights as safetensors, or some are missing.
    Files {
        /// The model
        name: Name,
        /// The missing files
        missing: Vec<String>,
    },
    /// The home folder is not known, so the place of the cache isn't either.
    NoHome,
    /// A folder or file cannot be used.
    Io {
        /// Where it is
        path: PathBuf,
        /// What happened
        source: io::Error,
    },
    /// Hugging Face cannot be reached, or does not take more requests now.
    Unreachable(Box<dyn std::error::Error + Send + Sync>),
    /// [`stop_when`](crate::Options::stop_when) ended the download.
    Stopped,
    /// Something else went wrong during the download.
    Unexpected(Box<dyn std::error::Error + Send + Sync>),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Name(message) => f.write_str(message),
            Self::NotFound(name) => {
                write!(f, "{name} does not exist, or is private")
            }
            Self::Access(name) => {
                let page = name.page();
                write!(
                    f,
                    "{name} needs permission: ask for it on {page}, then set HF_TOKEN"
                )
            }
            Self::Offline { name, missing } => {
                let missing = missing.join(", ");
                write!(
                    f,
                    "{name} is not in the cache, and the network is off: {missing} is missing"
                )
            }
            Self::Files { name, missing } => {
                write!(f, "{name} has no {}", missing.join(", "))
            }
            Self::NoHome => {
                f.write_str("there is no home folder: set HF_HOME to a folder for the models")
            }
            Self::Io { path, source } => write!(f, "{}: {source}", path.display()),
            Self::Unreachable(source) => write!(f, "Hugging Face cannot be reached: {source}"),
            Self::Stopped => f.write_str("the download was stopped"),
            Self::Unexpected(source) => write!(f, "the download failed: {source}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } => Some(source),
            Self::Unreachable(source) | Self::Unexpected(source) => Some(source.as_ref()),
            _ => None,
        }
    }
}

/// For functions that take a name in any form.
impl From<std::convert::Infallible> for Error {
    fn from(never: std::convert::Infallible) -> Self {
        match never {}
    }
}
