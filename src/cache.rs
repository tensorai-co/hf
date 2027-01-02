use std::{
    fs, io,
    path::{Path, PathBuf},
};

use crate::{
    Error, Name, Result,
    files::{self, Names},
};

/// A version of a model in the cache, which may be incomplete.
pub(crate) struct Found {
    pub folder: PathBuf,
    /// The commit
    pub version: String,
    /// What a model cannot do without
    pub missing: Vec<String>,
    /// Whether there is a file for a tokenizer
    pub tokenizer: bool,
}

impl Found {
    pub fn is_complete(&self) -> bool {
        self.missing.is_empty()
    }

    pub fn has_config(&self) -> bool {
        self.folder.join(Names::of(&self.folder).config).exists()
    }
}

/// Looks for a model. Branches and tags are what they were when they were last
/// downloaded.
///
/// The files in `snapshots` are links to the contents in `blobs`, which appear
/// only when they are whole. A link to nothing does not count as a file.
pub(crate) fn find(cache: &Path, name: &Name) -> Result<Option<Found>> {
    let Some((folder, version)) = folder(cache, name)? else {
        return Ok(None);
    };

    let names = Names::of(&folder);
    // A single file comes first, as in Transformers.
    let index = if folder.join(names.single).exists() {
        None
    } else {
        read(&folder.join(names.index))?
    };
    let mut wanted = vec![names.config.to_owned()];
    match names.weights(index.as_deref()) {
        Some(weights) => wanted.extend(weights),
        None => wanted.push(format!("a valid {}", names.index)),
    }
    wanted.retain(|file| !folder.join(file).exists());

    let entries = fs::read_dir(&folder).map_err(|source| Error::Io {
        path: folder.clone(),
        source,
    })?;
    let mut names = entries.flatten().map(|entry| entry.file_name());
    let tokenizer = names.any(|file| file.to_str().is_some_and(files::is_tokenizer));
    Ok(Some(Found {
        folder,
        version,
        missing: wanted,
        tokenizer,
    }))
}

/// The folder of a model with all of its versions.
pub(crate) fn model(cache: &Path, name: &Name) -> PathBuf {
    cache.join(format!("models--{}--{}", name.publisher(), name.model()))
}

/// The folder of a version, and its commit.
pub(crate) fn folder(cache: &Path, name: &Name) -> Result<Option<(PathBuf, String)>> {
    let model = model(cache, name);
    let version = name.version().unwrap_or("main");
    let version = if name.is_exact() {
        version.to_owned()
    } else {
        let Some(commit) = read(&model.join("refs").join(version))? else {
            return Ok(None);
        };
        let commit = name.at(commit.trim())?;
        if !commit.is_exact() {
            return Ok(None);
        }
        commit.version().unwrap_or_default().to_owned()
    };
    let folder = model.join("snapshots").join(&version);
    if !folder.is_dir() {
        return Ok(None);
    }
    Ok(Some((folder, version)))
}

/// The folder of the files, and which of them are not there.
pub(crate) fn files(cache: &Path, name: &Name, files: &[String]) -> Result<(PathBuf, Vec<String>)> {
    let Some((folder, _)) = folder(cache, name)? else {
        return Ok((PathBuf::new(), files.to_vec()));
    };
    let missing = files.iter().filter(|file| !folder.join(file).exists());
    let missing = missing.cloned().collect();
    Ok((folder, missing))
}

/// The contents of a file, if it exists.
pub(crate) fn read(path: &Path) -> Result<Option<String>> {
    match fs::read_to_string(path) {
        Ok(text) => Ok(Some(text)),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(source) => Err(Error::Io {
            path: path.to_owned(),
            source,
        }),
    }
}
