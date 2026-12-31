use std::{
    collections::BTreeSet,
    fs::{self, File},
    io,
    path::{Path, PathBuf},
};

use crate::{Error, Name, Result, cache, files, options::gguf};

/// What to delete, see [`Options::remove`](crate::Options::remove).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum Part<'a> {
    /// Everything
    All,
    /// All except the small files that [`config`](crate::config) gets
    Weights,
    /// Only the small files, and only if no others are there
    Config,
    /// These GGUF files, with all of their parts
    Files(&'a [&'a str]),
}

/// The files in `snapshots` are links to the contents in `blobs`. Several versions can share
/// the same contents, which stay as long as somebody needs them.
pub(crate) fn remove(cache: &Path, name: &Name, part: Part<'_>) -> Result<u64> {
    let model = cache::model(cache, name);
    let chosen = choose(cache, name, part)?;
    let mut freed = 0;
    if let Some((folder, commit)) = cache::folder(cache, name)? {
        freed += remove_files(&model, &chosen)?;
        remove_empty(&folder);
        if !folder.exists() {
            remove_refs(&model.join("refs"), &commit)?;
        }
    }
    freed += remove_unfinished(cache, &model)?;
    let snapshots = model.join("snapshots");
    remove_empty(&snapshots);
    // Without versions, there is nothing that anybody could still use.
    if model.exists() && !snapshots.exists() && list(&model.join("blobs"))?.is_empty() {
        fs::remove_dir_all(&model).map_err(fail(&model))?;
    }
    Ok(freed)
}

/// The bytes of all files that are completely here.
pub(crate) fn size(cache: &Path, name: &Name, part: Part<'_>) -> Result<u64> {
    let chosen = choose(cache, name, part)?;
    let sizes = chosen.iter().filter_map(|path| fs::metadata(path).ok());
    Ok(sizes.map(|data| data.len()).sum())
}

/// The files that belong to a part and are here.
fn choose(cache: &Path, name: &Name, part: Part<'_>) -> Result<Vec<PathBuf>> {
    let wanted = match part {
        Part::Files(files) => {
            let files: Result<Vec<_>> = files.iter().map(|file| gguf(file)).collect();
            files?.concat()
        }
        _ => Vec::new(),
    };
    let Some((folder, _)) = cache::folder(cache, name)? else {
        return Ok(Vec::new());
    };
    let is_small = |path: &Path| {
        let file = path.strip_prefix(&folder).ok().and_then(Path::to_str);
        file.is_some_and(files::is_small) && path.parent() == Some(&folder)
    };
    let mut chosen = list(&folder)?;
    match part {
        Part::All => {}
        Part::Weights => chosen.retain(|path| !is_small(path)),
        Part::Config if chosen.iter().all(|path| is_small(path)) => {}
        Part::Config => chosen.clear(),
        Part::Files(_) => {
            let wanted: BTreeSet<_> = wanted.iter().map(|file| folder.join(file)).collect();
            chosen.retain(|path| wanted.contains(path));
        }
    }
    Ok(chosen)
}

/// Deletes files of one version, and the contents that no other file has.
fn remove_files(model: &Path, chosen: &[PathBuf]) -> Result<u64> {
    let blobs = model.join("blobs").canonicalize().ok();
    // Without links, the contents are in the file itself.
    let content = |path: &PathBuf| {
        let path = path.canonicalize().ok()?;
        (path.parent() == blobs.as_deref()).then_some(path)
    };
    let chosen: BTreeSet<_> = chosen.iter().collect();
    let all = list(&model.join("snapshots"))?;
    let others = all.iter().filter(|path| !chosen.contains(path));
    let needed: BTreeSet<_> = others.filter_map(content).collect();
    let mut freed = 0;
    // If this stops halfway, the links still say what is left.
    let contents: BTreeSet<_> = chosen.iter().filter_map(|path| content(path)).collect();
    for path in contents.difference(&needed) {
        freed += remove_file(path)?;
    }
    for path in chosen {
        freed += remove_file(path)?;
    }
    Ok(freed)
}

/// Deletes what is left of downloads that were stopped. Whoever downloads a file has locked it.
fn remove_unfinished(cache: &Path, model: &Path) -> Result<u64> {
    let locks = cache
        .join(".locks")
        .join(model.file_name().unwrap_or_default());
    let mut freed = 0;
    for path in list(&model.join("blobs"))? {
        let name = path.file_name().and_then(|name| name.to_str());
        let Some((blob, _)) = name.and_then(|name| name.split_once(".incomplete")) else {
            continue;
        };
        let lock = File::open(locks.join(format!("{blob}.lock")));
        if lock.is_ok_and(|file| file.try_lock().is_err()) {
            continue;
        }
        freed += remove_file(&path)?;
    }
    Ok(freed)
}

/// Deletes the names of this commit, such as `main`.
fn remove_refs(refs: &Path, commit: &str) -> Result<()> {
    for path in list(refs)? {
        if cache::read(&path)?.is_some_and(|text| text.trim() == commit) {
            remove_file(&path)?;
        }
    }
    Ok(())
}

/// Returns how many bytes it had. A link has none.
fn remove_file(path: &Path) -> Result<u64> {
    let size = match fs::symlink_metadata(path) {
        Ok(data) if data.is_file() => data.len(),
        _ => 0,
    };
    match fs::remove_file(path) {
        Err(error) if error.kind() != io::ErrorKind::NotFound => Err(fail(path)(error)),
        _ => Ok(size),
    }
}

/// All files and links in a folder and the folders in it.
fn list(folder: &Path) -> Result<Vec<PathBuf>> {
    let entries = match fs::read_dir(folder) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        entries => entries.map_err(fail(folder))?,
    };
    let mut files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(fail(folder))?;
        // This does not follow links.
        if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            files.extend(list(&entry.path())?);
        } else {
            files.push(entry.path());
        }
    }
    Ok(files)
}

/// Deletes a folder if there are only empty folders in it.
fn remove_empty(folder: &Path) {
    for entry in fs::read_dir(folder).into_iter().flatten().flatten() {
        if entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            remove_empty(&entry.path());
        }
    }
    // This fails if something is in it.
    let _ = fs::remove_dir(folder);
}

fn fail(path: &Path) -> impl Fn(io::Error) -> Error {
    move |source| Error::Io {
        path: path.to_owned(),
        source,
    }
}
