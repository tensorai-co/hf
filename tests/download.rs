//! Downloads from a small server on this computer.

mod server;

use std::{
    collections::BTreeSet,
    fs::{self, File},
    path::Path,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use hf::{Error, Options, Part, Progress};
use server::{NEW, OLD, Server};
use tempfile::TempDir;

const INDEX: &str = r#"{"weight_map": {
    "a": "model-1.safetensors", "b": "model-2.safetensors", "c": "model-1.safetensors"
}}"#;

const FILES: &[(&str, &str)] = &[
    ("config.json", r#"{"model_type": "old"}"#),
    ("tokenizer.json", "{}"),
    ("chat_template.jinja", "hello"),
    ("model.safetensors.index.json", INDEX),
    ("model-1.safetensors", "first"),
    ("model-2.safetensors", "second"),
    // A copy of the same weights, other formats and other things
    ("consolidated.safetensors", "firstsecond"),
    ("pytorch_model.bin", "danger"),
    ("modeling.py", "danger"),
    ("original/params.json", "{}"),
    ("README.md", "hello"),
];

const WANTED: &[&str] = &[
    "chat_template.jinja",
    "config.json",
    "model-1.safetensors",
    "model-2.safetensors",
    "model.safetensors.index.json",
    "tokenizer.json",
];

/// Nothing here depends on the settings of the computer.
fn options(server: &Server, cache: &TempDir) -> Options {
    hf::options()
        .cache(cache.path())
        .endpoint(&server.address)
        .token("hf_test")
        .offline(false)
}

fn start(files: &[(&str, &str)]) -> (Server, TempDir) {
    (Server::start(files), tempfile::tempdir().unwrap())
}

fn listing(folder: &Path) -> BTreeSet<String> {
    let entries = fs::read_dir(folder).unwrap();
    let names = entries.map(|entry| entry.unwrap().file_name().into_string().unwrap());
    names.collect()
}

fn exact(version: &str) -> String {
    format!("maker/model@{version}")
}

/// Collects what is reported.
fn listen(options: Options) -> (Options, Arc<Mutex<Vec<Progress>>>) {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = seen.clone();
    let options = options.progress(move |progress| sink.lock().unwrap().push(progress));
    (options, seen)
}

#[test]
fn gets_only_what_is_needed() {
    let (server, cache) = start(FILES);
    let (options, seen) = listen(options(&server, &cache));
    assert_eq!(options.cached("maker/model").unwrap(), None);
    let folder = options.fetch("maker/model").unwrap();
    assert_eq!(
        listing(&folder),
        WANTED.iter().map(|&name| name.into()).collect()
    );
    assert_eq!(
        fs::read_to_string(folder.join("model-2.safetensors")).unwrap(),
        "second"
    );

    // The layout that every tool for Hugging Face knows
    let model = cache.path().join("models--maker--model");
    assert_eq!(folder, model.join("snapshots").join(OLD));
    assert_eq!(fs::read_to_string(model.join("refs/main")).unwrap(), OLD);

    let all = seen.lock().unwrap().clone();
    let bytes = |progress: &Progress| matches!(progress, Progress::Bytes { total: 11, .. });
    assert!(all.iter().all(bytes), "{all:?}");
    let end = Progress::Bytes {
        done: 11,
        total: 11,
    };
    assert_eq!(all.last(), Some(&end));
    let done = all.iter().map(|progress| match progress {
        Progress::Bytes { done, .. } => *done,
        _ => 0,
    });
    assert!(done.is_sorted(), "{all:?}");

    let state = server.state.lock().unwrap();
    let token = Some("Bearer hf_test".to_owned());
    assert!(state.requests.iter().all(|(_, used)| *used == token));
}

#[test]
fn exact_versions_need_no_network() {
    let (server, cache) = start(FILES);
    let options = options(&server, &cache);
    let folder = options.fetch(exact(OLD).as_str()).unwrap();
    assert!(!server.requests().is_empty());
    assert_eq!(options.fetch(&exact(OLD)).unwrap(), folder);
    assert_eq!(options.cached(&exact(OLD)).unwrap(), Some(folder.clone()));
    assert_eq!(options.config(&exact(OLD)).unwrap().folder, folder);
    assert_eq!(server.requests(), [""; 0]);
}

#[test]
fn follows_new_versions() {
    let (server, cache) = start(FILES);
    let options = options(&server, &cache);
    let old = options.fetch("maker/model").unwrap();
    server.requests();

    let mut files = FILES.to_vec();
    files[0].1 = r#"{"model_type": "new"}"#;
    files[5].1 = "changed";
    server.add(NEW, &files);
    server.state.lock().unwrap().main = NEW;
    assert_eq!(options.cached("maker/model").unwrap(), Some(old.clone()));

    let new = options.fetch("maker/model").unwrap();
    assert!(new.ends_with(NEW));
    assert_eq!(
        fs::read_to_string(new.join("model-2.safetensors")).unwrap(),
        "changed"
    );
    assert_eq!(
        fs::read_to_string(old.join("model-2.safetensors")).unwrap(),
        "second"
    );
    // What did not change is not downloaded again.
    let requests = server.requests();
    let loaded = |file: &str| requests.contains(&format!("GET /maker/model/resolve/{NEW}/{file}"));
    assert!(
        loaded("model-2.safetensors") && !loaded("model-1.safetensors"),
        "{requests:?}"
    );
}

#[test]
fn the_config_comes_first() {
    let (server, cache) = start(FILES);
    let options = options(&server, &cache);
    let config = options.config("maker/model").unwrap();
    assert_eq!(config.name.to_string(), format!("hf://maker/model@{OLD}"));
    assert!(config.folder.join("config.json").exists());
    let requests = server.requests();
    assert!(
        !requests.iter().any(|path| path.ends_with(".safetensors")),
        "{requests:?}"
    );
    assert_eq!(options.cached("maker/model").unwrap(), None);

    // The weights belong to the same version, even if there is a new one now.
    server.add(NEW, FILES);
    server.state.lock().unwrap().main = NEW;
    assert_eq!(options.fetch(&config.name).unwrap(), config.folder);
}

#[test]
fn offline_means_offline() {
    let (server, cache) = start(FILES);
    let online = options(&server, &cache);
    let offline = online.clone().offline(true);
    let error = offline.fetch("maker/model").unwrap_err();
    assert!(matches!(error, Error::Offline { .. }), "{error:?}");
    assert!(offline.config("maker/model").is_err());
    assert_eq!(server.requests(), [""; 0]);

    online.config("maker/model").unwrap();
    server.requests();
    offline.config("maker/model").unwrap();
    let error = offline.fetch("maker/model").unwrap_err().to_string();
    assert!(error.contains("model-1.safetensors"), "{error}");

    let folder = online.fetch("maker/model").unwrap();
    server.requests();
    assert_eq!(offline.fetch("maker/model").unwrap(), folder);
    assert_eq!(server.requests(), [""; 0]);
}

#[test]
fn uses_the_cache_without_a_connection() {
    let (server, cache) = start(FILES);
    let (options, seen) = listen(options(&server, &cache));
    let folder = options.fetch("maker/model").unwrap();
    // Nobody listens there.
    let gone = options.endpoint("http://127.0.0.1:9");
    assert_eq!(gone.fetch("maker/model").unwrap(), folder);
    assert_eq!(gone.config("maker/model").unwrap().folder, folder);
    let unreachable = |progress: &&Progress| **progress == Progress::Unreachable;
    assert_eq!(seen.lock().unwrap().iter().filter(unreachable).count(), 2);

    let error = gone.fetch("maker/other").unwrap_err();
    assert!(matches!(error, Error::Unreachable(_)), "{error:?}");
}

#[test]
fn half_a_model_is_not_a_model() {
    let (server, cache) = start(FILES);
    let options = options(&server, &cache);
    let folder = options.fetch(&exact(OLD)).unwrap();
    // This leaves a link to nothing. On Windows there is only a copy.
    let blob = fs::canonicalize(folder.join("model-1.safetensors")).unwrap();
    fs::remove_file(blob).unwrap();
    assert_eq!(options.cached(&exact(OLD)).unwrap(), None);
    options.fetch(&exact(OLD)).unwrap();
    assert_eq!(
        fs::read_to_string(folder.join("model-1.safetensors")).unwrap(),
        "first"
    );
}

#[test]
fn finished_files_stay_finished() {
    let (server, cache) = start(FILES);
    let (options, seen) = listen(options(&server, &cache));
    options.config(&exact(OLD)).unwrap();
    let second = "model-2.safetensors".to_owned();
    // Everything is on the server, but this file cannot be loaded now.
    server.state.lock().unwrap().broken = Some(second.clone());
    options.fetch(&exact(OLD)).unwrap_err();
    server.state.lock().unwrap().broken = None;
    server.requests();
    seen.lock().unwrap().clear();

    options.fetch(&exact(OLD)).unwrap();
    let requests = server.requests();
    let loaded = |path: &String| path.starts_with("GET") && path.contains(".safetensors");
    let loaded: Vec<_> = requests.iter().filter(|path| loaded(path)).collect();
    assert!(
        loaded.iter().all(|path| path.ends_with(&second)),
        "{loaded:?}"
    );
    let end = Progress::Bytes { done: 6, total: 6 };
    assert_eq!(seen.lock().unwrap().last(), Some(&end));
}

#[test]
fn a_single_file_needs_no_index() {
    let files = [
        ("config.json", "{}"),
        ("model.safetensors", "all"),
        ("tekken.json", "{}"),
    ];
    let (server, cache) = start(&files);
    let folder = options(&server, &cache).fetch("maker/model").unwrap();
    assert_eq!(listing(&folder).len(), 3);
}

#[test]
fn mistral_has_other_names() {
    let index = r#"{"weight_map": {"a": "consolidated-1.safetensors"}}"#;
    let files = [
        ("params.json", "{}"),
        ("consolidated.safetensors.index.json", index),
        ("consolidated-1.safetensors", "a"),
    ];
    let (server, cache) = start(&files);
    let folder = options(&server, &cache).fetch("maker/model").unwrap();
    assert_eq!(listing(&folder).len(), 3);

    // Most of their models have both, and then only the usual ones are needed.
    let files = [
        ("config.json", "{}"),
        ("params.json", "{}"),
        ("model.safetensors", "all"),
        ("consolidated.safetensors", "all"),
    ];
    let (server, cache) = start(&files);
    let folder = options(&server, &cache).fetch("maker/model").unwrap();
    let wanted = ["config.json", "model.safetensors", "params.json"];
    assert_eq!(listing(&folder), wanted.map(String::from).into());
}

#[test]
fn a_tokenizer_can_have_one_line_for_each_token() {
    let files = [
        ("config.json", "{}"),
        ("model.safetensors", "all"),
        ("tokenizer.jsonl", "[]"),
        ("examples.jsonl", "[]"),
    ];
    let (server, cache) = start(&files);
    let folder = options(&server, &cache).fetch("maker/model").unwrap();
    let wanted = ["config.json", "model.safetensors", "tokenizer.jsonl"];
    assert_eq!(listing(&folder), wanted.map(String::from).into());
}

#[test]
fn a_single_file_comes_before_an_index() {
    let (server, cache) = start(FILES);
    let options = options(&server, &cache);
    let folder = options.config(&exact(OLD)).unwrap().folder;
    assert_eq!(options.cached(&exact(OLD)).unwrap(), None);
    // Another tool has downloaded this one.
    fs::write(folder.join("model.safetensors"), "all").unwrap();
    assert_eq!(options.cached(&exact(OLD)).unwrap(), Some(folder));
}

#[test]
fn says_what_is_missing() {
    let error = |files: &[(&str, &str)]| {
        let (server, cache) = start(files);
        options(&server, &cache).fetch("maker/model").unwrap_err()
    };
    let missing = |files: &[(&str, &str)]| match error(files) {
        Error::Files { missing, .. } => missing.join(", "),
        error => panic!("{error:?}"),
    };
    assert_eq!(missing(&[("model.gguf", "x")]), "config.json");
    assert_eq!(
        missing(&[("config.json", "{}"), ("pytorch_model.bin", "x")]),
        "model.safetensors"
    );
    assert_eq!(missing(&FILES[..5]), "model-2.safetensors");
    let outside = r#"{"weight_map": {"a": "../../../a.safetensors"}}"#;
    let files = [
        ("config.json", "{}"),
        ("model.safetensors.index.json", outside),
    ];
    assert_eq!(missing(&files), "a valid model.safetensors.index.json");
}

#[test]
fn explains_refusals() {
    let (server, cache) = start(FILES);
    let options = options(&server, &cache);
    let error = options.fetch("maker/unknown").unwrap_err();
    assert!(matches!(error, Error::NotFound(_)), "{error:?}");
    let error = options.fetch("maker/model@unknown").unwrap_err();
    assert!(matches!(error, Error::NotFound(_)), "{error:?}");

    // Only the files need permission, not the list of them.
    server.state.lock().unwrap().only_files = true;
    server.fail(401, "x-error-code: GatedRepo\r\n", usize::MAX);
    let error = options.fetch("maker/model").unwrap_err();
    assert!(matches!(error, Error::Access(_)), "{error:?}");
    let text = error.to_string();
    assert!(text.contains("https://huggingface.co/maker/model") && !text.contains("hf_test"));
    server.fail(403, "", usize::MAX);
    let error = options.fetch("maker/model").unwrap_err();
    assert!(matches!(error, Error::Access(_)), "{error:?}");
    assert!(!format!("{options:?}").contains("hf_test"));
}

#[test]
fn waits_after_too_many_requests() {
    let (server, cache) = start(FILES);
    let (options, seen) = listen(options(&server, &cache));
    // The client tries it six times in a row.
    server.fail(429, "retry-after: 1\r\n", 6);
    let folder = options.fetch("maker/model").unwrap();
    let limited = Progress::Limited(Duration::from_secs(1));
    assert_eq!(seen.lock().unwrap()[0], limited);

    // With something in the cache, there is no reason to wait.
    seen.lock().unwrap().clear();
    server.fail(429, "retry-after: 1000\r\n", usize::MAX);
    assert_eq!(options.fetch("maker/model").unwrap(), folder);
    assert_eq!(*seen.lock().unwrap(), [Progress::Unreachable]);
}

#[test]
fn waits_for_another_download() {
    let (server, cache) = start(FILES);
    let (options, seen) = listen(options(&server, &cache));
    // Find out which lock it is, then do it again.
    options.fetch("maker/model").unwrap();
    let locks = cache.path().join(".locks/models--maker--model");
    let locks: Vec<_> = listing(&locks)
        .iter()
        .map(|file| locks.join(file))
        .collect();
    fs::remove_dir_all(cache.path().join("models--maker--model")).unwrap();
    seen.lock().unwrap().clear();

    let other: Vec<_> = locks.iter().map(|path| File::open(path).unwrap()).collect();
    other.iter().for_each(|file| file.lock().unwrap());
    let begin = Instant::now();
    let run = std::thread::spawn(move || options.fetch("maker/model"));
    std::thread::sleep(Duration::from_secs(12));
    assert!(!run.is_finished());
    drop(other);
    run.join().unwrap().unwrap();
    assert!(begin.elapsed() < Duration::from_secs(20));
    assert!(seen.lock().unwrap().contains(&Progress::Locked));
}

#[test]
fn works_inside_of_async_code() {
    let (server, cache) = start(FILES);
    let options = options(&server, &cache);
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime
        .block_on(async { options.fetch("maker/model") })
        .unwrap();
    let task = runtime.spawn_blocking(move || options.fetch("maker/model"));
    runtime.block_on(task).unwrap().unwrap();
}

#[test]
fn gets_single_files_with_all_parts() {
    let files = [
        ("config.json", "{}"),
        ("whole.gguf", "whole"),
        ("q4/a-00001-of-00002.gguf", "one"),
        ("q4/a-00002-of-00002.gguf", "two"),
    ];
    let (server, cache) = start(&files);
    let options = options(&server, &cache);
    let (name, first) = (exact(OLD), "q4/a-00001-of-00002.gguf");
    assert_eq!(options.cached_file(&name, first).unwrap(), None);
    let path = options.file(&name, first).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), "one");
    let second = path.with_file_name("a-00002-of-00002.gguf");
    assert_eq!(fs::read_to_string(second).unwrap(), "two");
    assert!(path.ends_with(format!("snapshots/{OLD}/{first}")));
    server.requests();
    // Now it needs no network.
    assert_eq!(options.file(&name, first).unwrap(), path);
    assert_eq!(options.cached_file(&name, first).unwrap(), Some(path));
    assert_eq!(server.requests(), [""; 0]);

    let whole = options.file("maker/model", "whole.gguf").unwrap();
    assert_eq!(fs::read_to_string(whole).unwrap(), "whole");
    let missing = options.file(&name, "nothing.gguf");
    assert!(matches!(missing, Err(Error::Files { .. })));
    assert!(matches!(
        options.file(&name, "../a.gguf"),
        Err(Error::Name(_))
    ));
    let offline = options.clone().offline(true);
    let missing = offline.file(&name, "nothing.gguf");
    assert!(matches!(missing, Err(Error::Offline { .. })));
    assert!(offline.file("maker/model", "whole.gguf").is_ok());
}

#[test]
fn several_files_have_one_progress() {
    let files = [("a.gguf", "one"), ("b.gguf", "three")];
    let (server, cache) = start(&files);
    let seen = Arc::new(Mutex::new(Vec::new()));
    let sink = seen.clone();
    let options = options(&server, &cache);
    let options = options.progress(move |progress| sink.lock().unwrap().push(progress));
    let paths = options.files(&*exact(OLD), &["b.gguf", "a.gguf"]).unwrap();
    let texts = paths.iter().map(|path| fs::read_to_string(path).unwrap());
    assert_eq!(texts.collect::<Vec<_>>(), ["three", "one"]);
    let seen = seen.lock().unwrap();
    assert!(!seen.is_empty());
    let mut last = 0;
    for progress in seen.iter() {
        let &Progress::Bytes { done, total } = progress else {
            panic!("{progress}")
        };
        assert!(total == 8 && done >= last, "{done} of {total}");
        last = done;
    }
    assert_eq!(last, 8);
    assert!(options.files(&*exact(OLD), &[]).unwrap().is_empty());
}

/// All files below a folder, without the locks.
fn everything(folder: &Path) -> Vec<String> {
    let mut found = Vec::new();
    for entry in fs::read_dir(folder).unwrap().flatten() {
        if entry.file_type().unwrap().is_dir() {
            if entry.file_name() != ".locks" {
                found.extend(everything(&entry.path()));
            }
        } else {
            found.push(entry.file_name().into_string().unwrap());
        }
    }
    found.sort();
    found
}

#[test]
fn a_download_can_be_stopped() {
    let (server, cache) = start(FILES);
    server.state.lock().unwrap().endless = Some("model-2.safetensors".into());
    let is_stopped = Arc::new(AtomicBool::new(false));
    let check = is_stopped.clone();
    let options = options(&server, &cache).stop_when(move || check.load(Ordering::Relaxed));
    let again = options.clone();
    let run = std::thread::spawn(move || options.fetch(&exact(OLD)));
    let unfinished = |name: &String| name.ends_with(".incomplete");
    // Until the first file is complete and another one is not
    let is_between = || {
        let found = everything(cache.path());
        found.iter().any(unfinished) && found.iter().any(|name| name == "model-1.safetensors")
    };
    let begin = Instant::now();
    while !is_between() {
        assert!(begin.elapsed() < Duration::from_secs(20));
        std::thread::sleep(Duration::from_millis(10));
    }
    let begin = Instant::now();
    is_stopped.store(true, Ordering::Relaxed);
    assert!(matches!(run.join().unwrap(), Err(Error::Stopped)));
    assert!(begin.elapsed() < Duration::from_secs(3));
    assert!(matches!(again.fetch(&exact(OLD)), Err(Error::Stopped)));

    // The rest is still there, and a new download continues with it.
    is_stopped.store(false, Ordering::Relaxed);
    server.state.lock().unwrap().endless = None;
    server.requests();
    again.fetch(&exact(OLD)).unwrap();
    let first = |path: &String| path.starts_with("GET") && path.ends_with("model-1.safetensors");
    assert!(!server.requests().iter().any(first));
    // Now without a second try
    again.remove(&exact(OLD), Part::All).unwrap();
    server.state.lock().unwrap().endless = Some("model-2.safetensors".into());
    let (begin, stop) = (Instant::now(), Duration::from_secs(2));
    let short = again.clone().stop_when(move || begin.elapsed() > stop);
    assert!(matches!(short.fetch(&exact(OLD)), Err(Error::Stopped)));
    assert!(again.remove(&exact(OLD), Part::All).unwrap() > 0);
    assert_eq!(everything(cache.path()), [""; 0]);
}

#[test]
fn stops_while_it_waits() {
    let (server, cache) = start(FILES);
    server.fail(429, "retry-after: 60\r\n", 100);
    let begin = Instant::now();
    let options = options(&server, &cache);
    let options = options.stop_when(move || begin.elapsed() > Duration::from_millis(500));
    assert!(matches!(options.fetch("maker/model"), Err(Error::Stopped)));
    assert!(begin.elapsed() < Duration::from_secs(5));
}

#[test]
fn deletes_only_what_nobody_needs() {
    let (server, cache) = start(FILES);
    let mut files = FILES.to_vec();
    files[5].1 = "another second";
    server.add(NEW, &files);
    let options = options(&server, &cache);
    options.fetch("maker/model").unwrap();
    let new = options.fetch(&exact(NEW)).unwrap();
    let before = everything(cache.path());

    // The old version goes, and takes only its own second file with it.
    assert_eq!(options.remove(&exact(OLD), Part::All).unwrap(), 6);
    assert_eq!(options.cached(&exact(OLD)).unwrap(), None);
    assert_eq!(options.cached("maker/model").unwrap(), None);
    assert_eq!(options.cached(&exact(NEW)).unwrap(), Some(new.clone()));
    assert_eq!(
        fs::read_to_string(new.join("model-1.safetensors")).unwrap(),
        "first"
    );
    assert_eq!(options.remove(&exact(OLD), Part::All).unwrap(), 0);
    assert!(everything(cache.path()).len() < before.len());

    // The small files stay as long as there are weights.
    assert_eq!(options.remove(&exact(NEW), Part::Config).unwrap(), 0);
    assert_eq!(options.size(&exact(NEW), Part::Weights).unwrap(), 5 + 14);
    assert_eq!(options.remove(&exact(NEW), Part::Weights).unwrap(), 5 + 14);
    assert_eq!(options.size(&exact(NEW), Part::Weights).unwrap(), 0);
    let offline = options.clone().offline(true);
    assert_eq!(offline.config(&exact(NEW)).unwrap().folder, new);
    assert!(options.remove(&exact(NEW), Part::Config).unwrap() > 0);
    assert_eq!(everything(cache.path()), [""; 0]);
    assert_eq!(options.remove("maker/other", Part::All).unwrap(), 0);
}

#[test]
fn deletes_single_files() {
    let files = [
        ("config.json", "{}"),
        ("a-00001-of-00002.gguf", "one"),
        ("a-00002-of-00002.gguf", "three"),
        ("b.gguf", "other"),
    ];
    let (server, cache) = start(&files);
    let options = options(&server, &cache);
    let (name, first) = (exact(OLD), "a-00001-of-00002.gguf");
    options.files(&*name, &[first, "b.gguf"]).unwrap();
    let remove = |file| options.remove(&*name, Part::Files(&[file]));
    assert_eq!(options.size(&*name, Part::Files(&[first])).unwrap(), 8);
    assert_eq!(remove(first).unwrap(), 8);
    assert_eq!(options.cached_file(&name, first).unwrap(), None);
    assert!(options.cached_file(&name, "b.gguf").unwrap().is_some());
    assert!(matches!(remove("../b"), Err(Error::Name(_))));
    // Another program downloads something here.
    let folder = cache.path().join("models--maker--model/blobs");
    let locks = cache.path().join(".locks/models--maker--model");
    fs::write(folder.join("77.incomplete"), "part").unwrap();
    let lock = File::create(locks.join("77.lock")).unwrap();
    lock.lock().unwrap();
    assert_eq!(remove("b.gguf").unwrap(), 5);
    assert_eq!(everything(cache.path()), ["77.incomplete"]);
    drop(lock);
    assert_eq!(options.remove(&*name, Part::All).unwrap(), 4);
    assert_eq!(everything(cache.path()), [""; 0]);
}
