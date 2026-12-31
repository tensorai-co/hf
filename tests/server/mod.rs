//! A tiny Hugging Face with one model per server.

use std::{
    collections::BTreeMap,
    io::{BufRead, BufReader, Write},
    net::{TcpListener, TcpStream},
    sync::{Arc, Mutex},
    thread,
    time::Duration,
};

pub const OLD: &str = "0123456789abcdef0123456789abcdef01234567";
pub const NEW: &str = "89abcdef0123456789abcdef0123456789abcdef";

#[derive(Default)]
pub struct State {
    /// The files of the versions
    pub files: BTreeMap<&'static str, BTreeMap<String, String>>,
    /// What `main` is
    pub main: &'static str,
    /// What was asked, and with which token
    pub requests: Vec<(String, Option<String>)>,
    /// An answer for the next requests: a status, headers, and how often
    pub failure: Option<(u16, &'static str, usize)>,
    /// Answers only requests for files with the failure
    pub only_files: bool,
    /// A file that always fails
    pub broken: Option<String>,
    /// A file that never comes to its end
    pub endless: Option<String>,
}

#[derive(Clone)]
pub struct Server {
    pub address: String,
    pub state: Arc<Mutex<State>>,
}

impl Server {
    pub fn start(files: &[(&str, &str)]) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        let state = Arc::new(Mutex::new(State {
            main: OLD,
            ..State::default()
        }));
        let server = Self { address, state };
        server.add(OLD, files);
        let shared = server.state.clone();
        thread::spawn(move || {
            for stream in listener.incoming().flatten() {
                let state = shared.clone();
                thread::spawn(move || while answer(&stream, &state).is_some() {});
            }
        });
        server
    }

    pub fn add(&self, version: &'static str, files: &[(&str, &str)]) {
        let files = files
            .iter()
            .map(|(name, text)| (name.to_string(), text.to_string()));
        let mut state = self.state.lock().unwrap();
        state.files.insert(version, files.collect());
    }

    pub fn fail(&self, status: u16, headers: &'static str, times: usize) {
        self.state.lock().unwrap().failure = Some((status, headers, times));
    }

    /// The paths of all requests since the last call.
    pub fn requests(&self) -> Vec<String> {
        let requests = std::mem::take(&mut self.state.lock().unwrap().requests);
        requests.into_iter().map(|(path, _)| path).collect()
    }
}

fn answer(mut stream: &TcpStream, state: &Mutex<State>) -> Option<()> {
    let mut lines = BufReader::new(stream).lines();
    let first = lines.next()?.ok()?;
    let mut token = None;
    for line in lines {
        let line = line.ok()?;
        if line.is_empty() {
            break;
        }
        let (name, value) = line.split_once(": ")?;
        if name.eq_ignore_ascii_case("authorization") {
            token = Some(value.to_owned());
        }
    }
    let mut words = first.split(' ');
    let (method, path) = (words.next()?, words.next()?);
    let mut state = state.lock().unwrap();
    state.requests.push((format!("{method} {path}"), token));

    let may_fail = path.contains("/resolve/") || !state.only_files;
    let broken = state
        .broken
        .as_ref()
        .is_some_and(|file| path.ends_with(file));
    let is_endless = state
        .endless
        .as_ref()
        .is_some_and(|file| path.ends_with(file));
    let (status, headers, body) = match &mut state.failure {
        _ if broken => (418, String::new(), String::new()),
        Some((status, headers, times)) if *times > 0 && may_fail => {
            *times -= 1;
            (*status, headers.to_string(), String::new())
        }
        _ => match find(&state, path) {
            Some((headers, body)) => (200, headers, body),
            None => (404, "x-error-code: RepoNotFound\r\n".into(), String::new()),
        },
    };
    drop(state);
    let length = body.len();
    let head = format!("HTTP/1.1 {status} -\r\n{headers}content-length: {length}\r\n\r\n");
    stream.write_all(head.as_bytes()).ok()?;
    if method != "HEAD" && is_endless {
        stream.write_all(&body.as_bytes()[..length / 2]).ok()?;
        thread::sleep(Duration::from_secs(60));
    } else if method != "HEAD" {
        stream.write_all(body.as_bytes()).ok()?;
    }
    Some(())
}

/// The headers and the body for a path.
fn find(state: &State, path: &str) -> Option<(String, String)> {
    let path = path.split('?').next()?;
    let commit = |version: &str| match version {
        "main" => Some(state.main),
        version => state.files.keys().copied().find(|known| *known == version),
    };
    let json = "content-type: application/json\r\n".to_owned();
    if let Some(path) = path.strip_prefix("/api/models/maker/model/") {
        let (what, version) = path.split_once('/')?;
        let commit = commit(version)?;
        if what == "revision" {
            return Some((
                json,
                format!(r#"{{"id": "maker/model", "sha": "{commit}"}}"#),
            ));
        }
        let files = state.files[commit].iter().map(|(name, text)| {
            let size = text.len();
            format!(r#"{{"type": "file", "oid": "0", "size": {size}, "path": "{name}"}}"#)
        });
        let files: Vec<_> = files.collect();
        return Some((json, format!("[{}]", files.join(","))));
    }
    let (version, file) = path
        .strip_prefix("/maker/model/resolve/")?
        .split_once('/')?;
    let commit = commit(version)?;
    let text = state.files[commit].get(file)?;
    // The same contents have the same tag in every version.
    let tag = text
        .bytes()
        .fold(7u64, |tag, byte| tag.wrapping_mul(31) + u64::from(byte));
    let headers = format!("etag: \"{tag:x}\"\r\nx-repo-commit: {commit}\r\n");
    Some((headers, text.clone()))
}
