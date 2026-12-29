use std::{fmt, str::FromStr};

use crate::Error;

/// The name of a model on Hugging Face, and maybe its version.
///
/// It is made from text, which can have any of these forms:
///
/// ```
/// use hf::Name;
///
/// # fn main() -> hf::Result<()> {
/// let version = "c1899de289a04d12100db370d81485cdf75e47ca";
/// for text in [
///     format!("Qwen/Qwen3-0.6B@{version}"),
///     format!("hf://Qwen/Qwen3-0.6B@{version}"),
///     format!("https://huggingface.co/Qwen/Qwen3-0.6B/tree/{version}"),
/// ] {
///     let name: Name = text.parse()?;
///     assert_eq!(name.publisher(), "Qwen");
///     assert_eq!(name.model(), "Qwen3-0.6B");
///     assert_eq!(name.version(), Some(version));
/// }
/// # Ok(())
/// # }
/// ```
///
/// It is printed in [the official form], which starts with `hf://`.
///
/// [the official form]: https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_uris
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Name {
    publisher: String,
    model: String,
    version: Option<String>,
}

/// Other things that have an address on Hugging Face
const NOT_PUBLISHERS: &[&str] = &[
    "buckets",
    "collections",
    "datasets",
    "docs",
    "kernels",
    "papers",
    "spaces",
];

impl Name {
    /// The company, lab or person who released the model.
    pub fn publisher(&self) -> &str {
        &self.publisher
    }

    /// The model, without its publisher.
    pub fn model(&self) -> &str {
        &self.model
    }

    /// A commit, a branch or a tag. Without one, it is the newest version.
    pub fn version(&self) -> Option<&str> {
        self.version.as_deref()
    }

    /// Whether the version is a commit, which never changes.
    pub fn is_exact(&self) -> bool {
        // Newer repositories can have the longer form.
        let commit = |version: &str| {
            matches!(version.len(), 40 | 64) && version.bytes().all(|byte| byte.is_ascii_hexdigit())
        };
        self.version().is_some_and(commit)
    }

    /// The same model in another version.
    pub(crate) fn at(&self, version: &str) -> Result<Self, Error> {
        let version = check_version(version).ok_or_else(|| {
            let why = format!("`{version}` is not a version");
            Error::Name(why)
        })?;
        Ok(Self {
            version: Some(version),
            ..self.clone()
        })
    }

    /// The page of the model.
    pub(crate) fn page(&self) -> String {
        format!("https://huggingface.co/{}/{}", self.publisher, self.model)
    }
}

impl FromStr for Name {
    type Err = Error;

    fn from_str(text: &str) -> Result<Self, Error> {
        parse(text).map_err(|why| Error::Name(format!("`{text}` is not a model: {why}")))
    }
}

impl TryFrom<&str> for Name {
    type Error = Error;

    fn try_from(text: &str) -> Result<Self, Error> {
        text.parse()
    }
}

impl TryFrom<&String> for Name {
    type Error = Error;

    fn try_from(text: &String) -> Result<Self, Error> {
        text.parse()
    }
}

impl From<&Name> for Name {
    fn from(name: &Name) -> Self {
        name.clone()
    }
}

impl fmt::Display for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "hf://{}/{}", self.publisher, self.model)?;
        match self.version() {
            None => Ok(()),
            Some(version) if is_pull_request(version) => write!(f, "@{version}"),
            Some(version) => {
                let version = version.replace('%', "%25").replace('/', "%2F");
                write!(f, "@{version}")
            }
        }
    }
}

fn parse(text: &str) -> Result<Name, &'static str> {
    let (id, version) = match web_path(text)? {
        Some(path) => split_web(path)?,
        None => {
            let path = text.strip_prefix("hf://").unwrap_or(text);
            let path = path.strip_prefix("models/").unwrap_or(path);
            match path.split_once('@') {
                Some((id, version)) => (id.to_owned(), Some(version)),
                None => (path.to_owned(), None),
            }
        }
    };

    let (publisher, model) = id.split_once('/').ok_or("expected `publisher/model`")?;
    if NOT_PUBLISHERS.contains(&publisher) {
        return Err("it is something else on Hugging Face");
    }
    let part = |part: &str| {
        let known = |c: char| c.is_ascii_alphanumeric() || "-_.".contains(c);
        let ends = part.starts_with(['-', '.']) || part.ends_with(['-', '.']);
        (1..=96).contains(&part.len()) && part.chars().all(known) && !ends
    };
    let forbidden = id.contains("--") || id.contains("..") || id.ends_with(".git");
    if !part(publisher) || !part(model) || forbidden {
        return Err("expected `publisher/model`");
    }

    let version = match version {
        None => None,
        Some(version) if version.contains('/') && !is_pull_request(version) => {
            return Err("it names a file. A `/` in a version is written as `%2F`");
        }
        Some(version) => {
            let version = decode(version).and_then(|version| check_version(&version));
            Some(version.ok_or("the version is not valid")?)
        }
    };
    Ok(Name {
        publisher: publisher.into(),
        model: model.into(),
        version,
    })
}

/// What comes after the server, if this is the address of a page.
fn web_path(text: &str) -> Result<Option<&str>, &'static str> {
    let strip = |text: &'_ str, prefix: &str| {
        let start = text.get(..prefix.len())?;
        start.eq_ignore_ascii_case(prefix).then_some(prefix.len())
    };
    let scheme = ["https://", "http://"]
        .iter()
        .find_map(|scheme| strip(text, scheme));
    let rest = &text[scheme.unwrap_or(0)..];
    let host = ["huggingface.co/", "www.huggingface.co/", "hf.co/"]
        .iter()
        .find_map(|host| strip(rest, host));
    match (scheme, host) {
        (_, Some(host)) => Ok(Some(&rest[host..])),
        (Some(_), None) => Err("the address is not on huggingface.co"),
        (None, None) => Ok(None),
    }
}

/// Splits `publisher/model/tree/version`.
fn split_web(path: &str) -> Result<(String, Option<&str>), &'static str> {
    let path = path.split(['?', '#']).next().unwrap_or_default();
    let path = path.trim_end_matches('/');
    let path = path.strip_prefix("models/").unwrap_or(path);
    let mut parts = path.splitn(4, '/');
    let mut next = || parts.next().unwrap_or_default();
    let id = format!("{}/{}", next(), next());
    match (next(), next()) {
        ("", _) => Ok((id, None)),
        ("tree", version) if !version.is_empty() => Ok((id, Some(version))),
        _ => Err("it is not the page of a model"),
    }
}

/// Versions such as `refs/pr/3` are written with a plain `/`.
fn is_pull_request(version: &str) -> bool {
    let number = version.strip_prefix("refs/pr/");
    number.is_some_and(|number| {
        !number.is_empty() && number.bytes().all(|byte| byte.is_ascii_digit())
    })
}

/// Follows the rules of Git. The version becomes a part of a path, so this also
/// keeps it inside the folder.
fn check_version(version: &str) -> Option<String> {
    let bad = |c: char| c.is_control() || c.is_whitespace() || "\\:?*[~^".contains(c);
    let part = |part: &str| !part.is_empty() && !part.starts_with('.');
    let valid = version.split('/').all(part) && !version.contains("..") && !version.contains(bad);
    valid.then(|| version.to_owned())
}

/// Turns `%2F` back into `/`.
fn decode(text: &str) -> Option<String> {
    let (mut bytes, mut decoded) = (text.bytes(), Vec::new());
    while let Some(byte) = bytes.next() {
        if byte != b'%' {
            decoded.push(byte);
            continue;
        }
        let mut digit = || char::from(bytes.next()?).to_digit(16);
        decoded.push((digit()? * 16 + digit()?) as u8);
    }
    String::from_utf8(decoded).ok()
}
