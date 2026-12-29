use std::{
    env,
    ffi::OsString,
    fs,
    path::{Path, PathBuf},
};

/// The settings that all tools for Hugging Face share.
///
/// This follows the Python library. `hf-hub` reads most of them too, but not in
/// the same way on Windows, for example.
pub(crate) struct Settings {
    pub cache: Option<PathBuf>,
    pub token: Option<String>,
    pub endpoint: Option<String>,
    pub offline: bool,
}

impl Settings {
    pub fn from_env() -> Self {
        Self::read(|name| env::var_os(name), env::home_dir())
    }

    fn read(get: impl Fn(&str) -> Option<OsString>, home: Option<PathBuf>) -> Self {
        // An empty value counts as not set.
        let get = |name| get(name).filter(|value| !value.is_empty());
        let text = |name| get(name).and_then(|value| value.into_string().ok());
        let yes = |name| {
            let value = text(name).unwrap_or_default().to_ascii_lowercase();
            matches!(value.as_str(), "1" | "on" | "yes" | "true")
        };
        let home = home.filter(|home| !home.as_os_str().is_empty());
        let path = |name| get(name).map(|value| expand(value.into(), home.as_deref()));

        let root = path("HF_HOME")
            .or_else(|| path("XDG_CACHE_HOME").map(|cache| cache.join("huggingface")))
            .or_else(|| Some(home.as_ref()?.join(".cache").join("huggingface")));
        let cache = path("HF_HUB_CACHE")
            .or_else(|| path("HUGGINGFACE_HUB_CACHE"))
            .or_else(|| Some(root.as_ref()?.join("hub")));

        let file = path("HF_TOKEN_PATH").or_else(|| Some(root.as_ref()?.join("token")));
        let clean = |token: String| Some(token.trim().to_owned()).filter(|token| !token.is_empty());
        let token = if yes("HF_HUB_DISABLE_IMPLICIT_TOKEN") {
            None
        } else {
            text("HF_TOKEN")
                .and_then(clean)
                .or_else(|| clean(fs::read_to_string(file?).ok()?))
        };
        Self {
            cache,
            token,
            endpoint: text("HF_ENDPOINT"),
            offline: yes("HF_HUB_OFFLINE") || yes("TRANSFORMERS_OFFLINE"),
        }
    }
}

/// Replaces a `~` at the beginning.
fn expand(path: PathBuf, home: Option<&Path>) -> PathBuf {
    match (path.strip_prefix("~"), home) {
        (Ok(rest), Some(home)) => home.join(rest),
        _ => path,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read(values: &[(&str, &str)]) -> Settings {
        let get = |name: &str| {
            let value = values.iter().find(|(known, _)| *known == name);
            value.map(|(_, value)| value.into())
        };
        Settings::read(get, Some("/home/me".into()))
    }

    #[test]
    fn finds_the_cache() {
        let cache = |values: &[(&str, &str)]| read(values).cache.unwrap();
        let both = [("HF_HOME", "/a"), ("XDG_CACHE_HOME", "/b")];
        let default = Path::new("/home/me/.cache/huggingface/hub");
        assert_eq!(cache(&[]), default);
        assert_eq!(cache(&[("HF_HOME", "")]), default);
        assert_eq!(cache(&both), Path::new("/a/hub"));
        assert_eq!(cache(&both[1..]), Path::new("/b/huggingface/hub"));
        assert_eq!(
            cache(&[("HF_HOME", "~/models")]),
            Path::new("/home/me/models/hub")
        );
        let old = ("HUGGINGFACE_HUB_CACHE", "/old");
        assert_eq!(cache(&[both[0], old]), Path::new("/old"));
        assert_eq!(
            cache(&[both[0], old, ("HF_HUB_CACHE", "/new")]),
            Path::new("/new")
        );
        assert_eq!(Settings::read(|_| None, None).cache, None);
    }

    #[test]
    fn finds_the_token() {
        let folder = tempfile::tempdir().unwrap();
        let home = folder.path().to_str().unwrap();
        fs::write(folder.path().join("token"), "from-home\n").unwrap();
        let other = folder.path().join("other");
        fs::write(&other, " from-file ").unwrap();
        let (home, other) = (
            ("HF_HOME", home),
            ("HF_TOKEN_PATH", other.to_str().unwrap()),
        );
        let token = |values: &[(&str, &str)]| read(values).token;
        assert_eq!(token(&[]), None);
        assert_eq!(token(&[home]).unwrap(), "from-home");
        assert_eq!(token(&[home, other]).unwrap(), "from-file");
        assert_eq!(
            token(&[home, other, ("HF_TOKEN", "direct")]).unwrap(),
            "direct"
        );
        let implicit = |value| token(&[home, ("HF_HUB_DISABLE_IMPLICIT_TOKEN", value)]);
        assert_eq!(implicit("1"), None);
        assert_eq!(implicit("0").unwrap(), "from-home");
    }

    #[test]
    fn knows_yes_and_no() {
        for value in ["1", "on", "YES", "True"] {
            assert!(read(&[("HF_HUB_OFFLINE", value)]).offline, "{value}");
        }
        for value in ["", "0", "no", "false"] {
            assert!(!read(&[("HF_HUB_OFFLINE", value)]).offline, "{value}");
        }
        assert!(read(&[("TRANSFORMERS_OFFLINE", "1")]).offline);
    }
}
