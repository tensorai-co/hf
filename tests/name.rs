//! The names that people use for models.

use hf::Name;

const COMMIT: &str = "c1899de289a04d12100db370d81485cdf75e47ca";

fn parse(text: &str) -> Option<String> {
    text.parse::<Name>().ok().map(|name| name.to_string())
}

#[test]
fn accepts_every_form() {
    let long = "0123456789abcdef".repeat(4);
    let at = |version: &str| format!("hf://a/b@{version}");
    let same = [
        ("a/b", "hf://a/b".to_owned()),
        ("hf://a/b", "hf://a/b".into()),
        ("hf://models/a/b", "hf://a/b".into()),
        ("a/b@main", at("main")),
        ("a/b@v1.0", at("v1.0")),
        ("a/b@refs/pr/3", at("refs/pr/3")),
        ("a/b@refs%2Fpr%2F3", at("refs/pr/3")),
        ("a/b@feature%2Fx", at("feature%2Fx")),
        ("https://huggingface.co/a/b", "hf://a/b".into()),
        ("https://HuggingFace.co/a/b/", "hf://a/b".into()),
        ("huggingface.co/a/b?library=x#top", "hf://a/b".into()),
        ("http://hf.co/a/b/tree/main", at("main")),
        (
            "https://huggingface.co/a/b/tree/refs%2Fpr%2F3",
            at("refs/pr/3"),
        ),
    ];
    for (text, expected) in same {
        assert_eq!(parse(text), Some(expected.clone()), "{text}");
        assert_eq!(parse(&expected), Some(expected));
    }
    for (version, exact) in [
        (COMMIT, true),
        (&long, true),
        ("main", false),
        ("c1899de", false),
    ] {
        let name: Name = at(version).parse().unwrap();
        assert_eq!((name.version(), name.is_exact()), (Some(version), exact));
    }
    assert!(!"a/b".parse::<Name>().unwrap().is_exact());
}

#[test]
fn refuses_everything_else() {
    let long = format!("a/{}", "x".repeat(97));
    let names = [
        "",
        "a",
        "a/",
        "/b",
        "a//b",
        "a/b/c",
        "a b/c",
        "ä/b",
        "a/b ",
        "../b",
        "a/..",
        "a..b/c",
        "a--b/c",
        "a/b--c",
        "-a/b",
        "a/b-",
        ".a/b",
        "a/b.",
        "a/b.git",
        "a\\b/c",
        &long,
        "datasets/a/b",
        "datasets/a",
        "spaces/a/b",
        "papers/2401.1",
        "hf:/a/b",
        "hf://hf://a/b",
    ];
    let versions = [
        "a/b@",
        "a/b@main/config.json",
        "a/b@feature/x",
        "a/b@refs/pr/x",
        "a/b@refs/pr/",
        "a/b@%2Fetc%2Fpasswd",
        "a/b@..%2F..%2Fx",
        "a/b@..",
        "a/b@.hidden",
        "a/b@x%2F.y",
        "a/b@a b",
        "a/b@C:%5Cx",
        "a/b@%",
        "a/b@%2",
        "a/b@%zz",
        "a/b@%ff",
        "a/b@x%00",
    ];
    let pages = [
        "https://example.com/a/b",
        "https://huggingface.co/a",
        "https://huggingface.co/",
        "https://huggingface.co/datasets/a/b",
        "https://huggingface.co/a/b/tree",
        "https://huggingface.co/a/b/blob/main/config.json",
        "https://huggingface.co.example.com/a/b",
        "https://huggingface.co/a/b/tree/main/folder",
        "https://huggingface.co/a/b/discussions/1",
        "https://user@huggingface.co/a/b",
        "ftp://huggingface.co/a/b",
    ];
    for text in names.iter().chain(&versions).chain(&pages) {
        assert_eq!(parse(text), None, "{text}");
        let error = text.parse::<Name>().unwrap_err().to_string();
        assert!(error.contains(&format!("`{text}`")), "{error}");
    }
}
