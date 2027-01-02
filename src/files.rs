use std::{
    collections::BTreeSet,
    path::{Component, Path},
};

use serde_json::Value;

/// What the files that every model needs are called
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Names {
    pub config: &'static str,
    /// The weights in one file
    pub single: &'static str,
    /// Says which files have the weights, if there are several
    pub index: &'static str,
}

/// The usual ones, from Transformers
pub(crate) const USUAL: Names = Names {
    config: "config.json",
    single: "model.safetensors",
    index: "model.safetensors.index.json",
};

/// Those of Mistral. Most of their models have both, and then the usual ones count.
const MISTRAL: Names = Names {
    config: "params.json",
    single: "consolidated.safetensors",
    index: "consolidated.safetensors.index.json",
};

impl Names {
    /// Those in a folder, or the usual ones if it has no settings.
    pub fn of(folder: &Path) -> &'static Self {
        let has = |names: &Self| folder.join(names.config).exists();
        if !has(&USUAL) && has(&MISTRAL) {
            &MISTRAL
        } else {
            &USUAL
        }
    }

    /// The weight files, from the contents of the index if there is one.
    ///
    /// Many models have the same weights a second time under other names, so the end
    /// of a name is not enough to choose.
    pub fn weights(&self, index: Option<&str>) -> Option<BTreeSet<String>> {
        let Some(index) = index else {
            return Some([self.single.to_owned()].into());
        };
        let index: Value = serde_json::from_str(index).ok()?;
        let files = index.get("weight_map")?.as_object()?.values();
        let files = files.map(|file| file.as_str().filter(|file| is_inside(file)));
        let files: BTreeSet<_> = files
            .map(|file| file.map(str::to_owned))
            .collect::<Option<_>>()?;
        (!files.is_empty()).then_some(files)
    }
}

/// Settings, tokenizers and chat templates. Files that can run code are left out,
/// such as `.bin`, `.pt` and `.py`.
pub(crate) const SMALL: &[&str] = &[
    "*.json",
    "*.jinja",
    "*.model",
    "hy.tiktoken",
    "merges.txt",
    "tokenizer.jsonl",
];
/// Everything in a folder. Models have other formats and copies there.
pub(crate) const FOLDERS: &str = "*/*";

/// A GGUF file with all of its parts, which are named such as `a-00001-of-00003.gguf`.
/// `None` if it is another kind of file.
pub(crate) fn gguf(file: &str) -> Option<Vec<String>> {
    let start = file.strip_suffix(".gguf")?;
    if !is_inside_folder(file) {
        return None;
    }
    let number = |text: &str| {
        let is_number = text.len() == 5 && text.bytes().all(|byte| byte.is_ascii_digit());
        is_number.then(|| text.parse::<usize>().ok()).flatten()
    };
    let parts = start.rsplit_once("-of-").and_then(|(start, count)| {
        let (start, index) = start.rsplit_once('-')?;
        let (index, count) = (number(index)?, number(count)?);
        (1..=count).contains(&index).then_some((start, count))
    });
    let Some((start, count)) = parts else {
        return Some(vec![file.to_owned()]);
    };
    let name = |index| format!("{start}-{index:05}-of-{count:05}.gguf");
    Some((1..=count).map(name).collect())
}

/// Whether it stays in the folder of the model, and is not a format that can run
/// code.
fn is_inside(file: &str) -> bool {
    file.ends_with(".safetensors") && is_inside_folder(file)
}

fn is_inside_folder(file: &str) -> bool {
    let normal = |part| matches!(part, Component::Normal(_));
    !file.is_empty() && !file.contains(['\\', ':']) && Path::new(file).components().all(normal)
}

/// Whether a file at the top level is one of the small ones.
pub(crate) fn is_small(file: &str) -> bool {
    SMALL.iter().any(|pattern| match pattern.strip_prefix('*') {
        Some(end) => file.ends_with(end),
        None => file == *pattern,
    })
}

/// Whether a file at the top level belongs to a tokenizer.
pub(crate) fn is_tokenizer(file: &str) -> bool {
    let names = [
        "tekken.json",
        "tokenizer.json",
        "tokenizer.jsonl",
        "hy.tiktoken",
    ];
    names.contains(&file) || file.ends_with(".model")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_all_parts_of_a_file() {
        let parts = ["q4/a-00001-of-00002.gguf", "q4/a-00002-of-00002.gguf"];
        assert_eq!(gguf(parts[0]).unwrap(), parts);
        assert_eq!(gguf(parts[1]).unwrap(), parts);
        for file in ["a.gguf", "a-1-of-2.gguf", "a-00003-of-00002.gguf"] {
            assert_eq!(gguf(file).unwrap(), [file]);
        }
        for file in [
            "a.bin",
            "../a.gguf",
            "/a.gguf",
            "a/../b.gguf",
            "C:\\a.gguf",
            "",
        ] {
            assert_eq!(gguf(file), None, "{file}");
        }
    }

    #[test]
    fn reads_the_index() {
        let names = |index: &str| {
            USUAL
                .weights(Some(index))
                .map(|names| names.into_iter().collect())
        };
        let index = |files: &[&str]| {
            let map: serde_json::Map<_, _> = (0..)
                .map(|i| format!("w{i}"))
                .zip(files.iter().map(|file| Value::from(*file)))
                .collect();
            serde_json::json!({"metadata": {"total_size": 1}, "weight_map": map}).to_string()
        };
        let found: Option<Vec<_>> =
            names(&index(&["b.safetensors", "a.safetensors", "b.safetensors"]));
        assert_eq!(found.unwrap(), ["a.safetensors", "b.safetensors"]);
        let bad = [
            "/etc/a.safetensors",
            "../a.safetensors",
            "a/../../b.safetensors",
            "C:\\a.safetensors",
            "model.bin",
        ];
        for file in bad {
            let found: Option<Vec<_>> = names(&index(&["a.safetensors", file]));
            assert_eq!(found, None, "{file}");
        }
        for text in [
            "",
            "{}",
            "[]",
            r#"{"weight_map": {}}"#,
            r#"{"weight_map": {"a": 1}}"#,
        ] {
            let found: Option<Vec<_>> = names(text);
            assert_eq!(found, None, "{text}");
        }
        assert_eq!(
            USUAL.weights(None).unwrap(),
            [USUAL.single.to_owned()].into()
        );
    }
}
