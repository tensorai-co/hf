# hf

Turn the name of a model on Hugging Face into a folder on your disk, in Rust.

The first time, `hf` downloads the model. After that, it finds it in the cache.

```rust,no_run
fn main() -> hf::Result<()> {
    let folder = hf::fetch("Qwen/Qwen3-0.6B")?;
    println!("{}", folder.display());
    Ok(())
}
```

## What is hf?

[Hugging Face](https://huggingface.co) is where most open models are published. A
model there is a set of files: settings, a tokenizer, and one or more large files
with weights. Many models also have the same weights a second time, in another
format.

`hf` knows which of these files a program needs to run a language model, and gets
only those. It uses the same names, the same cache and the same settings as the
Python tools, so a model that Transformers or vLLM has already downloaded is not
downloaded again.

It builds on [`hf-hub`](https://github.com/huggingface/hf-hub), the official client,
which does the downloads.

## Install

```toml
[dependencies]
tensorai-hf = { git = "https://github.com/tensorai-co/hf" }
```

In code, the library is called `hf`. It needs Rust 1.95 or later.

## Use it

| | |
|---|---|
| `fetch(name)` | The folder of a model, after downloading what is missing |
| `cached(name)` | The folder if the model is completely there. Never uses the network |
| `config(name)` | Only the small files, to see what a model is before downloading it |
| `options().file(name, "x.gguf")` | One GGUF file with all of its parts |
| `options().files(name, &["x.gguf", "y.gguf"])` | Several of them at once |
| `options().remove(name, Part::All)` | Deletes a model from the cache, except files that another version needs |
| `options()` | All of these with other settings |

```rust,no_run
fn main() -> hf::Result<()> {
    let folder = hf::options()
        .cache("/data/models")
        .progress(|progress| eprintln!("{progress}"))
        .fetch("openai/gpt-oss-20b")?;
    println!("{}", folder.display());
    Ok(())
}
```

If a download stops, the next call continues with the first file that is not
finished. If another program is downloading the same model, `hf` waits for it.
`options().stop_when(|| ...)` stops a download from another thread.

The functions return when they are done. They also work when called from async code,
but there they belong in a blocking task.

## Names

| Name | Meaning |
|---|---|
| `Qwen/Qwen3-0.6B` | The newest version |
| `Qwen/Qwen3-0.6B@main` | A branch, a tag or a commit |
| `hf://Qwen/Qwen3-0.6B@main` | The same, in [the official form][uris] |
| `https://huggingface.co/Qwen/Qwen3-0.6B/tree/main` | The address of its page |

A `/` in a version is written as `%2F`, except in `refs/pr/3`.

Models can change after they were published. A program that has to do the same thing
every time should use the full commit, 40 characters long. A commit never changes,
and once it is in the cache it needs no network.

For any other version, `fetch` asks for the newest one each time. If Hugging Face
cannot be reached, it uses the copy in the cache.

[uris]: https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_uris

## Files

- Settings, tokenizers and chat templates: `*.json`, `*.jinja`, `*.model`,
  `merges.txt` and `tokenizer.jsonl`, without those in subfolders
- The weights: `model.safetensors`, or all files that `model.safetensors.index.json`
  names

Some models have only Mistral's own names for these files: `params.json`, and
`consolidated.safetensors` or its index. They are used if there is no `config.json`.

- A GGUF file, if you name one with `file`

Formats that can run code when they are opened, such as `.bin`, `.pt` and `.py`, are
never downloaded. A model without safetensors gives an error.

## Settings

These environment variables mean the same as in Python. What is set in code comes
first.

| Variable | Meaning |
|---|---|
| `HF_HOME` | The folder for everything. Default: `~/.cache/huggingface` |
| `HF_HUB_CACHE` | The folder of the models. Default: `$HF_HOME/hub` |
| `HF_TOKEN` | The access token, for models that need permission |
| `HF_TOKEN_PATH` | The file with the token. Default: `$HF_HOME/token` |
| `HF_HUB_DISABLE_IMPLICIT_TOKEN` | `1` sends no token |
| `HF_HUB_OFFLINE` | `1` turns the network off |
| `HF_ENDPOINT` | Another server, such as a mirror |

`XDG_CACHE_HOME`, `HUGGINGFACE_HUB_CACHE` and `TRANSFORMERS_OFFLINE` work too.

`hf auth login` from the Python tools saves a token where `hf` finds it.

## Test

```sh
cargo test
```

The tests use a small server on your own computer and need no internet.
[`fetch`](examples/fetch.rs) downloads a real model:

```sh
cargo run --release --example fetch -- Qwen/Qwen3-0.6B
```

## License

[MIT](./LICENSE)
