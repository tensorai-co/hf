# TODO

What is not done yet, and what does not belong here.

- [ ] Run the tests on a real Windows. So far they passed under Wine. There the cache
      has copies of the files, not links.
- [ ] Try a model that needs permission with a real token.
- [ ] Continue in the middle of a file after a stop. `hf-hub` 1.0 starts that file
      again.
- [ ] GGUF files, when the `gguf` library can read them. One repository often has the
      same model in many sizes, so a name has to say which one.

## What belongs in hf

| Not in `hf` | Where |
|---|---|
| Which models can run, and which versions were tested | `llm` |
| Reading weights and tokenizers | `safetensors`, `tokenizer` |
| Uploads, datasets, search | The official [`hf-hub`](https://github.com/huggingface/hf-hub) |

`hf` has no model names in its code. `hf-hub` is only used in `src/client.rs`, and is
not part of the public interface, so it can be updated or replaced.
