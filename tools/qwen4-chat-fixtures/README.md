# Qwen4-35B-A3B chat fixtures (GitHub #802, #803)

What `crates/server/tests/qwen4_chat_http.rs` holds ignis's chat encoder to, in
`crates/server/tests/fixtures/qwen4_chat/`:

| File | What |
|------|------|
| `cases.json` | Conversations and the token ids the model's own encoder gives for them, and answers with what its parser reads from them. Its `reference` names the repository, the revision and the encoder's SHA-256. |
| `tokenizer.json` | The published tokenizer, reduced to the tokens those cases can need, with their published ids. |

The expected ids come from the published encoder and never from ignis: to add a
case, add it to `record.py` and record again.

## Record again

`record.py` **runs the model repository's `encoding_qwen4.py`**: ask the owner
first, and run it in a fresh virtual environment (`tiktoken==0.14.0`), from
outside the download folder. It refuses any file but the pinned one.

```
python -I -B record.py <download folder> <fixture folder>/cases.json
python reduce_tokenizer.py <download folder>/tokenizer-compat/tokenizer.json <fixture folder>
```

`qwen4_tok.py` is the reference tokenizer rebuilt from the published
`tiktoken.model`. `reduce_tokenizer.py` runs nothing that was downloaded.
