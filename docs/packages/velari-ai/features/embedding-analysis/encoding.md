# Encoding text

How to choose between the `SentenceTransformer` encode methods. Checked against `sentence-transformers` 6.2.0.

## Which method

| What you are encoding | Method | `EmbeddingObjective` |
|---|---|---|
| Texts compared with each other, or clustered | `encode` | `SYMMETRIC` |
| A search question | `encode_query` | `QUERY` |
| A record to be retrieved | `encode_document` | `DOCUMENT` |

`encode_query` and `encode_document` are `encode` with two defaults changed: they set the task, and they apply the model's matching prompt if it defines one (`query`, or the first of `document`, `passage`, `corpus`).

This matters for models trained with prompts, such as `embeddinggemma-2`: plain `encode` skips them. Some models also route queries and documents through different sub-networks, chosen by the task. A model with neither gives the same vectors all three ways. If a model expects a prefix but ships none (check its model card), pass it with `prompt=`. Inspect the built-in ones with `model.prompts`.

## In this repo

Use the shared client, which picks the method from the objective:

```python
client = SentenceTransformerClient("google/embeddinggemma-2", max_seq_length=8192)
docs   = client.embed(answers, EmbeddingObjective.DOCUMENT).to_array()
query  = client.embed(["How can I get my money back?"], EmbeddingObjective.QUERY).to_array()
scores = docs @ query[0]    # cosine similarity: the client normalizes by default
```

## Token limits

`client.token_report(texts)` shows each text's token count and whether `embed` would cut it off. `embeddinggemma-2` defines no limit of its own, so pass `max_seq_length`; without it, reading `client.max_seq_length` raises `ValueError`.
