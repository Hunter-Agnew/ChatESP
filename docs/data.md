# Data provenance and release scope

The original experiment explored ESP documentation, project files, research papers and lecture transcripts. The submitted notebook selected only the synthetic dataset for its final merge. The project report describes generating instruction triples from reference material with larger language models and manually reviewing examples.

The recovered JSON contains no per-row record of the source, license or generator. These materials do not establish redistribution rights for the whole corpus. This release omits that file, the source materials, the original notebook, saved model outputs, account identifiers and checkpoints. The eight bundled examples were written separately for this demonstration. They cover general architecture concepts and do not certify behavior for any ESP version.

### Audit of the original file

| Property | Count |
| --- | ---: |
| Records | 5,346 |
| Exact duplicate rows beyond the first | 28 |
| Unique rows | 5,318 |
| Normalized prompts | 5,287 |
| Records with a nonempty input | 3 |
| Training / validation rows | 4,786 / 532 |

### Supply your own data

Use a UTF-8 JSON array with exactly three string fields in each object. Only input can be blank. Put files outside the checkout. Use material you have permission to process for the intended task.

```json
[
  {"instruction":"How long is one cycle?","input":"Clock frequency is 100 MHz.","output":"One cycle takes 10 ns."},
  {"instruction":"What does FIFO mean?","input":"","output":"First in, first out."}
]
```

Audit, evaluation and training require at least two distinct prompt groups. The audit prints aggregate counts. The ask command prints text from the supplied records. Keep private answers out of public logs.

### Distribution boundaries

Model users obtain [Llama 3.2 3B Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) separately under its applicable terms. Check the [model license](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/blob/main/LICENSE.txt) before distributing any weights or derivatives. This repository does not convey rights to third-party materials.
