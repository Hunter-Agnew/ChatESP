# Research notes

## What changed after the Columbia experiment?

The original Colab workflow used a time-based seed. It split individual records and sampled 512 validation examples. The tokenizer copied non-padding token IDs to labels, so loss included the question. Repeated prompts could also appear on both sides of the split.

The current pipeline removes identical triples, groups prompts after case folding and whitespace normalization, and assigns approximately 10% of groups to validation using SHA-256 and seed 42. Equivalent paraphrases can still cross the boundary. Training masks the user and template prefix, masks padding, and skips examples longer than 512 tokens instead of cutting off answers. Split counts precede token filtering.

## Historical results

| Source | Measurement |
| --- | --- |
| Hunter Agnew, *ChatESP*, Columbia University, May 2025, assessment section | Mean base validation loss 4.45 across five runs, tuned validation loss 2.38 |
| Saved training cell in the May 2025 notebook | 4,811 training rows, 512 validation rows, final loss 2.5994 |
| Final report, abstract and project milestones | Throughput rose from 0.53 to 1.40 iterations per second |
| Final presentation | Rounded loss values near 4.4 before tuning and 2.4 for tuned validation |

The paper and notebook do not identify a shared checkpoint and validation sample that would reconcile the two tuned values. Both are retained. The throughput ratio is descriptive. Hardware, batch size and sequence length need to be controlled for a speed comparison. The historical GPT comparison was qualitative. No accuracy ranking is claimed.

## New retrieval baseline

On the recovered private file, the evaluation indexed 4,786 training rows. All 532 validation prompts shared at least one indexed term. Mean answer token F1 was **0.2449**. Every validation answer was withheld from the index as part of its row, though identical answer strings can appear under other prompts.

The retriever uses BM25 with k1 = 1.2 and b = 0.75. It counts each query term once, omits a short list of common terms and resolves ties by file order. To score an answer, count shared alphanumeric tokens with multiplicity, double that count and divide by the combined token count. Average across rows, assigning zero to abstentions. Common words count toward this metric. A false answer can score well.

The bundled examples exercise the same implementation with only one validation row. They cannot reproduce the private-corpus score.

## How to assess answers next

Keep a separate set of expert-written questions with citations to versioned ESP documentation. For each question, blind the source of the base, adapter, retrieval and optional hosted answers. Have two reviewers classify correctness, unsupported claims and whether the response gives a usable next step. Record disagreements, GPU type, library versions, model revisions, input length and latency. Report failure examples alongside aggregate scores.
