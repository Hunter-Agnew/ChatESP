# ChatESP

**Can an engineer find the right answer without knowing the technical term?**

For my graduate project at Columbia, I adapted a language model to answer questions about a platform engineers use to design computer chips. I also built a search tool that looks up previously answered questions.

## One word changed the result

I asked the search tool the same question two ways.

| Question | Search result |
| --- | --- |
| What is the **delay** for a single operation? | No match |
| What is the **latency** for a single operation? | Found the definition and explained how it differs from throughput |

A beginner might know only the word *delay*. This was the one miss in **14 search tests**. To find out whether the language model handles the wording better, we’d need to test its answers separately.

[See how the two approaches work](docs/answer-paths.svg) · [Read the results](#what-the-numbers-show) · [Try the search demo](#try-a-question-in-30-seconds)

## Try a question in 30 seconds

From the repository folder, run these commands with Python 3.11 or 3.12. The search demo runs offline without installing packages, downloading a model or using an API key.

```bash
python -m chatesp ask "What is the delay for a single operation?"
python -m chatesp ask "What is the latency for a single operation?"
```

The first command returns `"match": null`. The second finds “What is the difference between latency and throughput?” and returns this saved answer.

> Latency measures the time for one operation. Throughput counts operations completed per unit time. Pipelining can improve throughput while leaving latency unchanged.

## What I built at Columbia

[Embedded Scalable Platforms (ESP)](https://www.esp.cs.columbia.edu/) is a framework for combining processors, memory and specialized hardware on a single chip. I wanted to make its technical documentation easier for new users to navigate.

For my 2025 graduate project, I used a collection of **5,346 synthetic question-and-answer examples** to adapt an existing language model, Llama 3.2 3B Instruct. Synthetic means the examples were generated rather than collected from real support conversations.

I used **QLoRA** to fit the work into limited GPU memory. The base model’s weights, the numbers that control its predictions, stay fixed. Storing them in a compact 4-bit format saves memory. Training adjusts a small set of additional weights called an *adapter*. Switching the adapter off gives a useful comparison with the original model.

## How the public version works

[![Verify ChatESP](https://github.com/Hunter-Agnew/ChatESP/actions/workflows/tests.yml/badge.svg)](https://github.com/Hunter-Agnew/ChatESP/actions/workflows/tests.yml) · [Research notes](docs/results.md) · [Training guide](docs/experiment.md) · [Data provenance](docs/data.md)

![Two paths for the same question. Search returns a stored answer. The language model generates responses with its adapter off and on.](docs/answer-paths.svg)

| Path | What happens | What to look for |
| --- | --- | --- |
| [Search](chatesp/retrieval.py) | BM25 ranks stored questions by shared words, giving more weight to uncommon terms. | Check which question matched. One shared word can give a misleading result. |
| [Training](chatesp/models.py) | The model learns to predict the answer one piece of text at a time. The scoring ignores the question and padding. | Check whether the adapter improves answers on unfamiliar questions. |
| [Comparison](docs/experiment.md) | The same model answers twice, with the adapter off and on. | Check both answers against the documentation. A fluent answer can still be wrong. |

The [data preparation code](chatesp/data.py) removes exact duplicates and keeps repeated questions together when splitting training and evaluation data. This prevents the same normalized question from appearing on both sides. Different phrasings of the same idea can still slip through.

## What the numbers show

**Public demo.** The search passed **13 of 14** [handwritten checks](chatesp/benchmark.py) using [eight sample answers](chatesp/demo.json). Twelve checks ask for a specific match and two expect no match. The “delay” example is the one miss. This small test checks retrieval behavior. It tells us nothing about Llama’s factual accuracy.

<details>
<summary>What did the original training and later search evaluation measure?</summary>


| Measurement | What it means |
| --- | --- |
| 0.53 → 1.40 training iterations per second | The 2025 report recorded about 2.64 times as many training steps per second. This measures training speed only. |
| Validation loss of 2.38 in the paper and 2.60 in the saved run | Loss measures how surprising the expected text was to the model. Lower is better under the same scoring rules. The records don’t establish why the two values differ. |
| 0.2449 average token F1 on 532 held-out examples | After removing 28 repeated rows, the new search was evaluated on part of the private collection. This score measures how much wording the retrieved and reference answers share. |

The original notebook scored the question as well as the answer. The public implementation scores the answer portion only, so its loss cannot be directly compared with the old figures. See the [research notes](docs/results.md) for the full breakdown.

</details>

## Design decisions & FAQ

<details>
<summary>Why start with an existing language model?</summary>

The goal was to teach a model how to answer questions about ESP. Llama already understood general language and could follow instructions. Starting there let me spend the limited GPU time on examples specific to chip design.

</details>

<details>
<summary>Why use QLoRA?</summary>

GPU memory has to hold the model and the information needed to update it. QLoRA stores the original model compactly and only updates a small adapter. That also makes it easy to switch the adapter off and see what the original model could answer on its own.

</details>

<details>
<summary>Why compare the model with keyword search?</summary>

If a saved answer already covers the question, search can return it in full on a laptop. The interesting test is what happens when someone says *delay* instead of *latency*. Can the model recover the intended meaning and still get the technical details right?

</details>

<details>
<summary>How do you know whether fine-tuning helped?</summary>

That’s still an open question. The 13 of 14 result measures search alone. I’d give search, the original model and the tuned model the same new questions. Reviewers would check each answer against the ESP documentation without knowing which system produced it.

</details>

<details>
<summary>What can go wrong with synthetic training data?</summary>

Generated examples can repeat the same mistake or phrase questions more consistently than real users do. Two near-identical questions can also land on opposite sides of the training and evaluation split. That can make a model look better at handling unfamiliar questions than it really is.

</details>

<details>
<summary>What would it take to use this with real users?</summary>

I’d start with questions from new ESP users and collect a verified source for each answer. Before a rollout, I’d test whether the assistant can cite the right passage, flag questions the documentation doesn’t cover and avoid giving outdated instructions when ESP changes.

</details>

## Run the checks

```bash
python -m chatesp benchmark
python -m chatesp audit
python -m unittest -v
```

The first command shows every expected and actual match. The second counts records and reports the split. The third runs the tests available in your environment.

## What you can reproduce

| Command | Required resources |
| --- | --- |
| `audit`, `ask`, `benchmark`, `evaluate` | Python and the included examples or your own JSON |
| `train`, `compare` | Optional model dependencies, approved base-model access and a CUDA GPU |
| `hosted` | Optional OpenAI SDK, an API key and paid API access |

The release includes code and a small teaching dataset. The original training corpus and trained weights are excluded. The CPU tests use a tiny, randomly initialized Llama to check the training loop, adapter persistence and reload. Full-scale GPU training and live hosted inference remain unverified for this version.

**[Hunter Agnew](https://github.com/Hunter-Agnew)** · Columbia University · Embedded Scalable Platforms · Spring 2025

Independent implementation based on my graduate project. No institutional endorsement is implied.
