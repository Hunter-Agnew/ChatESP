# ChatESP

[![Verify ChatESP](https://github.com/Hunter-Agnew/ChatESP---Columbia-/actions/workflows/tests.yml/badge.svg)](https://github.com/Hunter-Agnew/ChatESP---Columbia-/actions/workflows/tests.yml) · [Research notes](docs/results.md) · [Training guide](docs/experiment.md) · [Data provenance](docs/data.md)

**When is a keyword search enough to answer an engineering question, and when is it worth fine-tuning a language model?**

I built ChatESP at Columbia University to help engineers learn [Embedded Scalable Platforms (ESP)](https://www.esp.cs.columbia.edu/), a framework for designing heterogeneous systems on a chip. My original experiment used 5,346 synthetic examples to fine-tune Llama 3.2 3B Instruct. This version adds a BM25 search baseline so you can inspect what a simpler approach gets right and where it fails.

![BM25 retrieves a stored answer. Llama generates answers with the LoRA adapter on and off.](docs/answer-paths.svg)

| Explore | Where to start |
| --- | --- |
| Run without a GPU | [Try the offline demo](#try-a-question-in-30-seconds) |
| Inspect the implementation | [Retrieval](chatesp/retrieval.py) · [Data splits](chatesp/data.py) · [QLoRA training](chatesp/models.py) |
| Check the evidence | [Benchmark questions](chatesp/benchmark.py) · [Adapter tests](tests/test_model.py) · [Historical results](docs/results.md) |

## Try a question in 30 seconds

From the repository root with Python 3.11 or 3.12, run these commands offline. No installation, account or GPU is required.

```bash
python -m chatesp ask "How do I measure accelerator speedup?"
python -m chatesp benchmark
python -m chatesp audit
python -m unittest -v
```

**Matched question** · How should I measure accelerator speedup?

> Time the same workload on the CPU and the accelerator. Divide CPU elapsed time by accelerator elapsed time, including transfers and setup. Verify that both paths return the same result.

The demo searches [eight original examples](chatesp/demo.json). Try “What causes backpressure?” or “How does DMA help?” A query with no indexed terms returns a null match. A single shared word can still produce a weak match, so check the displayed question before using the answer.

### A failure you can reproduce

The retriever passed **13 of 14** [handwritten checks](chatesp/benchmark.py), including two unrelated questions where it correctly abstained. It missed “What is the delay for a single operation?” because none of the indexed terms matched. Adding “latency” retrieves the intended answer. This small diagnostic illustrates a vocabulary gap that a generative model might address.

## How the experiment works

```mermaid
flowchart TD
    A["Instruction records"] --> B["Validate and remove exact duplicates"]
    B --> C["Group by normalized prompt"]
    C --> D["Training split"]
    C --> E["Held-out questions"]
    D --> F["BM25 prompt index"]
    E --> F
    F --> G["Answer token overlap"]
    D --> H["Mask prompts and padding"]
    H --> I["Train 4-bit Llama with LoRA"]
    E --> J["Measure answer loss"]
    I --> J
    I --> K["Compare adapter on and off"]
```

The [retriever](chatesp/retrieval.py) indexes questions only. The [training path](chatesp/models.py) learns from answer tokens. For a qualitative comparison, the same local model answers a question twice with its adapter disabled and enabled. A separate, opt-in command sends one prompt to a hosted model.

## What the numbers show

| Experiment | Observation | Interpretation |
| --- | ---: | --- |
| Data audit | 5,346 records → 5,318 unique rows | Some distinct answers share a question |
| Held-out retrieval | 0.2449 mean token F1 on 532 rows | Measures wording overlap with the reference answer |
| 2025 Colab study | 0.53 → 1.40 iterations/s | Reported training throughput, about 2.64× |
| 2025 validation | 2.38 in the paper, 2.60 in the saved run | Historical measurements with different recorded values |

The historical runs used a different loss definition. [Research notes](docs/results.md) explain why these numbers cannot establish factual accuracy or predict the new pipeline’s loss.

## What you can reproduce

| Command | Required resources |
| --- | --- |
| `audit`, `ask`, `benchmark`, `evaluate` | Python and the included examples or your own JSON |
| `train`, `compare` | Optional model dependencies, approved base-model access and a CUDA GPU |
| `hosted` | Optional OpenAI SDK, an API key and paid API access |

The release includes code and a small teaching dataset. The original training corpus and trained weights are excluded. The CPU tests use a tiny, randomly initialized Llama to check the training loop, adapter persistence and reload. Full-scale GPU training and live hosted inference remain unverified for this version.

**[Hunter Agnew](https://github.com/Hunter-Agnew)** · Columbia University · Embedded Scalable Platforms · Spring 2025
Independent implementation based on my graduate project. No institutional endorsement is implied.
