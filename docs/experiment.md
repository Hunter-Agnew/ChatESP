# Running an experiment

Use Python 3.12 on Linux for the tested CPU path. Run commands from the repository root. Replace the example path with a dataset you control.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m chatesp audit --data ../questions.json
python -m chatesp evaluate --data ../questions.json
python -m chatesp ask --data ../questions.json "How does DMA help?"
```

### Local QLoRA

Use a CUDA-compatible installation of PyTorch 2.16.0 and a GPU with enough memory for the model, optimizer and activations. Obtain access to the [base model](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) and set HF_TOKEN through your local secret manager. The first run downloads model files. The optional dependencies pin the primary libraries. Transitive packages and the upstream model revision can change.

```bash
python -m pip install '.[model]'
python -m pip check
python -m unittest -v
python -m chatesp train --data ../questions.json --out runs/check --steps 1
python -m chatesp train --data ../questions.json --out runs/full
python -m chatesp compare --adapter runs/full "When can DMA make a transfer slower?"
```

Use a fresh output directory each time. The one-step check still evaluates the validation split. Full training uses three epochs, learning rate 0.00003, one example per device and eight accumulation steps on one GPU. The base model uses NF4 with BF16 where available and FP16 otherwise. LoRA uses rank 8, alpha 32, dropout 0.05 and the query, key, value and output attention projections. The final adapter, tokenizer and evaluation metrics go to the chosen directory. Only load trusted adapters.

Compare uses greedy decoding, a 160-token generation limit and a single model in memory. It returns only the generated continuation. The original notebook used separately loaded models and sampling. No original adapter is bundled.

### Optional hosted comparison

Only this command sends the supplied question to OpenAI. Use a non-sensitive prompt. API charges can apply. Set OPENAI_API_KEY and OPENAI_MODEL outside the repository using an account and model you are authorized to use.

```bash
python -m pip install '.[hosted]'
python -m chatesp hosted --model "$OPENAI_MODEL" "When can DMA make a transfer slower?"
```

The [Responses API](https://developers.openai.com/api/docs/guides/text) request sets store to false and caps output at 350 tokens. It sends no dataset or prior conversation. It replaces the old assistant and thread setup. Generation settings differ by provider, so treat this comparison as qualitative.

### Tests

The standard library suite runs without extra dependencies. With the model extra installed, two additional CPU tests use random weights and a small local tokenizer. They exercise a LoRA update, compare enabled and disabled adapter outputs, reload the adapter and run one Trainer step with evaluation. They bypass the gated download and CUDA quantization. The hosted contract test uses a mock client.

### Public retrieval checks

Run `python -m chatesp benchmark` for 12 paraphrases and two unrelated questions. Each check compares the returned question with a hand-selected target or a null match. The fixture is public and intentionally small. Use it for regression checks. The separate `evaluate` command scores answer overlap on the grouped holdout from a supplied file. With only the eight demo rows its single held-out prompt has no match.

The hosted extra also enables an SDK test that intercepts HTTP in memory and checks the serialized request and response.
