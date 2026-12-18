"""Optional backends. No model download or API request occurs at import time."""

import os
from pathlib import Path

from .data import prompt, split

BASE = "meta-llama/Llama-3.2-3B-Instruct"


def encode(tokenizer, row, limit=512):
    user = [{"role": "user", "content": prompt(row)}]
    prefix = tokenizer.apply_chat_template(
        user, tokenize=True, return_dict=False, add_generation_prompt=True
    )
    full = tokenizer.apply_chat_template(
        user + [{"role": "assistant", "content": row["output"]}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=False,
    )
    if full[: len(prefix)] != prefix:
        raise ValueError("Chat template changed the user prefix")
    if len(full) > limit or len(full) <= len(prefix):
        return None
    return {
        "input_ids": full,
        "attention_mask": [1] * len(full),
        "labels": [-100] * len(prefix) + full[len(prefix) :],
    }


def lora():
    from peft import LoraConfig

    return LoraConfig(
        task_type="CAUSAL_LM",
        r=8,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )


def load_base():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise RuntimeError("Local 4-bit model requires a CUDA GPU")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.pad_token = tok.eos_token
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
    )
    model = AutoModelForCausalLM.from_pretrained(
        BASE,
        device_map={"": 0},
        quantization_config=quant,
        dtype=dtype,
        use_safetensors=True,
    )
    return model, tok


def train(rows, destination, steps=-1):
    import torch
    from peft import get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        DataCollatorForSeq2Seq,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    dest = Path(destination)
    if dest.exists():
        raise ValueError("Choose a new output directory")
    train_set, valid_set = split(rows)
    set_seed(42)
    model, tok = load_base()
    model.config.use_cache = False
    model = get_peft_model(prepare_model_for_kbit_training(model), lora())

    def prepare(part):
        result = [item for r in part if (item := encode(tok, r)) is not None]
        print(
            f"Encoded {len(result)} rows, excluded {len(part) - len(result)} outside token bounds"
        )
        if not result:
            raise ValueError("No usable records in split")
        return result

    bf16 = torch.cuda.is_bf16_supported()
    args = TrainingArguments(
        output_dir=str(dest),
        num_train_epochs=3,
        max_steps=steps,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        per_device_eval_batch_size=1,
        learning_rate=3e-5,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        logging_steps=10,
        seed=42,
        bf16=bf16,
        fp16=torch.cuda.is_available() and not bf16,
        prediction_loss_only=True,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=prepare(train_set),
        eval_dataset=prepare(valid_set),
        data_collator=DataCollatorForSeq2Seq(tok, label_pad_token_id=-100),
    )
    trainer.train()
    trainer.save_metrics("eval", trainer.evaluate())
    trainer.save_model(str(dest))
    tok.save_pretrained(str(dest))


def generate(model, tok, question):
    import torch

    ids = tok.apply_chat_template(
        [{"role": "user", "content": question}],
        tokenize=True,
        return_dict=False,
        add_generation_prompt=True,
        return_tensors="pt",
    ).to(model.device)
    model.eval()
    with torch.inference_mode():
        answer = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=160,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
        )
    return tok.decode(answer[0, ids.shape[1] :], skip_special_tokens=True).strip()


def compare(question, adapter):
    from peft import PeftModel

    model, tok = load_base()
    tuned = PeftModel.from_pretrained(model, str(Path(adapter).resolve()))
    with tuned.disable_adapter():
        base = generate(tuned, tok, question)
    return {"base": base, "adapter": generate(tuned, tok, question)}


def hosted(question, model, client=None):
    if client is None:
        from openai import OpenAI

        if not os.getenv("OPENAI_API_KEY"):
            raise ValueError("Set OPENAI_API_KEY for hosted comparison")
        client = OpenAI(timeout=45, max_retries=0)
    return client.responses.create(
        model=model, input=question, store=False, max_output_tokens=350
    ).output_text
