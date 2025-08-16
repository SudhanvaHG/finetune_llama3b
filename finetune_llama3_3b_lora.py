# finetune_llama3.2_3b_lora.py
# LoRA fine-tuning for LLaMA 3.2 3B Instruct on Apple Silicon (MPS) — no bitsandbytes required.

import os
import math
import json
import argparse
from dataclasses import dataclass
from typing import List, Dict

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
)

from peft import (
    LoraConfig,
    get_peft_model,
)

# CHANGED: Updated to the correct Llama 3.2 3B Instruct model identifier
DEFAULT_MODEL = "unsloth/llama-3.2-3b-instruct"

SYSTEM_PROMPT = (
    "You are an assistant that writes strictly valid SQL for our building-data schema. "
    "Return ONLY the SQL query—no commentary."
)


def is_mps():
    return torch.backends.mps.is_available()


# ---------- Dataset ----------
class SQLJsonlDataset(Dataset):
    """
    Expects JSONL with fields: instruction, input, output
    """
    def __init__(self, path: str, tokenizer: AutoTokenizer, max_len: int = 1024):
        self.examples: List[Dict] = []
        self.tokenizer = tokenizer
        self.max_len = max_len

        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                ex = json.loads(line)
                instr = ex.get("instruction", "").strip()
                inp = ex.get("input", "").strip()
                out = ex.get("output", "").strip()
                if not inp or not out:
                    # skip empty lines silently
                    continue

                # Build chat-style messages; LLaMA-3.2 tokens support chat templates
                user_content = f"{instr}\n\nQuestion:\n{inp}".strip()
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content},
                    {"role": "assistant", "content": out},
                ]

                # Use the tokenizer's chat template to build training text
                text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False
                )

                enc = self.tokenizer(
                    text,
                    truncation=True,
                    max_length=self.max_len,
                    padding="max_length",
                    return_tensors="pt",
                )
                enc = {k: v.squeeze(0) for k, v in enc.items()}
                enc["labels"] = enc["input_ids"].clone()
                self.examples.append(enc)

        if not self.examples:
            raise ValueError("Dataset is empty after cleaning. Check your JSONL file.")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        return self.examples[idx]


# Simple collator: items are already tokenized to max_length
@dataclass
class SimpleCollator:
    def __call__(self, batch):
        keys = batch[0].keys()
        out = {}
        for k in keys:
            out[k] = torch.stack([b[k] for b in batch], dim=0)
        return out


def main():
    # CHANGED: Updated description and default values
    parser = argparse.ArgumentParser(description="LoRA fine-tune LLaMA-3.2 3B on macOS (MPS).")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--hf_token", type=str, required=True, help="Your Hugging Face token")
    parser.add_argument("--train_file", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="./sql_lora_llama3.2_3b")
    parser.add_argument("--max_seq_len", type=int, default=1024)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--grad_accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--logging_steps", type=int, default=10)
    parser.add_argument("--save_strategy", type=str, default="epoch")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    device = "mps" if is_mps() else "cpu"
    print(f"Using device: {device}")

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        token=args.hf_token,
        use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Model (3B fits in MPS easily)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        token=args.hf_token,
        torch_dtype=torch.float16 if device == "mps" else torch.float32,
        low_cpu_mem_usage=True)
    
    model.to(device)

    # (Optional) gradient checkpointing — off by default for MPS stability
    # model.gradient_checkpointing_enable()
    model.config.use_cache = False  # required when gradient ckpt is enabled; harmless otherwise

    # LoRA config
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Dataset
    train_ds = SQLJsonlDataset(args.train_file, tokenizer, max_len=args.max_seq_len)
    collator = SimpleCollator()

    steps_per_epoch = math.ceil(len(train_ds) / (args.batch_size * args.grad_accum))
    warmup_steps = int(args.warmup_ratio * steps_per_epoch * args.epochs)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        logging_steps=args.logging_steps,
        save_strategy=args.save_strategy,
        report_to="none",
        # Mixed precision flags OFF on MPS
        fp16=False,
        bf16=False,
        dataloader_pin_memory=False,
        optim="adamw_torch",
        seed=args.seed,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=collator,
        tokenizer=tokenizer,
    )

    print("Starting training…")
    trainer.train()

    print("Saving LoRA adapters & tokenizer…")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"✅ Done. Adapters saved to: {args.output_dir}")


if __name__ == "__main__":
    main()