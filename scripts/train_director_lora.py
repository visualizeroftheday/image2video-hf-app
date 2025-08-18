# scripts/train_director_lora.py
from __future__ import annotations
import os
from datasets import load_dataset
from transformers import AutoTokenizer, TrainingArguments, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

# ENV:
# BASE_MODEL (e.g., "mistralai/Mistral-7B-v0.3" or "Qwen/Qwen2.5-7B")
# DATA_PATH  (jsonl with {"brief":..., "style":..., "num":..., "prompts": "line1\nline2\n..."})
base = os.environ.get("BASE_MODEL", "mistralai/Mistral-7B-v0.3")
data_path = os.environ.get("DATA_PATH", "data/director_train.jsonl")
out_dir = os.environ.get("OUT_DIR", "director-lora")

tok = AutoTokenizer.from_pretrained(base, use_fast=True)
tok.pad_token = tok.eos_token

def format_example(ex):
    # simple supervised format: input brief -> output prompts
    inp = (f"Write {ex['num']} short image prompts (<=12 words) in a {ex['style']} style "
           f"to visualize: {ex['brief']}.\nReturn only the prompts, one per line.")
    out = ex["prompts"]
    return {"text": f"### Instruction:\n{inp}\n\n### Response:\n{out}"}

ds = load_dataset("json", data_files=data_path)["train"].map(format_example)

model = AutoModelForCausalLM.from_pretrained(base, device_map="auto")
model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj","k_proj","v_proj","o_proj"]))

args = TrainingArguments(
    output_dir=out_dir,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    learning_rate=1e-4,
    num_train_epochs=3,
    fp16=True,
    logging_steps=10,
    save_steps=500,
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tok,
    train_dataset=ds,
    dataset_text_field="text",
    args=args,
    packing=False,
)
trainer.train()
trainer.save_model(out_dir)
tok.save_pretrained(out_dir
