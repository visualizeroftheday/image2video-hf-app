# src/director/model.py
from __future__ import annotations
import os
from typing import List
from transformers import (
    AutoConfig, AutoTokenizer,
    AutoModelForCausalLM, AutoModelForSeq2SeqLM,
    pipeline
)

def build_director(model_id: str, cache_dir: str | None = None, device_map: str = "auto"):
    """
    Build a text model with **no moderation layer**.
    Works with encoder-decoder (T5/FLAN) and causal LMs (Mistral/Llama/etc).
    """
    cfg = AutoConfig.from_pretrained(model_id, cache_dir=cache_dir)
    tok = AutoTokenizer.from_pretrained(model_id, cache_dir=cache_dir, use_fast=True)
    if getattr(cfg, "is_encoder_decoder", False):
        model = AutoModelForSeq2SeqLM.from_pretrained(model_id, cache_dir=cache_dir, device_map=device_map)
        task = "text2text-generation"
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, cache_dir=cache_dir, device_map=device_map)
        task = "text-generation"
    return pipeline(task, model=model, tokenizer=tok, device_map=device_map)

def draft_storyboard(
    director_pipe,
    brief: str,
    num_scenes: int = 4,
    style: str = "cinematic",
    max_new_tokens: int = 160,
    temperature: float = 0.9,
    top_p: float = 0.9,
) -> List[str]:
    """
    Returns a list of short scene prompts (no numbering).
    """
    prompt = (
        f"Write {num_scenes} short, vivid image prompts (<= 12 words each), "
        f"in a {style} style, to visualize a video about: {brief}.\n"
        "Return ONLY the prompts, one per line. No numbering or extra text."
    )
    kwargs = dict(max_new_tokens=max_new_tokens)
    # sampling controls are respected by causal LMs; seq2seq may ignore temperature/top_p
    if director_pipe.task == "text-generation":
        kwargs.update(dict(do_sample=True, temperature=temperature, top_p=top_p))

    text = director_pipe(prompt, **kwargs)[0]["generated_text"]
    lines = [ln.strip(" -•\t").strip() for ln in text.splitlines() if ln.strip()]
    return lines[:num_scenes]
