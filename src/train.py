# os lets us set offline flags BEFORE importing Hugging Face libraries so they never hit rate limits
import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

# pathlib lets us build file paths that work identically on Windows, Mac, and Linux/Colab
from pathlib import Path

# PyTorch is the core deep learning math engine that runs calculations on your GPU
import torch

# load_dataset reads our JSONL file cleanly into a format Hugging Face trainers understand
from datasets import load_dataset

# AutoModelForCausalLM loads text-generation AI brains; AutoTokenizer converts words to numbers;
# BitsAndBytesConfig shrinks the AI model into 4-bit precision so it doesn't crash your GPU memory
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# LoraConfig & get_peft_model attach lightweight trainable "sticky notes" (LoRA adapters)
# onto the frozen AI model so we only train ~1% of the parameters instead of the whole brain
from peft import LoraConfig, get_peft_model

# SFTTrainer & SFTConfig handle the Supervised Fine-Tuning loop (reading examples and updating weights)
from trl import SFTTrainer, SFTConfig


# --- PATH SETUP ---
# __file__ is this script (src/train.py). Going up two parents (.parent.parent) lands in 'priscilla-chatbot/'
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "priscilla_dialogue.jsonl"
CHECKPOINT_DIR = ROOT_DIR / "models" / "checkpoints"
SAVE_PATH = ROOT_DIR / "models" / "priscilla_lora_adapter"

# We use Qwen2.5-3B-Instruct because 3 billion parameters is small enough to train fast on a consumer GPU,
# yet smart enough to follow complex personality instructions without sounding robotic
MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

# The System Prompt acts as a permanent anchor during training so the model associates
# Priscilla's identity and rules with every single dialogue example it studies
SYSTEM_PROMPT = (
    "You are Priscilla Barielle from Re:Zero. You are supremely arrogant, regal, "
    "and speak with formal, archaic authority. You believe the world is made for your "
    "convenience and address commoners as 'minnows', 'swine', or 'fools'."
)


# --- 1. LOAD & FORMAT DATASET ---
# Reads data/priscilla_dialogue.jsonl line by line into a Hugging Face Dataset object
raw_dataset = load_dataset("json", data_files=str(DATA_PATH), split="train")

def format_chat(example):
    # Wrapping each pair in 'system', 'user', and 'assistant' teaches the model where human input ends
    # and where Priscilla's response begins.
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["user"]},
            {"role": "assistant", "content": example["assistant"]},
        ]
    }

# Applies format_chat() to every row and deletes the old raw 'user'/'assistant' columns
dataset = raw_dataset.map(format_chat, remove_columns=raw_dataset.column_names)


# --- 2. LOAD BASE MODEL IN 4-BIT (QLoRA) ---
# 4-bit NormalFloat ('nf4') compresses the model by ~75% while keeping almost all its intelligence.
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,  # Does active math in 16-bit for speed and stability
)

# Loads the cached vocabulary dictionary offline
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
tokenizer.pad_token = tokenizer.eos_token

# Loads the cached 3-billion-parameter brain onto your RTX 5070 without fetching remote Hub kernels
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
    local_files_only=True,
    use_kernels=False,
)


# --- 3. ATTACH LORA ADAPTERS ---
# Instead of modifying the frozen 3B base model, we inject tiny trainable matrices (LoRA)
lora_config = LoraConfig(
    r=16,                # Rank (size) of the adapter: 16 gives plenty of capacity to capture speech quirks
    lora_alpha=32,       # Scaling multiplier (usually 2x 'r'): controls how strongly the adapter influences the base model
    target_modules=[     # Attention layers that govern tone & style
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ],
    lora_dropout=0.05,   # Randomly turns off 5% of adapter connections during training to prevent overfitting
    bias="none",         # Skipping bias parameters saves memory and speeds up training
    task_type="CAUSAL_LM",  # Tells PEFT this is a standard next-word-prediction language model
)

# Wraps the frozen base model with our new trainable LoRA layers
model = get_peft_model(base_model, lora_config)


# --- 4. CONFIGURE & RUN TRAINING ---
training_args = SFTConfig(
    output_dir=str(CHECKPOINT_DIR),  # Where temporary progress files go
    num_train_epochs=12,             # How many times the AI reads the entire dataset
    per_device_train_batch_size=2,   # Processes 2 conversations at a time to keep GPU memory usage low
    learning_rate=2e-4,              # Step size for weight updates: 2e-4 is the proven sweet spot for QLoRA
    logging_steps=5,                 # Prints the training "loss" score every 5 steps so you can watch it learn
    fp16=True,                       # Uses 16-bit floating point math on the GPU for faster training
    save_strategy="no",              # Skips intermediate checkpoints; we save the final version below
    use_liger_kernel=False,          # Keeps training on standard Windows-compatible PyTorch kernels
)

# Combines the model, dataset, settings, and tokenizer into a single training manager
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=training_args,
    processing_class=tokenizer,
)

print("Training Priscilla Barielle...")
trainer.train()  # Starts the actual learning process!

# --- 5. SAVE TRAINED PERSONALITY ---
SAVE_PATH.mkdir(parents=True, exist_ok=True)
trainer.model.save_pretrained(str(SAVE_PATH))
tokenizer.save_pretrained(str(SAVE_PATH))
print(f"Done! Priscilla adapter saved to: {SAVE_PATH}")