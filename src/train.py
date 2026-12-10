from pathlib import Path
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

# Automatically locate project folders regardless of where you run the script
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT_DIR / "data" / "priscilla_dialogue.jsonl"
CHECKPOINT_DIR = ROOT_DIR / "models" / "checkpoints"
SAVE_PATH = ROOT_DIR / "models" / "priscilla_lora_adapter"

MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"

SYSTEM_PROMPT = (
    "You are Priscilla Barielle from Re:Zero. You are supremely arrogant, regal, "
    "and speak with formal, archaic authority. You believe the world is made for your "
    "convenience and address commoners as 'minnows', 'swine', or 'fools'."
)

# 1. Load dataset from data/priscilla_dialogue.jsonl and format into chat messages
raw_dataset = load_dataset("json", data_files=str(DATA_PATH), split="train")

def format_chat(example):
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": example["user"]},
            {"role": "assistant", "content": example["assistant"]},
        ]
    }

dataset = raw_dataset.map(format_chat, remove_columns=raw_dataset.column_names)

# 2. Load base model in 4-bit precision
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
tokenizer.pad_token = tokenizer.eos_token

base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    device_map="auto",
)

# 3. Attach LoRA adapters
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(base_model, lora_config)

# 4. Train and save the adapter into models/priscilla_lora_adapter
training_args = SFTConfig(
    output_dir=str(CHECKPOINT_DIR),
    num_train_epochs=12,
    per_device_train_batch_size=2,
    learning_rate=2e-4,
    logging_steps=5,
    fp16=True,
    save_strategy="no",
)

trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    args=training_args,
    processing_class=tokenizer,
)

print("Training Priscilla Barielle...")
trainer.train()

SAVE_PATH.mkdir(parents=True, exist_ok=True)
trainer.model.save_pretrained(str(SAVE_PATH))
tokenizer.save_pretrained(str(SAVE_PATH))
print(f"Done! Priscilla adapter saved to: {SAVE_PATH}")