from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# PeftModel loads our saved Priscilla LoRA adapter and attaches it back onto the base model
from peft import PeftModel


# --- PATH & SAFETY CHECK ---
ROOT_DIR = Path(__file__).resolve().parent.parent
ADAPTER_PATH = ROOT_DIR / "models" / "priscilla_lora_adapter"
BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"  # Must match the exact base model used in train.py

# Stops immediately with a clear message if you try to chat before training the model
if not ADAPTER_PATH.exists():
    raise FileNotFoundError(
        f"Could not find trained adapter at {ADAPTER_PATH}. Run 'python src/train.py' first!"
    )


# --- 1. LOAD BASE MODEL ---
# Uses the same 4-bit compression so chatting uses minimal GPU memory
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(str(ADAPTER_PATH))
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_config,
    device_map="auto",
)


# --- 2. ATTACH TRAINED PRISCILLA ADAPTER ---
# Combines the general intelligence of Qwen2.5 with Priscilla's learned speech patterns
model = PeftModel.from_pretrained(base_model, str(ADAPTER_PATH))
# Switches the model from "training mode" to "evaluation/inference mode" (disables dropout for consistent replies)
model.eval()


# --- 3. INITIALIZE MEMORY (CHAT HISTORY) ---
# LLMs have no built-in memory between messages. We store the entire conversation in this Python list
# and feed it back to the model every turn so Priscilla remembers what you just said.
chat_history = [
    {
        "role": "system",
        "content": (
            "You are Priscilla Barielle from Re:Zero. You are supremely arrogant, regal, "
            "and speak with formal, archaic authority. You believe the world is made for your "
            "convenience and address commoners as 'minnows', 'swine', or 'fools'."
        ),
    }
]

print("\n--- Priscilla Barielle has entered the room (type 'quit' to exit) ---\n")

# --- 4. INTERACTIVE CHAT LOOP ---
while True:
    user_input = input("You: ")
    if user_input.lower() in ["quit", "exit"]:
        break

    # Adds your new message to the conversation history
    chat_history.append({"role": "user", "content": user_input})

    # Formats the list of dictionaries into the exact special string tags Qwen2.5 expects,
    # and adds the '<|im_start|>assistant' prompt at the end so the AI knows it's Priscilla's turn to speak
    prompt_text = tokenizer.apply_chat_template(
        chat_history,
        tokenize=False,
        add_generation_prompt=True,
    )
    # Converts the text into PyTorch tensors (number arrays) and moves them to the GPU ('cuda')
    inputs = tokenizer(prompt_text, return_tensors="pt").to("cuda")

    # torch.no_grad() tells PyTorch not to track math gradients since we aren't training—makes replies much faster
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=150,       # Caps her reply at ~110 words so she stays sharp and doesn't ramble
            temperature=0.75,         # Controls creativity: 0.0 is rigid/repetitive, 1.0+ is wild; 0.75 gives natural regal flair
            top_p=0.9,                # Nucleus sampling: restricts word choices to the top 90% most logical next words
            repetition_penalty=1.15,  # Penalizes words she just used so she doesn't repeat "minnow" 4 times in one sentence
        )

    # 'outputs[0]' contains BOTH your input prompt and her new reply.
    # Slicing from inputs["input_ids"].shape[1]: cuts off the prompt so we only print Priscilla's new words.
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    reply = tokenizer.decode(new_tokens, skip_special_tokens=True)

    print(f"\nPriscilla: {reply}\n")

    # Appends Priscilla's reply to memory so she remembers what she said on the next turn
    chat_history.append({"role": "assistant", "content": reply})