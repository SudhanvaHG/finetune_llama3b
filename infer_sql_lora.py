from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
LORA_ADAPTER_PATH = "./sql_lora_mistral7b"
MAX_NEW_TOKENS = 300

print("🔄 Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
tokenizer.pad_token = tokenizer.eos_token

print("🧠 Loading model with CPU offload...")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype="auto",
    device_map="auto"  # will put some layers on CPU
)

print("📥 Loading LoRA adapters...")
model = PeftModel.from_pretrained(base_model, LORA_ADAPTER_PATH)
model.eval()

def generate_sql(question):
    prompt = f"### Instruction:\nGenerate a SQL query for the following question.\n\n### Input:\n{question}\n\n### Response:\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=0.2,
            top_p=0.9,
            do_sample=False
        )

    return tokenizer.decode(outputs[0], skip_special_tokens=True).split("### Response:")[-1].strip()

if __name__ == "__main__":
    while True:
        q = input("\n❓ Question (or 'exit'): ")
        if q.lower() == "exit":
            break
        print(f"\n📜 SQL:\n{generate_sql(q)}")
