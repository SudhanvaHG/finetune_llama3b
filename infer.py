# infer.py
import torch
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import readline # optional, for better input experience

def main():
    """
    Main function to load the model and run inference in a loop.
    """
    parser = argparse.ArgumentParser(description="Run inference with a fine-tuned LoRA model.")
    parser.add_argument("--base_model_id", type=str, default="unsloth/llama-3.2-3b-instruct",
                        help="The base model ID from Hugging Face.")
    parser.add_argument("--adapter_path", type=str, default="./sql_lora_llama3.2_3b",
                        help="Path to the trained LoRA adapters.")
    parser.add_argument("--system_prompt", type=str,
                        default="You are an assistant that writes strictly valid SQL for our building-data schema. "
                                "Return ONLY the SQL query—no commentary.",
                        help="The system prompt to use for generation.")
    args = parser.parse_args()

    # --- Device Setup ---
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Using device: {device}")

    # --- Model & Tokenizer Loading ---
    print("Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_id,
        torch_dtype=torch.float16, # Use float16 for MPS
        low_cpu_mem_usage=True,
    )

    print(f"Loading LoRA adapters from {args.adapter_path}...")
    # Load the fine-tuned model by merging the adapters into the base model
    model = PeftModel.from_pretrained(base_model, args.adapter_path)
    
    # It's crucial to load the tokenizer from the adapter path
    tokenizer = AutoTokenizer.from_pretrained(args.adapter_path)

    # --- Prepare Model for Inference ---
    model = model.to(device)
    model.eval() # Set the model to evaluation mode

    print("\n✅ Model loaded successfully. Ready for inference.")
    print("Enter your question to generate an SQL query. Type 'quit' or 'exit' to end.")

    # --- Inference Loop ---
    while True:
        try:
            user_question = input("\nQuestion > ")
            if user_question.lower() in ["quit", "exit"]:
                break
            
            # --- 1. Format the Prompt ---
            # The prompt format must exactly match the one used during training.
            messages = [
                {"role": "system", "content": args.system_prompt},
                {"role": "user", "content": user_question},
            ]
            
            # --- 2. Tokenize the Input ---
            inputs = tokenizer.apply_chat_template(
                messages,
                add_generation_prompt=True,
                return_tensors="pt"
            ).to(device)

            # --- 3. Generate the Output ---
            # Use torch.no_grad() for inference to save memory and improve speed
            with torch.no_grad():
                outputs = model.generate(
                    input_ids=inputs,
                    max_new_tokens=256,
                    do_sample=True,
                    temperature=0.1, # Lower temperature for more deterministic, less "creative" output
                    top_p=0.9,
                    pad_token_id=tokenizer.eos_token_id
                )
            
            # --- 4. Decode and Print the Response ---
            # Slice the output to only get the newly generated tokens
            response_tokens = outputs[0][len(inputs[0]):]
            response_text = tokenizer.decode(response_tokens, skip_special_tokens=True)
            
            print("\n--- Generated SQL ---")
            print(response_text)
            print("---------------------")

        except KeyboardInterrupt:
            print("\nExiting...")
            break

if __name__ == "__main__":
    main()