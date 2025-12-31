# trainer.py - SEAL "KNOWLEDGE INCORPORATION" (FUNDAMENTAL FIX)
# Strategy: Synthetic Data Generation (Self-QA) -> Fine-tuning
# Dataset: The-Welcomer/SEAL

import torch
import os
import json
import statistics
import shutil
import random
import ast
import re
from pathlib import Path
from collections import defaultdict
from datasets import Dataset, load_dataset
from unsloth import FastLanguageModel
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
from trl import SFTConfig, SFTTrainer
from openai import OpenAI
from unsloth.chat_templates import get_chat_template
from dotenv import load_dotenv

load_dotenv()

# ══════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════

MODEL_NAME = "unsloth/Qwen3-4B-Instruct-2507"
OUTPUT_DIR = Path("results_seal_fundamental")

# Grading Config
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
GRADING_MODEL = "google/gemini-2.5-flash-preview-09-2025"

# ReSTEM hyperparameters
NUM_RESTEM_ITERATIONS = 20
BATCH_SIZE = 10
K_SAMPLES = 8  # Exploration width

# Inner Loop (Adaptation)
LORA_RANK = 32
INNER_EPOCHS = 4  # Higher epochs to force memorization of the specific facts
INNER_LR = 2e-4  # Aggressive LR for knowledge injection
INNER_BATCH_SIZE = 4

# Policy Update (Meta-Learning)
POLICY_EPOCHS = 1
POLICY_LR = 1e-5
MIN_BUFFER_SIZE = 10  # Wait until we have enough successes to train policy

# Generation
MAX_SEQ_LENGTH = 4096
SELF_EDIT_TEMP = 0.8  # High temp to encourage diverse Q&A generation

# ══════════════════════════════════════════════════════════════
# GLOBAL OBJECTS
# ══════════════════════════════════════════════════════════════

openrouter_client = None
vllm_model = None
tokenizer = None
base_model = None
replay_buffer = []


# ══════════════════════════════════════════════════════════════
# 1. PARSING & GRADING
# ══════════════════════════════════════════════════════════════

def parse_synthetic_qa(text):
    """
    Robustly parses the model's generated Q&A pairs.
    Expects format:
    Q: ...
    A: ...
    """
    pairs = []
    # Split by "Q:" or "Question:" markers
    segments = re.split(r'(?:^|\n)(?:Q|Question)\d*[:\.]', text)

    for seg in segments:
        if not seg.strip(): continue

        # Look for the Answer part
        parts = re.split(r'(?:^|\n)(?:A|Answer)\d*[:\.]', seg)
        if len(parts) == 2:
            q = parts[0].strip()
            a = parts[1].strip()
            if q and a:
                pairs.append((q, a))

    return pairs


def grade_answer(predicted, ground_truth):
    """
    Semantic grading. Checks if the prediction implies the truth.
    """
    # 1. Exact/Substring match (Fast path)
    if ground_truth.lower() in predicted.lower():
        return True

    # 2. LLM Grading (Semantic path)
    prompt = f"""Task: Grade a student's answer.

Gold Fact: {ground_truth}
Student Answer: {predicted}

Is the Student Answer factually consistent with the Gold Fact? 
Allow for synonyms (e.g. "Decreased" == "Reduced"). 
If the student answer is vague or wrong, say NO.

Reply ONLY with 'yes' or 'no'."""

    try:
        response = openrouter_client.chat.completions.create(
            model=GRADING_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_tokens=5
        )
        result = response.choices[0].message.content.strip().lower()
        return 'yes' in result
    except Exception as e:
        print(f"  [Grading Error]: {e}")
        return False


# ══════════════════════════════════════════════════════════════
# 2. CORE SEAL FUNCTIONS
# ══════════════════════════════════════════════════════════════

def get_policy_prompt(context_text):
    """
    The Policy's job is to act as a Teacher: Create the Training Data.
    """
    return f"""Read the medical text below carefully:

{context_text}

---
Task: Generate 10 specific Question-Answer pairs based *strictly* on the text above. 
Focus on extracting atomic facts: drug names, gene mutations, percentages, years, and symptoms.
Avoid generic summaries.

Format your response exactly like this:
Q: [Question]
A: [Short, precise answer]
Q: [Next Question]
A: [Next Answer]
..."""


def generate_synthetic_data(lora_path, context_text):
    """
    Policy Action: Generate the synthetic training data (Self-QA).
    """
    prompt_str = get_policy_prompt(context_text)
    messages = [{"role": "user", "content": prompt_str}]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    sampling_params = SamplingParams(
        temperature=SELF_EDIT_TEMP,
        top_p=0.95,
        max_tokens=1500,  # Allow space for many pairs
        stop=["<|im_end|>"]
    )

    lora_request = None
    if lora_path and os.path.exists(lora_path):
        lora_request = LoRARequest("policy_lora", 1, lora_path)

    outputs = vllm_model.generate([prompt], sampling_params=sampling_params, lora_request=lora_request)
    output_text = outputs[0].outputs[0].text.strip()

    # Parse immediately to verify we got structured data
    pairs = parse_synthetic_qa(output_text)
    return output_text, pairs


def inner_loop_finetune(qa_pairs, iteration_id):
    """
    The Adaptation Step: Fine-tune on the SYNTHETIC Q&A pairs.
    This aligns the training objective with the evaluation objective.
    """
    if not qa_pairs:
        return None

    # Construct SFT dataset from pairs
    # User asks Q -> Model answers A
    formatted_samples = []
    for q, a in qa_pairs:
        text = tokenizer.apply_chat_template([
            {"role": "user", "content": q},
            {"role": "assistant", "content": a}
        ], tokenize=False, add_generation_prompt=False)
        formatted_samples.append({"text": text})

    # Oversample if we have few pairs to ensure gradient steps happen
    if len(formatted_samples) < 4:
        formatted_samples = formatted_samples * 4

    train_dataset = Dataset.from_list(formatted_samples)

    # Init PEFT model
    model_with_lora = FastLanguageModel.get_peft_model(
        base_model,
        r=LORA_RANK,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_alpha=LORA_RANK * 2,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    output_subdir = OUTPUT_DIR / f"inner_{iteration_id}"
    output_subdir.mkdir(exist_ok=True, parents=True)

    trainer = SFTTrainer(
        model=model_with_lora,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        args=SFTConfig(
            dataset_text_field="text",
            per_device_train_batch_size=INNER_BATCH_SIZE,
            gradient_accumulation_steps=1,
            num_train_epochs=INNER_EPOCHS,
            learning_rate=INNER_LR,
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.0,
            lr_scheduler_type="constant",
            output_dir=str(output_subdir),
            save_strategy="no",
            report_to="none",
        ),
    )

    trainer.train()
    lora_path = output_subdir / "lora_adapter"
    model_with_lora.save_pretrained(str(lora_path))

    del trainer, model_with_lora
    torch.cuda.empty_cache()

    return str(lora_path)


def evaluate_model(lora_path, eval_questions, verbose=False):
    """
    Evaluate on the Ground Truth questions.
    """
    correct = 0
    total = len(eval_questions)
    if total == 0: return 0.0

    for item in eval_questions:
        q_text = item['question']
        gold = item['answer']

        # Prompt for the Answer (No Context provided!)
        messages = [{"role": "user", "content": q_text}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        sampling_params = SamplingParams(temperature=0.0, max_tokens=100, stop=["<|im_end|>"])

        lora_req = LoRARequest("eval", 1, lora_path) if lora_path else None

        outputs = vllm_model.generate([prompt], sampling_params=sampling_params, lora_request=lora_req)
        pred = outputs[0].outputs[0].text.strip()

        if grade_answer(pred, gold):
            correct += 1
            if verbose: print(f"  ✓ Q: {q_text[:40]}... | A: {pred}")
        else:
            if verbose: print(f"  ✗ Q: {q_text[:40]}... | Pred: {pred} | Gold: {gold}")

    return correct / total


# ══════════════════════════════════════════════════════════════
# MAIN LOOP
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    openrouter_client = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=OPENROUTER_API_KEY)

    # 1. Load Data
    print("Loading Dataset...")
    ds = load_dataset("The-Welcomer/SEAL", split="train")
    dataset = []
    for row in ds:
        try:
            qs = row['questions']
            if isinstance(qs, str): qs = ast.literal_eval(qs)
            if qs: dataset.append({"chunk": row['chunk'], "questions": qs})
        except:
            continue

    # Shuffle and limit
    random.shuffle(dataset)
    dataset = dataset[:100]
    print(f"Loaded {len(dataset)} chunks.")

    # 2. Setup Models
    print("Initializing Models...")
    base_model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME, max_seq_length=MAX_SEQ_LENGTH, dtype=None, load_in_4bit=True
    )
    tokenizer = get_chat_template(tokenizer, chat_template="qwen3-instruct")

    vllm_model = LLM(
        model=MODEL_NAME, tensor_parallel_size=1, max_model_len=MAX_SEQ_LENGTH,
        gpu_memory_utilization=0.5, enable_lora=True, max_lora_rank=LORA_RANK, disable_log_stats=True
    )

    current_policy_lora = None

    # 3. Training Loop
    for iteration in range(NUM_RESTEM_ITERATIONS):
        print(f"\n=== Iteration {iteration + 1} ===")

        batch_start = (iteration * BATCH_SIZE) % len(dataset)
        batch = dataset[batch_start: batch_start + BATCH_SIZE]

        for i, case in enumerate(batch):
            print(f"\nCase {i + 1}: {case['chunk'][:60]}...")

            best_score = -1.0
            best_edit_text = None

            # --- EXPLORATION ---
            for k in range(K_SAMPLES):
                # 1. Generate Synthetic Data (Policy Step)
                edit_text, qa_pairs = generate_synthetic_data(current_policy_lora, case['chunk'])

                if len(qa_pairs) == 0:
                    continue  # Skip failed generations

                # 2. Fine-tune on Synthetic Data (Inner Loop)
                lora_path = inner_loop_finetune(qa_pairs, f"it{iteration}_c{i}_k{k}")

                # 3. Verify on Ground Truth (Evaluation)
                score = evaluate_model(lora_path, case['questions'], verbose=False)

                # Cleanup
                if lora_path: shutil.rmtree(lora_path, ignore_errors=True)

                if score > best_score:
                    best_score = score
                    best_edit_text = edit_text

                print(f"  Sample {k}: {len(qa_pairs)} pairs -> Score: {score:.1%}")

                if score == 1.0: break  # Early exit on perfect score

            # --- SELECTION ---
            # Threshold > 0.0 allows us to bootstrap from ANY partial success
            if best_score > 0.0 and best_edit_text:
                print(f"  -> SUCCESS! Adding to buffer (Score: {best_score:.1%})")

                # Save the "Prompt -> Good Output" pair for policy training
                prompt = get_policy_prompt(case['chunk'])
                formatted = tokenizer.apply_chat_template([
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": best_edit_text}
                ], tokenize=False, add_generation_prompt=False)

                replay_buffer.append({"text": formatted})
            else:
                print("  -> Failure. No learning signal found.")

        # 4. POLICY UPDATE
        print(f"Buffer Size: {len(replay_buffer)}")

        if len(replay_buffer) >= MIN_BUFFER_SIZE:
            print(">>> Updating Policy...")

            # Train on EVERYTHING in the buffer (Replay) to fix forgetting
            train_data = Dataset.from_list(replay_buffer)

            # Reset Policy Adapter (Fresh start on accumulated data)
            policy_model = FastLanguageModel.get_peft_model(
                base_model, r=LORA_RANK,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                lora_alpha=LORA_RANK, lora_dropout=0.05, bias="none", use_gradient_checkpointing="unsloth",
                random_state=3407
            )

            policy_out = OUTPUT_DIR / f"policy_it{iteration}"
            trainer = SFTTrainer(
                model=policy_model, tokenizer=tokenizer, train_dataset=train_data,
                args=SFTConfig(
                    dataset_text_field="text",
                    per_device_train_batch_size=4,
                    gradient_accumulation_steps=2,
                    num_train_epochs=POLICY_EPOCHS,
                    learning_rate=POLICY_LR,
                    optim="adamw_8bit",
                    output_dir=str(policy_out),
                    report_to="none"
                )
            )
            trainer.train()
            current_policy_lora = str(policy_out / "policy_lora")
            policy_model.save_pretrained(current_policy_lora)

            del trainer, policy_model
            torch.cuda.empty_cache()
            print(f">>> Policy Updated: {current_policy_lora}")