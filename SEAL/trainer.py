# seal_single_gpu_unsloth.py
import torch
import os
import json
import statistics
import shutil
from pathlib import Path
from datasets import load_dataset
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
DEVICE = "cuda"
OUTPUT_DIR = Path("results/seal_unsloth")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# OpenRouter configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
GRADING_MODEL = "google/gemini-2.0-flash-exp:free"  # Fast and free

# ReSTEM hyperparameters
NUM_RESTEM_ITERATIONS = 2
BATCH_SIZE = 10  # Articles per ReSTEM iteration
K_SAMPLES = 5  # Self-edits per article

# LoRA hyperparameters (for inner loop)
LORA_RANK = 32
LORA_ALPHA = 64
LORA_DROPOUT = 0.1
FINETUNE_EPOCHS = 10
FINETUNE_LR = 1e-3

# vLLM sampling parameters
MAX_SEQ_LENGTH = 2048
MAX_PROMPT_LENGTH = 1500
MAX_COMPLETION_LENGTH = MAX_SEQ_LENGTH - MAX_PROMPT_LENGTH

# ══════════════════════════════════════════════════════════════
# INITIALIZE OPENROUTER CLIENT
# ══════════════════════════════════════════════════════════════

openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY
)

# ══════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════

print("Loading dataset from HuggingFace...")
SOURCE_REPO = "The-Welcomer/SEAL"
dataset = load_dataset(SOURCE_REPO, split="train")

# Convert to list of dictionaries
rare_disease_data = []
for item in dataset:
    rare_disease_data.append({
        "title": item.get("title", "Unknown"),
        "context": item["context"],
        "questions": item["questions"]
    })

print(f"Loaded {len(rare_disease_data)} articles")

# ══════════════════════════════════════════════════════════════
# LOAD BASE MODEL WITH UNSLOTH
# ══════════════════════════════════════════════════════════════

print("Loading base model with Unsloth...")
base_model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
)

# Apply chat template
tokenizer = get_chat_template(
    tokenizer,
    chat_template="qwen3-instruct",
)

print(f"Model loaded successfully")

# Initialize vLLM engine for fast inference
print("Initializing vLLM engine for inference...")
vllm_model = LLM(
    model=MODEL_NAME,
    tensor_parallel_size=1,
    max_model_len=MAX_SEQ_LENGTH,
    gpu_memory_utilization=0.7,
    enable_lora=True,
)


# ══════════════════════════════════════════════════════════════
# GRADING FUNCTION (OpenRouter only)
# ══════════════════════════════════════════════════════════════

def grade_answer(answer, ground_truth):
    """Grade answer using OpenRouter"""

    prompt = f"""Grade this medical answer.

Expected: {ground_truth}
Student: {answer}

Is the student answer medically correct? Consider synonyms and abbreviations.
Respond with only 'yes' or 'no'."""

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
        print(f"  Grading API error: {e}")
        # Fallback to string matching
        return ground_truth.lower() in answer.lower()


# ══════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════

def generate_self_edit(lora_path, context, title):
    """Generate self-edit using vLLM"""

    messages = [
        {"role": "user", "content": f"""List key medical facts from this text.

Title: {title}
Text: {context}

Key facts:
1."""}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    sampling_params = SamplingParams(
        temperature=0.7,
        top_p=0.8,
        top_k=20,
        max_tokens=500,
        stop=["<|im_end|>"],
    )

    lora_request = None
    if lora_path and os.path.exists(lora_path):
        lora_request = LoRARequest("policy_lora", 1, lora_path)

    outputs = vllm_model.generate(
        [prompt],
        sampling_params=sampling_params,
        lora_request=lora_request
    )

    self_edit = outputs[0].outputs[0].text.strip()

    if "Key facts:" in self_edit:
        self_edit = self_edit.split("Key facts:")[-1].strip()

    return self_edit


def inner_loop_finetune(self_edit, title, context, iteration_id):
    """Inner loop: Fine-tune on self-edit using Unsloth"""

    # Prepare training text
    training_texts = []

    lines = [line.strip() for line in self_edit.split('\n') if line.strip()]
    for line in lines[:15]:
        training_texts.append(f"{title}\n{line}")

    training_texts.append(f"{title}\n{context}")

    # Convert to chat format
    formatted_texts = []
    for text in training_texts:
        messages = [
            {"role": "user", "content": f"Memorize: {text}"},
            {"role": "assistant", "content": "Understood and memorized."}
        ]
        formatted_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
        formatted_texts.append({"text": formatted_text})

    from datasets import Dataset
    train_dataset = Dataset.from_list(formatted_texts)

    # Add LoRA adapters
    model_with_lora = FastLanguageModel.get_peft_model(
        base_model,
        r=LORA_RANK,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=3407,
    )

    output_subdir = OUTPUT_DIR / f"inner_loop_{iteration_id}"
    output_subdir.mkdir(exist_ok=True)

    trainer = SFTTrainer(
        model=model_with_lora,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        args=SFTConfig(
            dataset_text_field="text",
            per_device_train_batch_size=1,
            gradient_accumulation_steps=2,
            num_train_epochs=FINETUNE_EPOCHS,
            learning_rate=FINETUNE_LR,
            logging_steps=5,
            optim="adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="linear",
            seed=3407,
            output_dir=str(output_subdir),
            save_strategy="no",
            report_to="none",
        ),
    )

    print(f"  Fine-tuning on {len(training_texts)} sequences...")
    trainer.train()

    lora_path = output_subdir / "lora_adapter"
    model_with_lora.save_pretrained(str(lora_path))

    return str(lora_path)


def evaluate_model_vllm(lora_path, questions):
    """Evaluate model on questions using vLLM + OpenRouter grading"""

    # Prepare prompts
    prompts = []
    for q in questions:
        messages = [
            {"role": "user", "content": f"Question: {q['question']}\nAnswer:"}
        ]
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        prompts.append(prompt)

    # Generate answers
    sampling_params = SamplingParams(
        temperature=0.1,
        top_p=0.8,
        top_k=20,
        max_tokens=50,
        stop=["<|im_end|>", "\n"],
    )

    lora_request = None
    if lora_path and os.path.exists(lora_path):
        lora_request = LoRARequest("eval_lora", 1, lora_path)

    outputs = vllm_model.generate(
        prompts,
        sampling_params=sampling_params,
        lora_request=lora_request
    )

    # Grade answers using OpenRouter
    correct = 0
    for i, output in enumerate(outputs):
        answer = output.outputs[0].text.strip()
        ground_truth = questions[i]['answer']

        if grade_answer(answer, ground_truth):
            correct += 1

    return correct / len(questions) if questions else 0


# ══════════════════════════════════════════════════════════════
# COMPUTE BASELINE
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("COMPUTING BASELINE (No fine-tuning)")
print("=" * 60)

baseline_accuracies = []
for article in rare_disease_data[:BATCH_SIZE]:
    acc = evaluate_model_vllm(None, article['questions'])
    baseline_accuracies.append(acc)
    print(f"{article['title']}: {acc:.2%}")

baseline_mean = statistics.mean(baseline_accuracies)
print(f"\nBaseline mean accuracy: {baseline_mean:.2%}")

# ══════════════════════════════════════════════════════════════
# RESTEM TRAINING LOOP
# ══════════════════════════════════════════════════════════════

current_policy_lora = None

for restem_iter in range(NUM_RESTEM_ITERATIONS):
    print("\n" + "=" * 60)
    print(f"ReSTEM ITERATION {restem_iter + 1}/{NUM_RESTEM_ITERATIONS}")
    print("=" * 60)

    import random

    batch = random.sample(rare_disease_data, min(BATCH_SIZE, len(rare_disease_data)))

    best_samples = []

    for article_idx, article in enumerate(batch):
        print(f"\nArticle {article_idx + 1}/{len(batch)}: {article['title']}")

        self_edits = []
        accuracies = []

        for k in range(K_SAMPLES):
            print(f"  Sample {k + 1}/{K_SAMPLES}...")

            self_edit = generate_self_edit(
                current_policy_lora,
                article['context'],
                article['title']
            )
            print(f"  Generated self-edit ({len(self_edit)} chars)")

            lora_path = inner_loop_finetune(
                self_edit,
                article['title'],
                article['context'],
                f"iter{restem_iter}_art{article_idx}_sample{k}"
            )

            accuracy = evaluate_model_vllm(lora_path, article['questions'])
            print(f"  Accuracy: {accuracy:.2%}")

            self_edits.append(self_edit)
            accuracies.append(accuracy)

            shutil.rmtree(lora_path, ignore_errors=True)

        best_idx = accuracies.index(max(accuracies))
        best_self_edit = self_edits[best_idx]
        best_accuracy = accuracies[best_idx]

        print(f"\n  Best accuracy: {best_accuracy:.2%} (sample {best_idx + 1})")

        if best_accuracy > baseline_mean:
            messages = [
                {"role": "user",
                 "content": f"Generate key medical facts about: {article['title']}\n{article['context']}"},
                {"role": "assistant", "content": best_self_edit}
            ]
            formatted_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False
            )

            best_samples.append({"text": formatted_text})
            print(f"  ✓ Keeping this sample")
        else:
            print(f"  ✗ Discarding")

    # M-STEP
    if best_samples:
        print(f"\n{'=' * 60}")
        print(f"M-STEP: Fine-tuning policy on {len(best_samples)} samples")
        print(f"{'=' * 60}")

        from datasets import Dataset

        sft_dataset = Dataset.from_list(best_samples)

        policy_model = FastLanguageModel.get_peft_model(
            base_model,
            r=LORA_RANK,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=3407,
        )

        policy_output_dir = OUTPUT_DIR / f"policy_iter_{restem_iter}"
        policy_output_dir.mkdir(exist_ok=True)

        trainer = SFTTrainer(
            model=policy_model,
            tokenizer=tokenizer,
            train_dataset=sft_dataset,
            args=SFTConfig(
                dataset_text_field="text",
                per_device_train_batch_size=1,
                gradient_accumulation_steps=4,
                num_train_epochs=2,
                learning_rate=2e-5,
                logging_steps=1,
                optim="adamw_8bit",
                output_dir=str(policy_output_dir),
                save_strategy="no",
                report_to="none",
            ),
        )

        trainer.train()

        current_policy_lora = str(policy_output_dir / "policy_lora")
        policy_model.save_pretrained(current_policy_lora)

        print("✓ Policy updated")
    else:
        print("\n⚠ No samples better than baseline")

# ══════════════════════════════════════════════════════════════
# FINAL EVALUATION
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("FINAL EVALUATION")
print("=" * 60)

final_accuracies = []
for article in rare_disease_data[:20]:
    self_edit = generate_self_edit(
        current_policy_lora,
        article['context'],
        article['title']
    )

    lora_path = inner_loop_finetune(
        self_edit,
        article['title'],
        article['context'],
        f"final_eval_{article['title']}"
    )

    accuracy = evaluate_model_vllm(lora_path, article['questions'])
    final_accuracies.append(accuracy)

    print(f"{article['title']}: {accuracy:.2%}")

    shutil.rmtree(lora_path, ignore_errors=True)

final_mean = statistics.mean(final_accuracies)

print(f"\n{'=' * 60}")
print("RESULTS SUMMARY")
print(f"{'=' * 60}")
print(f"Baseline accuracy:  {baseline_mean:.2%}")
print(f"Final accuracy:     {final_mean:.2%}")
print(f"Improvement:        {final_mean - baseline_mean:+.2%}")

results = {
    'baseline_accuracy': baseline_mean,
    'final_accuracy': final_mean,
    'improvement': final_mean - baseline_mean,
    'num_restem_iterations': NUM_RESTEM_ITERATIONS,
    'batch_size': BATCH_SIZE,
    'k_samples': K_SAMPLES,
    'grading_model': GRADING_MODEL,
}

with open(OUTPUT_DIR / 'results.json', 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {OUTPUT_DIR / 'results.json'}")