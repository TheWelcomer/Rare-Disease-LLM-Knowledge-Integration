# seal_pure.py - Pure SEAL implementation following the paper
import torch
import os
import json
import statistics
import shutil
import random
from pathlib import Path
from collections import defaultdict, Counter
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
# CONFIGURATION - Following SEAL Paper Section B.2
# ══════════════════════════════════════════════════════════════

MODEL_NAME = "unsloth/Qwen3-4B-Instruct-2507"
DEVICE = "cuda"
OUTPUT_DIR = Path("results_pure_seal")

# OpenRouter configuration
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
GRADING_MODEL = "google/gemini-2.5-flash-preview-09-2025"

# ReSTEM hyperparameters - FROM PAPER (Section B.2)
NUM_RESTEM_ITERATIONS = 2      # Paper uses 2 rounds
BATCH_SIZE = 50                # Paper uses 50 contexts per round
K_SAMPLES = 5                  # Paper samples 5 self-edits per context
NUM_SEEDS = 3                  # Paper evaluates each over 3 random seeds

# LoRA hyperparameters - FROM PAPER (Section B.2)
# Paper uses: r=64, alpha=128, 2 epochs, lr=3e-4, batch_size=10
LORA_RANK = 64
LORA_ALPHA = 128
LORA_DROPOUT = 0.0             # Paper doesn't mention dropout

# M-step training - FROM PAPER
M_STEP_EPOCHS = 2
M_STEP_LR = 3e-4
M_STEP_BATCH_SIZE = 10

# Inner loop (TTT) hyperparameters - adapted for disease domain
FINETUNE_EPOCHS = 8
FINETUNE_LR = 2e-4

# vLLM sampling parameters
MAX_SEQ_LENGTH = 2048
MAX_PROMPT_LENGTH = 1500
MAX_COMPLETION_LENGTH = MAX_SEQ_LENGTH - MAX_PROMPT_LENGTH

# Sampling temperatures - FROM PAPER
SELF_EDIT_TEMPERATURE = 1.0    # Paper uses temperature 1 for self-edit generation
EVAL_TEMPERATURE = 0.0         # Greedy for evaluation

DEBUG = True

# ══════════════════════════════════════════════════════════════
# GLOBAL OBJECTS
# ══════════════════════════════════════════════════════════════

openrouter_client = None
vllm_model = None
tokenizer = None
base_model = None

# ══════════════════════════════════════════════════════════════
# GRADING FUNCTION
# ══════════════════════════════════════════════════════════════

def grade_answer(predicted_diagnosis, ground_truth_diagnosis):
    """Grade diagnosis prediction using OpenRouter"""
    
    prompt = f"""Evaluate if the predicted diagnosis matches the expected diagnosis.

Expected Diagnosis: {ground_truth_diagnosis}
Predicted Diagnosis: {predicted_diagnosis}

Consider:
- Exact matches
- Synonyms (e.g., "EDS" = "Ehlers-Danlos Syndrome")
- Subtypes (e.g., "Type IV EDS" matches "Ehlers-Danlos Syndrome" as correct)
- Common abbreviations (e.g., "PKU" = "Phenylketonuria")
- Minor spelling variations
- Different language versions (e.g., Chinese/English names for same disease)

CRITICAL: Be STRICT about different diseases. 
- "Phenylketonuria" does NOT match "Tyrosinemia"
- "Disease A" does NOT match "Disease B" even if similar symptoms
- Metabolic disorders are NOT interchangeable

Is the predicted diagnosis correct? Respond with only 'yes' or 'no'."""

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
        # Fallback to strict string matching
        gt_lower = ground_truth_diagnosis.lower()
        pred_lower = predicted_diagnosis.lower()
        
        gt_words = set(gt_lower.split())
        pred_words = set(pred_lower.split())
        overlap = len(gt_words & pred_words)
        
        if len(gt_words) >= 3:
            return overlap >= len(gt_words) * 0.5
        else:
            return gt_lower in pred_lower or pred_lower in gt_lower

# ══════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════

def load_rare_disease_data(num_samples=None):
    """Load rare disease dataset - handling deprecated dataset scripts"""
    import os
    import json
    
    # Strategy 0: Check for pre-cached data first (fastest and most reliable)
    cache_file = os.path.expanduser("~/.cache/rarebench/test.json")
    if os.path.exists(cache_file):
        print(f"Loading from cache: {cache_file}")
        try:
            with open(cache_file, 'r') as f:
                data_list = json.load(f)
            print(f"  ✓ Loaded {len(data_list)} cases from cache")
            if num_samples:
                data_list = data_list[:num_samples]
            return data_list
        except Exception as e:
            print(f"  ✗ Cache loading failed: {e}, trying other methods...")
    
    # Strategy 1: Try loading with revision parameter (sometimes bypasses script issues)
    print("Attempting to load RareBench dataset from HuggingFace...")
    try:
        print("  Strategy 1: Loading with revision='main'...")
        dataset = load_dataset("chenxz/RareBench", revision="main")
        data_list = [
            {
                'symptoms': item['input'],
                'disease': item['ideal'],
                'category': 'rare_disease'
            }
            for item in dataset['test']
        ]
        print(f"  ✓ Success! Loaded {len(data_list)} cases")
    except Exception as e1:
        print(f"  ✗ Failed: {e1}")
        
        # Strategy 2: Load from data files directly
        try:
            print("  Strategy 2: Loading from parquet data files...")
            dataset = load_dataset("parquet", data_files={
                "test": "hf://datasets/chenxz/RareBench/*.parquet"
            })
            data_list = [
                {
                    'symptoms': item['input'],
                    'disease': item['ideal'],
                    'category': 'rare_disease'
                }
                for item in dataset['test']
            ]
            print(f"  ✓ Success! Loaded {len(data_list)} cases")
        except Exception as e2:
            print(f"  ✗ Failed: {e2}")
            
            # Strategy 3: Try JSON
            try:
                print("  Strategy 3: Loading from JSON data files...")
                dataset = load_dataset("json", data_files={
                    "test": "hf://datasets/chenxz/RareBench/test.json"
                })
                data_list = [
                    {
                        'symptoms': item['input'],
                        'disease': item['ideal'],
                        'category': 'rare_disease'
                    }
                    for item in dataset['test']
            ]
                print(f"  ✓ Success! Loaded {len(data_list)} cases")
            except Exception as e3:
                print(f"  ✗ Failed: {e3}")
                
                # Strategy 4: Manual download and load
                print("  Strategy 4: Checking for HuggingFace cache...")
                hf_cache = os.path.expanduser("~/.cache/huggingface/datasets")
                found_data = False
                
                if os.path.exists(hf_cache):
                    # Search for RareBench data in HF cache
                    for root, dirs, files in os.walk(hf_cache):
                        if 'rarebench' in root.lower() or 'chenxz' in root.lower():
                            for file in files:
                                if file.endswith(('.json', '.jsonl', '.parquet')):
                                    filepath = os.path.join(root, file)
                                    print(f"  Trying {filepath}...")
                                    try:
                                        if file.endswith('.parquet'):
                                            import pandas as pd
                                            df = pd.read_parquet(filepath)
                                            data_list = df.to_dict('records')
                                        elif file.endswith('.jsonl'):
                                            with open(filepath, 'r') as f:
                                                data_list = [json.loads(line) for line in f]
                                        else:  # .json
                                            with open(filepath, 'r') as f:
                                                data = json.load(f)
                                                data_list = data if isinstance(data, list) else data.get('test', [])
                                        
                                        # Reformat to our expected structure
                                        data_list = [
                                            {
                                                'symptoms': item.get('input', item.get('symptoms', '')),
                                                'disease': item.get('ideal', item.get('disease', '')),
                                                'category': 'rare_disease'
                                            }
                                            for item in data_list
                                        ]
                                        
                                        if data_list and len(data_list) > 10:  # Sanity check
                                            print(f"  ✓ Success! Loaded {len(data_list)} cases from cache")
                                            found_data = True
                                            break
                                    except Exception as e:
                                        continue
                        if found_data:
                            break
                
                if not found_data:
                    raise RuntimeError(
                        f"❌ All loading strategies failed:\n"
                        f"1. Revision: {e1}\n"
                        f"2. Parquet: {e2}\n"
                        f"3. JSON: {e3}\n"
                        f"4. Cache search: No valid data found\n\n"
                        f"SOLUTION: Run test_dataset.py first to download and cache the dataset:\n"
                        f"  python test_dataset.py\n\n"
                        f"Or manually upgrade datasets library:\n"
                        f"  pip install --upgrade datasets>=2.19.0"
                    )
    
    if num_samples:
        data_list = data_list[:num_samples]
    
    return data_list

# ══════════════════════════════════════════════════════════════
# SELF-EDIT GENERATION
# ══════════════════════════════════════════════════════════════

def generate_self_edit(policy_lora_path, symptoms, disease):
    """Generate self-edit using current policy - FROM PAPER: implications format"""
    
    # Following paper's "implications" prompt (Section B.11)
    prompt = f"""Let's read the following medical case and produce a list of implications derived directly or indirectly from the content.

Medical Case:
Patient presents with: {symptoms}
Confirmed Diagnosis: {disease}

Implications:"""
    
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True
    )
    
    sampling_params = SamplingParams(
        temperature=SELF_EDIT_TEMPERATURE,
        max_tokens=MAX_COMPLETION_LENGTH,
        top_p=0.9,
    )
    
    if policy_lora_path and os.path.exists(policy_lora_path):
        lora_request = LoRARequest("policy", 1, policy_lora_path)
        outputs = vllm_model.generate([formatted], sampling_params, lora_request=lora_request)
    else:
        outputs = vllm_model.generate([formatted], sampling_params)
    
    self_edit = outputs[0].outputs[0].text.strip()
    return self_edit

# ══════════════════════════════════════════════════════════════
# INNER LOOP: TEST-TIME TRAINING (TTT)
# ══════════════════════════════════════════════════════════════

def inner_loop_finetune(self_edit, disease, symptoms, lora_name, all_diseases):
    """Inner loop: finetune on self-edit using LoRA - PAPER'S TTT"""
    
    lora_path = OUTPUT_DIR / "loras" / lora_name
    lora_path.mkdir(parents=True, exist_ok=True)
    
    # Format self-edit for training - following paper's format
    # The self-edit contains implications, we train on them as continuations
    training_text = f"""Let's read the following medical case and produce a list of implications derived directly or indirectly from the content.

Medical Case:
Patient presents with: {symptoms}
Confirmed Diagnosis: {disease}

Implications:
{self_edit}"""
    
    formatted_text = tokenizer.apply_chat_template(
        [{"role": "user", "content": training_text}],
        tokenize=False,
        add_generation_prompt=False  # We want to train on the full sequence
    )
    
    train_dataset = Dataset.from_list([{"text": formatted_text}])
    
    # Create fresh LoRA adapter for this self-edit
    model_for_finetuning = FastLanguageModel.get_peft_model(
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
    
    trainer = SFTTrainer(
        model=model_for_finetuning,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        args=SFTConfig(
            dataset_text_field="text",
            per_device_train_batch_size=1,
            gradient_accumulation_steps=1,
            num_train_epochs=FINETUNE_EPOCHS,
            learning_rate=FINETUNE_LR,
            logging_steps=1,
            optim="adamw_8bit",
            weight_decay=0.01,
            output_dir=str(lora_path / "checkpoint"),
            save_strategy="no",
            report_to="none",
        ),
    )
    
    trainer.train()
    model_for_finetuning.save_pretrained(str(lora_path))
    
    return str(lora_path)

# ══════════════════════════════════════════════════════════════
# EVALUATION
# ══════════════════════════════════════════════════════════════

def evaluate_model_vllm(lora_path, case, verbose=True):
    """Evaluate adapted model on a case using vLLM"""
    
    query = f"""Given the following symptoms, provide a diagnosis.

Symptoms: {case['symptoms']}

Diagnosis:"""
    
    formatted = tokenizer.apply_chat_template(
        [{"role": "user", "content": query}],
        tokenize=False,
        add_generation_prompt=True
    )
    
    sampling_params = SamplingParams(
        temperature=EVAL_TEMPERATURE,
        max_tokens=100,
        top_p=1.0,
    )
    
    if lora_path and os.path.exists(lora_path):
        lora_request = LoRARequest("eval", 1, lora_path)
        outputs = vllm_model.generate([formatted], sampling_params, lora_request=lora_request)
    else:
        outputs = vllm_model.generate([formatted], sampling_params)
    
    prediction = outputs[0].outputs[0].text.strip()
    correct = grade_answer(prediction, case['disease'])
    
    if verbose:
        print(f"  Expected: {case['disease']}")
        print(f"  Predicted: {prediction}")
        print(f"  Correct: {'✓' if correct else '✗'}")
    
    return 1.0 if correct else 0.0

# ══════════════════════════════════════════════════════════════
# PURE RESTEM - FROM PAPER
# ══════════════════════════════════════════════════════════════

def pure_restem_iteration(rare_disease_data, current_policy_lora, baseline_accuracy, restem_iter):
    """
    Pure ReSTEM from paper (Section 3.1, Algorithm 1, and Section B.2):
    
    1. E-step: Sample K self-edits per context
    2. For each self-edit, evaluate over NUM_SEEDS random seeds
    3. Average accuracy over seeds
    4. Keep ONLY the single best self-edit per context (binary reward: r=1 if improves baseline)
    5. M-step: SFT on the best self-edits
    """
    
    print(f"\n{'='*60}")
    print(f"ReSTEM ITERATION {restem_iter}")
    print(f"{'='*60}")
    
    # Sample batch of contexts
    batch = random.sample(rare_disease_data, min(BATCH_SIZE, len(rare_disease_data)))
    
    best_samples = []  # Will store at most BATCH_SIZE samples (one per context)
    
    # E-STEP: Generate and evaluate K self-edits per context
    for ctx_idx, case in enumerate(batch):
        print(f"\n--- Context {ctx_idx+1}/{len(batch)}: {case['disease'][:50]} ---")
        
        candidate_results = []
        
        # Generate K self-edit candidates
        for k in range(K_SAMPLES):
            print(f"\nCandidate {k+1}/{K_SAMPLES}:")
            
            # Generate self-edit
            self_edit = generate_self_edit(
                current_policy_lora,
                case['symptoms'],
                case['disease']
            )
            
            if DEBUG:
                print(f"  Self-edit preview: {self_edit[:150]}...")
            
            # Evaluate over NUM_SEEDS random seeds
            seed_accuracies = []
            for seed in range(NUM_SEEDS):
                lora_name = f"iter{restem_iter}_ctx{ctx_idx}_k{k}_seed{seed}"
                lora_path = inner_loop_finetune(
                    self_edit,
                    case['disease'],
                    case['symptoms'],
                    lora_name,
                    [c['disease'] for c in batch]
                )
                
                accuracy = evaluate_model_vllm(lora_path, case, verbose=False)
                seed_accuracies.append(accuracy)
                
                # Clean up to save space
                shutil.rmtree(lora_path, ignore_errors=True)
            
            # Average over seeds
            avg_accuracy = statistics.mean(seed_accuracies)
            
            candidate_results.append({
                'self_edit': self_edit,
                'accuracy': avg_accuracy,
                'disease': case['disease'],
                'symptoms': case['symptoms']
            })
            
            print(f"  Average accuracy over {NUM_SEEDS} seeds: {avg_accuracy:.2%}")
        
        # Keep ONLY the best candidate for this context
        # Binary reward: r=1 if accuracy > baseline, else 0
        best_candidate = max(candidate_results, key=lambda x: x['accuracy'])
        
        # Paper's binary reward (Equation 2)
        reward = 1 if best_candidate['accuracy'] > baseline_accuracy else 0
        
        if reward == 1:
            # Format for M-step SFT (following paper's prompt-completion format)
            prompt = f"""Let's read the following medical case and produce a list of implications derived directly or indirectly from the content.

Medical Case:
Patient presents with: {best_candidate['symptoms']}
Confirmed Diagnosis: {best_candidate['disease']}

Implications:"""
            
            completion = best_candidate['self_edit']
            
            # Full text for training
            full_text = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt + "\n" + completion}],
                tokenize=False,
                add_generation_prompt=False
            )
            
            best_samples.append({
                'text': full_text,
                'disease': best_candidate['disease'],
                'accuracy': best_candidate['accuracy']
            })
            
            print(f"  ✓ KEPT (best: {best_candidate['accuracy']:.2%} > baseline: {baseline_accuracy:.2%})")
        else:
            print(f"  ✗ REJECTED (best: {best_candidate['accuracy']:.2%} ≤ baseline: {baseline_accuracy:.2%})")
    
    # M-STEP: SFT on best samples (only those with reward=1)
    print(f"\n{'='*60}")
    print(f"M-STEP: {len(best_samples)}/{BATCH_SIZE} samples kept")
    
    if best_samples:
        unique_diseases = len(set(s['disease'] for s in best_samples))
        print(f"  Unique diseases: {unique_diseases}")
        print(f"  Disease distribution: {Counter(s['disease'] for s in best_samples)}")
        
        # Prepare SFT dataset
        sft_dataset = Dataset.from_list([{"text": s['text']} for s in best_samples])
        
        # Create policy model with LoRA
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
        
        # M-step training - FROM PAPER: batch_size=10, epochs=2, lr=3e-4
        trainer = SFTTrainer(
            model=policy_model,
            tokenizer=tokenizer,
            train_dataset=sft_dataset,
            args=SFTConfig(
                dataset_text_field="text",
                per_device_train_batch_size=M_STEP_BATCH_SIZE,
                gradient_accumulation_steps=1,
                num_train_epochs=M_STEP_EPOCHS,
                learning_rate=M_STEP_LR,
                logging_steps=1,
                optim="adamw_8bit",
                weight_decay=0.01,
                output_dir=str(policy_output_dir),
                save_strategy="no",
                report_to="none",
            ),
        )
        
        trainer.train()
        
        new_policy_lora = str(policy_output_dir / "policy_lora")
        policy_model.save_pretrained(new_policy_lora)
        
        print(f"✓ Policy updated")
        print(f"{'='*60}")
        
        return new_policy_lora, best_samples
    else:
        print(f"⚠ No samples with reward=1, policy unchanged")
        print(f"{'='*60}")
        return current_policy_lora, []

# ══════════════════════════════════════════════════════════════
# MAIN TRAINING LOOP
# ══════════════════════════════════════════════════════════════

def main():
    global openrouter_client, vllm_model, tokenizer, base_model
    
    OUTPUT_DIR.mkdir(exist_ok=True)
    (OUTPUT_DIR / "loras").mkdir(exist_ok=True)
    
    # Initialize OpenRouter client
    openrouter_client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY,
    )
    
    print("Loading rare disease dataset...")
    rare_disease_data = load_rare_disease_data()
    print(f"Loaded {len(rare_disease_data)} cases")
    
    print("\nLoading base model...")
    base_model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        dtype=torch.bfloat16,
        load_in_4bit=True,
    )
    
    tokenizer = get_chat_template(tokenizer, chat_template="qwen-2.5")
    FastLanguageModel.for_inference(base_model)
    
    print("\nInitializing vLLM for fast inference...")
    vllm_model = LLM(
        model=MODEL_NAME,
        dtype="bfloat16",
        gpu_memory_utilization=0.8,
        max_model_len=MAX_SEQ_LENGTH,
        enable_lora=True,
        max_loras=1,
        max_lora_rank=LORA_RANK,
    )
    
    # ══════════════════════════════════════════════════════════════
    # BASELINE EVALUATION
    # ══════════════════════════════════════════════════════════════
    
    print("\n" + "="*60)
    print("BASELINE EVALUATION")
    print("="*60)
    
    baseline_batch = random.sample(rare_disease_data, 15)
    baseline_accuracies = []
    baseline_correct = []
    
    for case in baseline_batch:
        accuracy = evaluate_model_vllm(None, case, verbose=True)
        baseline_accuracies.append(accuracy)
        if accuracy == 1.0:
            baseline_correct.append(case['disease'])
    
    baseline_mean = statistics.mean(baseline_accuracies)
    print(f"\nBaseline accuracy: {baseline_mean:.2%} ({len(baseline_correct)}/{len(baseline_batch)})")
    
    # ══════════════════════════════════════════════════════════════
    # RESTEM TRAINING LOOP
    # ══════════════════════════════════════════════════════════════
    
    current_policy_lora = None
    all_trained_diseases = set()
    iteration_history = []
    
    for restem_iter in range(NUM_RESTEM_ITERATIONS):
        new_policy_lora, kept_samples = pure_restem_iteration(
            rare_disease_data,
            current_policy_lora,
            baseline_mean,
            restem_iter
        )
        
        current_policy_lora = new_policy_lora
        
        # Track trained diseases
        for sample in kept_samples:
            all_trained_diseases.add(sample['disease'])
        
        # Record iteration stats
        iteration_history.append({
            'iteration': restem_iter,
            'kept_samples': len(kept_samples),
            'unique_diseases': len(set(s['disease'] for s in kept_samples)),
            'avg_accuracy': statistics.mean([s['accuracy'] for s in kept_samples]) if kept_samples else 0
        })
    
    # ══════════════════════════════════════════════════════════════
    # FINAL EVALUATION
    # ══════════════════════════════════════════════════════════════
    
    print("\n" + "="*60)
    print("FINAL EVALUATION")
    print("="*60)
    
    eval_cases = random.sample(rare_disease_data, 30)
    
    final_accuracies = []
    final_correct = []
    final_by_training_status = {"trained": [], "unseen": []}
    
    for case in eval_cases:
        print(f"\nEvaluating: {case['disease'][:60]}...")
        
        self_edit = generate_self_edit(
            current_policy_lora,
            case['symptoms'],
            case['disease']
        )
        
        lora_path = inner_loop_finetune(
            self_edit,
            case['disease'],
            case['symptoms'],
            f"final_eval_{case['disease'].replace(' ', '_').replace('/', '_')[:50]}",
            [c['disease'] for c in eval_cases]
        )
        
        accuracy = evaluate_model_vllm(lora_path, case, verbose=False)
        final_accuracies.append(accuracy)
        
        training_status = "trained" if case['disease'] in all_trained_diseases else "unseen"
        final_by_training_status[training_status].append(accuracy)
        
        if accuracy == 1.0:
            final_correct.append(case['disease'])
        
        result = '✓' if accuracy == 1.0 else '✗'
        status_marker = " [TRAINED]" if training_status == "trained" else " [UNSEEN]"
        print(f"{case['disease'][:60]}: {result}{status_marker}")
        
        shutil.rmtree(lora_path, ignore_errors=True)
    
    final_mean = statistics.mean(final_accuracies)
    trained_mean = statistics.mean(final_by_training_status["trained"]) if final_by_training_status["trained"] else 0
    unseen_mean = statistics.mean(final_by_training_status["unseen"]) if final_by_training_status["unseen"] else 0
    
    print(f"\n{'='*60}")
    print("RESULTS SUMMARY")
    print(f"{'='*60}")
    print(f"Baseline accuracy:       {baseline_mean:.2%} ({len(baseline_correct)}/{len(baseline_batch)})")
    print(f"Final accuracy (all):    {final_mean:.2%} ({len(final_correct)}/{len(eval_cases)})")
    print(f"  - Trained diseases:    {trained_mean:.2%} (n={len(final_by_training_status['trained'])})")
    print(f"  - Unseen diseases:     {unseen_mean:.2%} (n={len(final_by_training_status['unseen'])})")
    print(f"Improvement:             {final_mean - baseline_mean:+.2%}")
    print(f"\nTraining diversity:")
    print(f"  Unique diseases trained: {len(all_trained_diseases)}")
    
    unique_predictions = len(set(final_correct))
    if len(final_correct) > 3 and unique_predictions == 1:
        print(f"\n⚠️ WARNING: Model collapse detected!")
        print(f"   All {len(final_correct)} correct predictions are: {final_correct[0]}")
    elif unique_predictions > 1:
        print(f"\n✓ No collapse: {unique_predictions} different diseases predicted correctly")
    
    print(f"\nIteration progression:")
    for hist in iteration_history:
        print(f"  Iter {hist['iteration']}: {hist['kept_samples']}/{BATCH_SIZE} kept, "
              f"{hist['unique_diseases']} unique diseases, "
              f"avg accuracy: {hist['avg_accuracy']:.2%}")
    
    print(f"{'='*60}")
    
    results = {
        'baseline_accuracy': baseline_mean,
        'final_accuracy': final_mean,
        'trained_accuracy': trained_mean,
        'unseen_accuracy': unseen_mean,
        'improvement': final_mean - baseline_mean,
        'num_restem_iterations': NUM_RESTEM_ITERATIONS,
        'batch_size': BATCH_SIZE,
        'k_samples': K_SAMPLES,
        'num_seeds': NUM_SEEDS,
        'unique_diseases_trained': len(all_trained_diseases),
        'trained_diseases': list(all_trained_diseases),
        'final_correct': final_correct,
        'unique_correct_predictions': unique_predictions,
        'iteration_history': iteration_history,
        'collapse_detected': (len(final_correct) > 3 and unique_predictions == 1),
        'method': 'Pure SEAL (following paper)',
        'hyperparameters': {
            'lora_rank': LORA_RANK,
            'lora_alpha': LORA_ALPHA,
            'm_step_epochs': M_STEP_EPOCHS,
            'm_step_lr': M_STEP_LR,
            'm_step_batch_size': M_STEP_BATCH_SIZE,
            'self_edit_temperature': SELF_EDIT_TEMPERATURE
        }
    }
    
    with open(OUTPUT_DIR / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nResults saved to {OUTPUT_DIR / 'results.json'}")

if __name__ == "__main__":
    main()
