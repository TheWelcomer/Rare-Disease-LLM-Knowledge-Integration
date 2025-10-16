import os
import json
from datasets import load_dataset, Dataset
from huggingface_hub import HfApi
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

# ══════════════════════════════════════════════════════════════
# CONFIGURATION
# ══════════════════════════════════════════════════════════════

SOURCE_REPO = "guan-wang/ReCOP"
TARGET_REPO = "The-Welcomer/SEAL"
NUM_CHUNKS = 50

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_NAME = "google/gemini-2.5-pro"

# ══════════════════════════════════════════════════════════════
# LOAD SOURCE DATASET
# ══════════════════════════════════════════════════════════════

source_dataset = load_dataset(SOURCE_REPO, split="train")
chunks = source_dataset.shuffle(seed=42)

print(f"Loaded {len(chunks['content'])} chunks")
print(f"Sample chunk preview: {chunks['content'][0][:200]}...")

# ══════════════════════════════════════════════════════════════
# INITIALIZE OPENROUTER CLIENT
# ══════════════════════════════════════════════════════════════

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_API_KEY
)


# ══════════════════════════════════════════════════════════════
# FUNCTION TO GENERATE QUESTIONS
# ══════════════════════════════════════════════════════════════

def generate_questions(chunk_text, chunk_idx):
    """Generate 6-8 questions for a given medical chunk using Gemini"""

    prompt = f"""You are creating a medical knowledge assessment dataset.

Given this medical text, generate exactly 7 factual questions that test key clinical knowledge.

Requirements:
1. Each question must have a clear, specific answer explicitly stated in the text
2. Focus on important diagnostic, treatment, and clinical information
3. Answers should be 1-15 words (short and specific)
4. Cover different aspects: genetics, symptoms, diagnosis, treatment, prognosis
5. NO yes/no questions
6. Questions should test memorization of facts from the text

Text:
{chunk_text}

Generate output in this EXACT JSON format (no markdown, no code blocks):
[
    {{"question": "What is ...", "answer": "..."}},
    {{"question": "What are ...", "answer": "..."}},
    {{"question": "How is ...", "answer": "..."}},
    {{"question": "What causes ...", "answer": "..."}},
    {{"question": "What is the ...", "answer": "..."}},
    {{"question": "When is ...", "answer": "..."}},
    {{"question": "Which ...", "answer": "..."}}
]

Output only the JSON array, nothing else."""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=4000
        )

        response_text = response.choices[0].message.content.strip()

        # Remove markdown code blocks if present
        if response_text.startswith("```"):
            # Remove opening ```json or ```
            response_text = response_text.split("\n", 1)[1]
            # Remove closing ```
            response_text = response_text.rsplit("```", 1)[0]

        response_text = response_text.strip()

        # Parse JSON
        questions = json.loads(response_text)

        # Validate structure
        if not isinstance(questions, list):
            raise ValueError("Response is not a list")

        for q in questions:
            if not isinstance(q, dict) or 'question' not in q or 'answer' not in q:
                raise ValueError(f"Invalid question format: {q}")

        print(f"✓ Chunk {chunk_idx + 1}: Generated {len(questions)} questions")
        return questions

    except json.JSONDecodeError as e:
        print(f"✗ Chunk {chunk_idx + 1}/{NUM_CHUNKS}: JSON parsing error")
        print(f"  Response was: {response_text[:200]}...")
        print(f"  Error: {e}")
        return None
    except Exception as e:
        print(f"✗ Chunk {chunk_idx + 1}/{NUM_CHUNKS}: Error - {e}")
        return None


# ══════════════════════════════════════════════════════════════
# PROCESS ALL CHUNKS
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("GENERATING QUESTIONS FOR ALL CHUNKS")
print("=" * 60 + "\n")

processed_data = []
failed_chunks = []
idx = 0
n_processed = 0

while idx < len(chunks['content']) and len(processed_data) < NUM_CHUNKS:
    chunk_text = chunks['content'][idx]

    # Skip if chunk is too short or long
    if len(chunk_text.split()) < 100 or len(chunk_text.split()) > 300:
        print(f"⚠ Too short or long ({len(chunk_text.split())} words), skipping")
        failed_chunks.append(idx)
        idx += 1
        continue

    # Generate questions
    questions = generate_questions(chunk_text, idx)

    if questions is None:
        failed_chunks.append(idx)
        idx += 1
        continue

    # Create datapoint
    datapoint = {
        "chunk": chunk_text,
        "questions": questions
    }

    processed_data.append(datapoint)
    print(f"Successfully processed {len(processed_data)}/{NUM_CHUNKS} chunks\n")
    idx += 1

print("\n" + "=" * 60)
print(f"PROCESSING COMPLETE")
print("=" * 60)
print(f"Successfully processed: {len(processed_data)}/{NUM_CHUNKS}")
print(f"Failed chunks: {len(failed_chunks)}")

if failed_chunks:
    print(f"Failed indices: {failed_chunks}")

# ══════════════════════════════════════════════════════════════
# CREATE HUGGINGFACE DATASET
# ══════════════════════════════════════════════════════════════

if len(processed_data) == 0:
    print("\n⚠ No data was successfully processed. Exiting.")
    exit(1)

print(f"\nCreating HuggingFace dataset with {len(processed_data)} datapoints...")

# Convert to HuggingFace Dataset
dataset_dict = {
    "chunk": [item["chunk"] for item in processed_data],
    "questions": [item["questions"] for item in processed_data]
}

seal_dataset = Dataset.from_dict(dataset_dict)

print(f"Dataset created with {len(seal_dataset)} rows")
print(f"Features: {seal_dataset.features}")

# ══════════════════════════════════════════════════════════════
# PREVIEW SAMPLE
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print("SAMPLE DATAPOINT")
print("=" * 60)

sample = seal_dataset[0]
print(f"\nChunk preview: {sample['chunk'][:300]}...\n")
print("Questions:")
for i, q in enumerate(sample['questions'][:3], 1):
    print(f"  {i}. Q: {q['question']}")
    print(f"     A: {q['answer']}\n")

# ══════════════════════════════════════════════════════════════
# PUSH TO HUGGINGFACE HUB
# ══════════════════════════════════════════════════════════════

print("\n" + "=" * 60)
print(f"PUSHING TO HUGGINGFACE HUB: {TARGET_REPO}")
print("=" * 60 + "\n")

# You'll need to set your HuggingFace token
# Either set it as environment variable: export HF_TOKEN="your_token"
# Or pass it directly: seal_dataset.push_to_hub(TARGET_REPO, token="your_token")

try:
    seal_dataset.push_to_hub(
        TARGET_REPO,
        private=False,  # Set to True if you want it private
        # token="your_hf_token_here"  # Uncomment and add token if not set in env
    )
    print(f"✓ Successfully pushed dataset to {TARGET_REPO}")
    print(f"  View at: https://huggingface.co/datasets/{TARGET_REPO}")

except Exception as e:
    print(f"✗ Error pushing to HuggingFace Hub: {e}")
    print("\nPlease ensure:")
    print("1. You're logged in: huggingface-cli login")
    print("2. Or set HF_TOKEN environment variable")
    print("3. Or pass token parameter to push_to_hub()")

    # Save locally as backup
    local_path = "seal_dataset_backup.json"
    with open(local_path, 'w') as f:
        json.dump(processed_data, f, indent=2)
    print(f"\n💾 Saved backup to {local_path}")

# ══════════════════════════════════════════════════════════════
# SAVE STATISTICS
# ══════════════════════════════════════════════════════════════

stats = {
    "total_chunks_attempted": NUM_CHUNKS,
    "successfully_processed": len(processed_data),
    "failed_chunks": len(failed_chunks),
    "total_questions": sum(len(item['questions']) for item in processed_data),
    "avg_questions_per_chunk": sum(len(item['questions']) for item in processed_data) / len(processed_data),
    "avg_chunk_length_words": sum(len(item['chunk'].split()) for item in processed_data) / len(processed_data)
}

print("\n" + "=" * 60)
print("FINAL STATISTICS")
print("=" * 60)
for key, value in stats.items():
    print(f"{key}: {value}")

# Save stats
with open("processing_stats.json", 'w') as f:
    json.dump(stats, f, indent=2)
print("\n💾 Statistics saved to processing_stats.json")