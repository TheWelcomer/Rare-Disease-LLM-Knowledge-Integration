#!/usr/bin/env python3
"""
ReCOP Dataset Embedding Script
Loads the ReCOP dataset and creates ChromaDB embeddings using EmbeddingGemma-300m
"""

import os
import sys
from pathlib import Path
from typing import List
import torch
from datasets import load_dataset
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.docstore.document import Document
from tqdm import tqdm


def check_gpu():
    """Verify GPU availability"""
    if torch.cuda.is_available():
        print(f"✅ GPU available: {torch.cuda.get_device_name(0)}")
        print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")
        return True
    else:
        print("⚠️  Warning: No GPU available, using CPU (this will be slow)")
        return False


def load_recop_dataset(split: str = "train"):
    """Load the ReCOP dataset from HuggingFace"""
    print(f"\n📥 Loading ReCOP dataset (split: {split})...")
    try:
        dataset = load_dataset("guan-wang/ReCOP", split=split)
        print(f"✅ Loaded {len(dataset)} documents")
        return dataset
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        sys.exit(1)


def prepare_documents(dataset) -> List[Document]:
    """Convert dataset to LangChain Document format"""
    print("\n📄 Preparing documents...")
    documents = []

    for idx, item in enumerate(tqdm(dataset, desc="Processing documents")):
        # Extract the content from the 'contents' column
        content = item.get('contents', '')

        if not content or not content.strip():
            print(f"⚠️  Warning: Empty content at index {idx}, skipping")
            continue

        # Create metadata with all available fields except contents
        metadata = {
            "id": idx,
            "source": "ReCOP",
        }

        # Add any other fields from the dataset as metadata
        for key, value in item.items():
            if key != 'contents' and value is not None:
                # Convert to string if not already
                metadata[key] = str(value) if not isinstance(value, str) else value

        doc = Document(
            page_content=content,
            metadata=metadata
        )
        documents.append(doc)

    print(f"✅ Prepared {len(documents)} documents")
    return documents


def create_embeddings(documents: List[Document], output_dir: str = "./recop_chromadb"):
    """Create ChromaDB vector store with embeddings"""
    print(f"\n🔧 Initializing embedding model: google/embeddinggemma-300m")

    # Initialize the EmbeddingGemma model
    # EmbeddingGemma is an encoder model specifically designed for embeddings
    model_kwargs = {
        'device': 'cuda' if torch.cuda.is_available() else 'cpu',
        'trust_remote_code': True  # Required for EmbeddingGemma
    }

    encode_kwargs = {
        'normalize_embeddings': True,
        'batch_size': 32  # Adjust based on GPU memory
    }

    try:
        embeddings = HuggingFaceEmbeddings(
            model_name="google/embeddinggemma-300m",
            model_kwargs=model_kwargs,
            encode_kwargs=encode_kwargs
        )
        print("✅ EmbeddingGemma model initialized")
    except Exception as e:
        print(f"❌ Error initializing embedding model: {e}")
        sys.exit(1)

    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"\n🚀 Creating vector store at: {output_path.absolute()}")
    print("   This may take a while depending on dataset size...")

    # Process in batches to avoid memory issues
    batch_size = 100
    vector_store = None

    for i in tqdm(range(0, len(documents), batch_size), desc="Creating embeddings"):
        batch = documents[i:i + batch_size]

        try:
            if vector_store is None:
                # Create initial vector store
                vector_store = Chroma.from_documents(
                    documents=batch,
                    embedding=embeddings,
                    persist_directory=str(output_path)
                )
            else:
                # Add to existing vector store
                vector_store.add_documents(documents=batch)

            # Periodically persist to disk
            if (i + batch_size) % 500 == 0:
                vector_store.persist()
                print(f"   💾 Persisted {i + batch_size} documents")

        except Exception as e:
            print(f"❌ Error processing batch {i}-{i + batch_size}: {e}")
            continue

    # Final persist
    if vector_store:
        vector_store.persist()
        print(f"\n✅ Vector store created and persisted at: {output_path.absolute()}")

        # Verify the vector store
        doc_count = vector_store._collection.count()
        print(f"   📊 Total documents in vector store: {doc_count}")

        return vector_store
    else:
        print("❌ Failed to create vector store")
        sys.exit(1)


def main():
    """Main execution function"""
    print("=" * 60)
    print("ReCOP Dataset Embedding Generation")
    print("=" * 60)

    # Check GPU availability
    gpu_available = check_gpu()

    # Load dataset
    dataset = load_recop_dataset(split="train")

    # Prepare documents
    documents = prepare_documents(dataset)

    if not documents:
        print("❌ No valid documents found. Exiting.")
        sys.exit(1)

    # Create embeddings and vector store
    output_dir = "./recop_chromadb"
    vector_store = create_embeddings(documents, output_dir)

    # Test query to verify it works
    print("\n🧪 Testing vector store with sample query...")
    try:
        test_results = vector_store.similarity_search("test query", k=1)
        if test_results:
            print("✅ Vector store is functional")
            print(f"   Sample result preview: {test_results[0].page_content[:100]}...")
        else:
            print("⚠️  Warning: Query returned no results")
    except Exception as e:
        print(f"⚠️  Warning: Test query failed: {e}")

    print("\n" + "=" * 60)
    print("✅ EMBEDDING GENERATION COMPLETE!")
    print("=" * 60)
    print(f"📁 ChromaDB location: {Path(output_dir).absolute()}")
    print(f"📊 Total documents embedded: {len(documents)}")
    print("\nYou can now use these embeddings for RAG queries.")
    print("=" * 60)


if __name__ == "__main__":
    main()