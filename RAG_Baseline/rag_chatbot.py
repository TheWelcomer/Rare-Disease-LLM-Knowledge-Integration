#!/usr/bin/env python3
"""
ReCOP RAG Chatbot
Interactive chatbot using RAG with ChromaDB embeddings and a local LLM
"""

import os
import sys
from pathlib import Path
import torch
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


class RAGChatbot:
    def __init__(self,
                 chroma_db_path: str = "./recop_chromadb",
                 llm_model: str = "llama3",
                 embedding_model: str = "google/embeddinggemma-300m",
                 k_documents: int = 3):
        """
        Initialize the RAG chatbot

        Args:
            chroma_db_path: Path to ChromaDB vector store
            llm_model: Ollama model name to use for generation
            embedding_model: HuggingFace embedding model name
            k_documents: Number of documents to retrieve for context
        """
        self.chroma_db_path = chroma_db_path
        self.llm_model = llm_model
        self.embedding_model = embedding_model
        self.k_documents = k_documents

        print("🤖 Initializing ReCOP RAG Chatbot...")
        print("=" * 60)

        # Check GPU availability
        self.check_gpu()

        # Load components
        self.embeddings = self.load_embeddings()
        self.vector_store = self.load_vector_store()
        self.llm = self.load_llm()
        self.qa_chain = self.create_qa_chain()

        print("=" * 60)
        print("✅ RAG Chatbot ready!")
        print("=" * 60)

    def check_gpu(self):
        """Check GPU availability"""
        if torch.cuda.is_available():
            print(f"✅ GPU available: {torch.cuda.get_device_name(0)}")
        else:
            print("⚠️  Running on CPU (slower performance)")

    def load_embeddings(self):
        """Load the embedding model"""
        print(f"\n📥 Loading embedding model: {self.embedding_model}")

        model_kwargs = {
            'device': 'cuda' if torch.cuda.is_available() else 'cpu',
            'trust_remote_code': True  # Required for EmbeddingGemma
        }

        encode_kwargs = {
            'normalize_embeddings': True
        }

        try:
            embeddings = HuggingFaceEmbeddings(
                model_name=self.embedding_model,
                model_kwargs=model_kwargs,
                encode_kwargs=encode_kwargs
            )
            print("✅ Embedding model loaded")
            return embeddings
        except Exception as e:
            print(f"❌ Error loading embedding model: {e}")
            sys.exit(1)

    def load_vector_store(self):
        """Load the ChromaDB vector store"""
        print(f"\n📚 Loading vector store from: {self.chroma_db_path}")

        if not Path(self.chroma_db_path).exists():
            print(f"❌ Error: ChromaDB path does not exist: {self.chroma_db_path}")
            print("   Please run embedder.py first to generate the embeddings.")
            sys.exit(1)

        try:
            vector_store = Chroma(
                persist_directory=self.chroma_db_path,
                embedding_function=self.embeddings
            )

            doc_count = vector_store._collection.count()
            print(f"✅ Vector store loaded with {doc_count} documents")
            return vector_store
        except Exception as e:
            print(f"❌ Error loading vector store: {e}")
            sys.exit(1)

    def load_llm(self):
        """Load the Ollama LLM"""
        print(f"\n🧠 Connecting to Ollama LLM: {self.llm_model}")
        print("   Note: Make sure Ollama is running with 'ollama serve'")
        print(f"   and the model is installed with 'ollama pull {self.llm_model}'")

        try:
            llm = Ollama(
                model=self.llm_model,
                base_url="http://127.0.0.1:11434",
                timeout=120,
            )

            # Test the connection
            test_response = llm.invoke("Hello")
            print("✅ LLM connected and responding")
            return llm
        except Exception as e:
            print(f"❌ Error connecting to Ollama: {e}")
            print("\n💡 Troubleshooting:")
            print("   1. Check if Ollama is running: ps aux | grep ollama")
            print("   2. Start Ollama: ollama serve")
            print(f"   3. Install model: ollama pull {self.llm_model}")
            sys.exit(1)

    def create_qa_chain(self):
        """Create the QA chain with custom prompt"""
        print("\n🔗 Creating QA chain...")

        # Custom prompt template for better responses
        prompt_template = """Use the following pieces of context from the ReCOP dataset to answer the question at the end. 
If you don't know the answer based on the context provided, just say that you don't know - don't try to make up an answer.
Provide a clear and concise answer based on the retrieved information.

Context:
{context}

Question: {question}

Answer:"""

        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )

        try:
            qa_chain = RetrievalQA.from_chain_type(
                llm=self.llm,
                chain_type="stuff",
                retriever=self.vector_store.as_retriever(
                    search_kwargs={"k": self.k_documents}
                ),
                chain_type_kwargs={"prompt": PROMPT},
                return_source_documents=True
            )
            print("✅ QA chain created")
            return qa_chain
        except Exception as e:
            print(f"❌ Error creating QA chain: {e}")
            sys.exit(1)

    def query(self, question: str, show_sources: bool = True):
        """
        Query the RAG system

        Args:
            question: The question to ask
            show_sources: Whether to display source documents

        Returns:
            Dictionary with answer and source documents
        """
        try:
            result = self.qa_chain({"query": question})

            answer = result['result']
            source_docs = result.get('source_documents', [])

            # Display results
            print(f"\n{'=' * 60}")
            print(f"Question: {question}")
            print(f"{'=' * 60}")
            print(f"\n📝 Answer:\n{answer}\n")

            if show_sources and source_docs:
                print(f"{'=' * 60}")
                print(f"📚 Retrieved Context ({len(source_docs)} documents):")
                print(f"{'=' * 60}")
                for i, doc in enumerate(source_docs, 1):
                    print(f"\n[Document {i}]")
                    print(f"Content: {doc.page_content[:300]}...")
                    if doc.metadata:
                        print(f"Metadata: {doc.metadata}")
                print(f"\n{'=' * 60}")

            return {
                'answer': answer,
                'source_documents': source_docs
            }
        except Exception as e:
            print(f"❌ Error processing query: {e}")
            return None

    def interactive_mode(self):
        """Run the chatbot in interactive mode"""
        print("\n" + "=" * 60)
        print("🤖 RAG CHATBOT - Interactive Mode")
        print("=" * 60)
        print("Ask questions about the ReCOP dataset!")
        print("Commands:")
        print("  - Type your question and press Enter")
        print("  - Type 'quit' or 'exit' to exit")
        print("  - Type 'help' for more commands")
        print("=" * 60 + "\n")

        while True:
            try:
                question = input("\n💬 You: ").strip()

                if not question:
                    continue

                if question.lower() in ['quit', 'exit', 'q']:
                    print("\n👋 Goodbye!")
                    break

                if question.lower() == 'help':
                    print("\n📖 Available commands:")
                    print("  - Ask any question about the ReCOP dataset")
                    print("  - 'quit' / 'exit' / 'q' - Exit the chatbot")
                    print("  - 'help' - Show this help message")
                    print("  - 'stats' - Show vector store statistics")
                    continue

                if question.lower() == 'stats':
                    doc_count = self.vector_store._collection.count()
                    print(f"\n📊 Vector Store Statistics:")
                    print(f"   Total documents: {doc_count}")
                    print(f"   Embedding model: {self.embedding_model}")
                    print(f"   LLM model: {self.llm_model}")
                    print(f"   Retrieval K: {self.k_documents}")
                    continue

                # Process the query
                self.query(question, show_sources=True)

            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                continue


def main():
    """Main function"""
    import argparse

    parser = argparse.ArgumentParser(description="ReCOP RAG Chatbot")
    parser.add_argument(
        "--chroma-db",
        type=str,
        default="./recop_chromadb",
        help="Path to ChromaDB vector store"
    )
    parser.add_argument(
        "--llm-model",
        type=str,
        default="llama3",
        help="Ollama model name to use"
    )
    parser.add_argument(
        "--embedding-model",
        type=str,
        default="google/embeddinggemma-300m",
        help="HuggingFace embedding model name"
    )
    parser.add_argument(
        "--k-documents",
        type=int,
        default=3,
        help="Number of documents to retrieve"
    )
    parser.add_argument(
        "--query",
        type=str,
        help="Single query mode (non-interactive)"
    )

    args = parser.parse_args()

    # Initialize chatbot
    chatbot = RAGChatbot(
        chroma_db_path=args.chroma_db,
        llm_model=args.llm_model,
        embedding_model=args.embedding_model,
        k_documents=args.k_documents
    )

    # Run in single query or interactive mode
    if args.query:
        chatbot.query(args.query, show_sources=True)
    else:
        chatbot.interactive_mode()


if __name__ == "__main__":
    main()