import os
from typing import List
from code_parser import PythonCodeParser
from vector_store import VectorStore
from llm_client import LLMClient
from config import Config

class CodeRAGSystem:
    def __init__(self):
        self.parser = PythonCodeParser()
        self.vector_store = VectorStore(Config.EMBEDDING_MODEL)
        self.llm_client = LLMClient()
        self.is_indexed = False
    
    def index_codebase(self, codebase_path: str, save_path: str = "./index"):
        """Index a codebase for RAG queries"""
        print(f"Indexing codebase: {codebase_path}")
        
        # Parse codebase
        chunks = self.parser.parse_codebase(codebase_path)
        print(f"Extracted {len(chunks)} code chunks")
        
        if not chunks:
            raise ValueError("No code chunks found. Check if the path contains Python files.")
        
        # Build vector index
        self.vector_store.build_index(chunks)
        
        # Save index
        os.makedirs(save_path, exist_ok=True)
        self.vector_store.save_index(save_path)
        
        self.is_indexed = True
        print("Codebase indexing complete!")
        
        # Show some stats
        self._print_indexing_stats(chunks)
    
    def load_index(self, index_path: str = "./index"):
        """Load a previously built index"""
        self.vector_store.load_index(index_path)
        self.is_indexed = True
        print("Index loaded successfully!")
    
    def query(self, question: str, top_k: int = None) -> str:
        """Query the codebase and get an answer"""
        if not self.is_indexed:
            raise ValueError("Codebase not indexed yet. Run index_codebase() first.")
        
        top_k = top_k or Config.TOP_K_RESULTS
        
        print(f"\nQuery: {question}")
        print("Searching for relevant code sections...")
        
        # Retrieve relevant chunks
        relevant_chunks = self.vector_store.search(question, top_k)
        
        if not relevant_chunks:
            return "No relevant code sections found for your query."
        
        print(f"Found {len(relevant_chunks)} relevant sections")
        
        # Generate answer
        print("Generating response...")
        answer = self.llm_client.generate_answer(question, relevant_chunks)
        
        return answer
    
    def _print_indexing_stats(self, chunks: List):
        """Print statistics about the indexed codebase"""
        stats = {
            'total_chunks': len(chunks),
            'functions': len([c for c in chunks if c.chunk_type == 'function']),
            'classes': len([c for c in chunks if c.chunk_type == 'class']),
            'modules': len([c for c in chunks if c.chunk_type == 'module']),
            'files': len(set(c.file_path for c in chunks))
        }
        
        print("\n📊 INDEXING STATISTICS:")
        print(f"   📁 Files processed: {stats['files']}")
        print(f"   📦 Total chunks: {stats['total_chunks']}")
        print(f"   🔧 Functions: {stats['functions']}")
        print(f"   📋 Classes: {stats['classes']}")
        print(f"   📄 Modules: {stats['modules']}")