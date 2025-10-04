import faiss
import numpy as np
import pickle
from typing import List, Tuple
from sentence_transformers import SentenceTransformer
from code_parser import CodeChunk

class VectorStore:
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(embedding_model)
        self.index = None
        self.chunks = []
        self.dimension = None
    
    def build_index(self, chunks: List[CodeChunk]):
        """Build FAISS index from code chunks"""
        print(f"Building embeddings for {len(chunks)} chunks...")
        
        # Create embeddings
        texts = [chunk.content for chunk in chunks]
        embeddings = self.model.encode(texts, show_progress_bar=True)
        
        # Initialize FAISS index
        self.dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(self.dimension)
        
        # Add embeddings to index
        self.index.add(embeddings.astype('float32'))
        self.chunks = chunks
        
        print(f"Index built with {self.index.ntotal} vectors")
    
    def search(self, query: str, k: int = 5) -> List[Tuple[CodeChunk, float]]:
        """Search for relevant code chunks"""
        if not self.index:
            raise ValueError("Index not built yet")
        
        # Encode query
        query_embedding = self.model.encode([query])
        
        # Search
        scores, indices = self.index.search(query_embedding.astype('float32'), k)
        
        # Return results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))
        
        return results
    
    def save_index(self, path: str):
        """Save index and chunks to disk"""
        faiss.write_index(self.index, f"{path}/index.faiss")
        with open(f"{path}/chunks.pkl", 'wb') as f:
            pickle.dump(self.chunks, f)
        print(f"Index saved to {path}")
    
    def load_index(self, path: str):
        """Load index and chunks from disk"""
        self.index = faiss.read_index(f"{path}/index.faiss")
        with open(f"{path}/chunks.pkl", 'rb') as f:
            self.chunks = pickle.load(f)
        print(f"Index loaded from {path}")