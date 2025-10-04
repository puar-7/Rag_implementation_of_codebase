# llm_client.py (Updated)

from openai import OpenAI
from typing import List, Tuple
from config import Config
from code_parser import CodeChunk

class LLMClient:
    def __init__(self):
        # This is the main change: initializing the client with OpenRouter's URL
        self.client = OpenAI(
            base_url="https://openrouter.ai/api/v1",
            api_key=Config.OPENAI_API_KEY,
        )
        self.model = Config.LLM_MODEL
    
    def generate_answer(self, query: str, relevant_chunks: List[Tuple[CodeChunk, float]]) -> str:
        """Generate answer using retrieved code chunks"""
        
        # Prepare context from relevant chunks
        context = self._prepare_context(relevant_chunks)
        
        # Create prompt
        prompt = self._create_prompt(query, context)
        
        try:
            # Use the initialized client instance to make the call
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": self._get_system_prompt()},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=Config.MAX_TOKENS,
                temperature=0.1
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Error generating response: {e}"
    
    def _prepare_context(self, relevant_chunks: List[Tuple[CodeChunk, float]]) -> str:
        """Prepare context from retrieved chunks"""
        context = "RELEVANT CODE SECTIONS:\n\n"
        
        for i, (chunk, score) in enumerate(relevant_chunks, 1):
            context += f"--- CODE SECTION {i} ---\n"
            context += f"File: {chunk.file_path}\n"
            context += f"Lines: {chunk.start_line}-{chunk.end_line}\n"
            context += f"Type: {chunk.chunk_type}\n"
            if chunk.function_name:
                context += f"Function: {chunk.function_name}\n"
            if chunk.class_name:
                context += f"Class: {chunk.class_name}\n"
            context += f"Relevance Score: {score:.3f}\n"
            context += f"\n{chunk.content}\n\n"
        
        return context
    
    def _create_prompt(self, query: str, context: str) -> str:
        """Create the main prompt"""
        return f"""Based on the provided code sections, please answer the following question:

{query}

{context}

Please provide a comprehensive answer that:
1. Directly answers the question
2. References specific files and line numbers when relevant
3. Explains the code functionality clearly
4. Points to the exact code sections that support your answer

If you cannot find relevant information in the provided code sections, please state that clearly.
"""
    
    def _get_system_prompt(self) -> str:
        """Get the system prompt"""
        return """You are an expert code analyst helping developers understand codebases. 

Your role is to:
- Analyze code sections and provide clear explanations
- Answer questions about code functionality, structure, and relationships
- Always reference specific files and line numbers when making claims
- Explain complex code concepts in simple terms
- Point out important patterns, potential issues, or best practices when relevant

Be precise, helpful, and always ground your answers in the actual code provided."""