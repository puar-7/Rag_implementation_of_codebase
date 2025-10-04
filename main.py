import argparse
import sys
from code_rag import CodeRAGSystem

def main():
    parser = argparse.ArgumentParser(description="Code RAG System - Understand codebases with AI")
    parser.add_argument('--index', type=str, help='Path to codebase to index')
    parser.add_argument('--load', type=str, help='Path to load existing index from')
    parser.add_argument('--query', type=str, help='Question to ask about the codebase')
    parser.add_argument('--interactive', action='store_true', help='Start interactive mode')
    
    args = parser.parse_args()
    
    rag_system = CodeRAGSystem()
    
    # Index codebase if requested
    if args.index:
        try:
            rag_system.index_codebase(args.index)
        except Exception as e:
            print(f"Error indexing codebase: {e}")
            return
    
    # Load existing index if requested
    if args.load:
        try:
            rag_system.load_index(args.load)
        except Exception as e:
            print(f"Error loading index: {e}")
            return
    
    # Handle single query
    if args.query:
        try:
            answer = rag_system.query(args.query)
            print("\n" + "="*80)
            print("ANSWER:")
            print("="*80)
            print(answer)
        except Exception as e:
            print(f"Error processing query: {e}")
        return
    
    # Interactive mode
    if args.interactive:
        if not rag_system.is_indexed:
            print("Please index a codebase first using --index or --load")
            return
        
        print("\n🚀 Code RAG System - Interactive Mode")
        print("Ask questions about your codebase (type 'quit' to exit)")
        print("="*60)
        
        while True:
            try:
                question = input("\n💬 Your question: ").strip()
                if question.lower() in ['quit', 'exit', 'q']:
                    break
                if not question:
                    continue
                
                answer = rag_system.query(question)
                print("\n" + "="*60)
                print("📝 ANSWER:")
                print("="*60)
                print(answer)
                
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error: {e}")
        
        print("\nGoodbye! 👋")
    
    # Show help if no arguments provided
    if not any([args.index, args.load, args.query, args.interactive]):
        parser.print_help()

if __name__ == "__main__":
    main()