#!/usr/bin/env python3
"""
Example script demonstrating the ask() function for automation.

This script shows how to use the simple ask() function interface
for programmatic access to the Vintage Story wiki RAG system.
"""

from cli import ask
import time

def main():
    """Demonstrate various ways to use the ask() function."""
    
    print("🤖 Vintage Story Wiki Automation Example")
    print("=" * 50)
    
    # Example 1: Simple query (default mode with reranking)
    print("\n1. Simple query (default mode):")
    result = ask("How do I make steel?", use_llm=False)
    
    if result['error']:
        print(f"❌ Error: {result['error']}")
        return
    
    print(f"Answer: {result['answer'][:200]}...")
    print(f"Confidence: {result['confidence']}")
    print(f"Response time: {result['response_time']:.3f}s")
    
    # Example 2: Verbose query with sources (default mode)
    print("\n2. Verbose query with sources:")
    result = ask("What animals can I domesticate?", verbose=True, use_llm=False)
    
    print(f"Answer: {result['answer'][:200]}...")
    print(f"Sources found: {len(result['sources'])}")
    for i, source in enumerate(result['sources'][:3], 1):
        print(f"  {i}. {source['title']} (relevance: {source.get('relevance_score', 0):.3f})")
    
    # Example 3: Retrieval-only mode
    print("\n3. Retrieval-only mode (no LLM):")
    result = ask("How do I mine copper ore?", use_llm=False)
    
    print(f"Answer: {result['answer'][:200]}...")
    print(f"Confidence: {result['confidence']}")
    print(f"Response time: {result['response_time']:.3f}s")
    
    # Example 4: Batch processing
    print("\n4. Batch processing multiple queries:")
    queries = [
        "What is bronze made of?",
        "How do I preserve food?",
        "What crops can I grow?"
    ]
    
    total_time = 0
    for i, query in enumerate(queries, 1):
        start = time.time()
        result = ask(query, use_llm=False)
        query_time = time.time() - start
        total_time += query_time
        
        print(f"  {i}. {query}")
        print(f"     Time: {query_time:.3f}s, Confidence: {result['confidence']}")
        
        if result['error']:
            print(f"     Error: {result['error']}")
    
    print(f"\nBatch processing completed in {total_time:.3f}s")
    print(f"Average time per query: {total_time/len(queries):.3f}s")
    
    # Example 5: Performance comparison (fast vs full mode)
    print("\n5. Performance comparison:")
    test_query = "How do I make bronze?"
    
    # Fast mode
    start = time.time()
    result_fast = ask(test_query, use_llm=False, fast_mode=True)
    fast_time = time.time() - start
    
    # Full mode
    start = time.time()
    result_full = ask(test_query, use_llm=False, fast_mode=False)
    full_time = time.time() - start
    
    print(f"  Fast mode: {fast_time:.3f}s (confidence: {result_fast['confidence']})")
    print(f"  Full mode: {full_time:.3f}s (confidence: {result_full['confidence']})")
    print(f"  Speed improvement: {full_time/fast_time:.1f}x faster")
    
    # Example 6: Error handling
    print("\n6. Error handling example:")
    result = ask("This is a test query", vector_store_dir="nonexistent_directory")
    
    if result['error']:
        print(f"Expected error: {result['error']}")
    else:
        print("Unexpected success!")


if __name__ == "__main__":
    main()