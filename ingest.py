#!/usr/bin/env python3
"""
Vintage Story RAG Ingestion Engine

This module handles the creation of optimized vector embeddings from processed
wiki articles using research-backed chunking strategies and the all-MiniLM-L6-v2
embedding model with ChromaDB for persistent storage.
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Generator
from tqdm import tqdm
import numpy as np

# LangChain imports for text processing
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document

# ChromaDB for vector storage
import chromadb
from chromadb.config import Settings

# Sentence transformers for embeddings
from sentence_transformers import SentenceTransformer

# Import our wiki processor
from download_wiki import VintageStoryWikiProcessor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class VintageStoryRAGIngester:
    """Handles the complete RAG ingestion pipeline for Vintage Story wiki content."""
    
    def __init__(
        self, 
        wiki_data_dir: str = "wiki_data",
        vector_store_dir: str = "chroma_vs_wiki",
        embedding_model_name: str = "all-MiniLM-L6-v2"
    ):
        """
        Initialize the RAG ingestion engine.
        
        Args:
            wiki_data_dir: Directory containing processed wiki JSONL data
            vector_store_dir: Directory for ChromaDB persistent storage
            embedding_model_name: Name of the sentence transformer model to use
        """
        self.wiki_data_dir = Path(wiki_data_dir)
        self.vector_store_dir = Path(vector_store_dir)
        self.embedding_model_name = embedding_model_name
        
        # Initialize wiki processor
        self.wiki_processor = VintageStoryWikiProcessor(data_dir=str(self.wiki_data_dir))
        
        # Text splitter configuration based on research findings
        # 400-character chunks with 50-character overlap (12.5% overlap)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=50,
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator=True,
            length_function=len
        )
        
        # Initialize embedding model
        logger.info(f"Loading embedding model: {self.embedding_model_name}")
        self.embedding_model = SentenceTransformer(self.embedding_model_name)
        
        # Get embedding dimension for ChromaDB configuration
        self.embedding_dimension = self.embedding_model.get_sentence_embedding_dimension()
        logger.info(f"Embedding dimension: {self.embedding_dimension}")
        
        # Initialize ChromaDB client with persistent storage
        self.vector_store_dir.mkdir(exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(
            path=str(self.vector_store_dir),
            settings=Settings(
                anonymized_telemetry=False,
                allow_reset=True
            )
        )
        
        # Collection name for Vintage Story wiki
        self.collection_name = "vintage_story_wiki"
        self.collection = None
    
    def _normalize_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Normalize embeddings to unit vectors for consistent similarity scores.
        
        Args:
            embeddings: Raw embeddings array
            
        Returns:
            np.ndarray: Normalized embeddings
        """
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        # Avoid division by zero
        norms = np.where(norms == 0, 1, norms)
        return embeddings / norms
    
    def _create_collection(self) -> None:
        """Create or get the ChromaDB collection for wiki embeddings."""
        try:
            # Try to get existing collection
            self.collection = self.chroma_client.get_collection(
                name=self.collection_name
            )
            logger.info(f"Using existing collection: {self.collection_name}")
            
        except Exception:
            # Create new collection if it doesn't exist
            logger.info(f"Creating new collection: {self.collection_name}")
            self.collection = self.chroma_client.create_collection(
                name=self.collection_name,
                metadata={
                    "description": "Vintage Story Wiki embeddings with all-MiniLM-L6-v2",
                    "embedding_model": self.embedding_model_name,
                    "chunk_size": 400,
                    "chunk_overlap": 50,
                    "embedding_dimension": self.embedding_dimension
                }
            )
    
    def _chunk_article(self, article: Dict) -> List[Document]:
        """
        Chunk a single article into optimized segments with metadata preservation.
        
        Args:
            article: Article data from wiki processor
            
        Returns:
            List[Document]: List of chunked documents with metadata
        """
        # Create LangChain document
        doc = Document(
            page_content=article['text'],
            metadata={
                'title': article['title'],
                'url': article['url'],
                'source': article['source'],
                'page_id': article.get('page_id', '')
            }
        )
        
        # Split the document into chunks
        chunks = self.text_splitter.split_documents([doc])
        
        # Add chunk-specific metadata
        for i, chunk in enumerate(chunks):
            chunk.metadata.update({
                'chunk_id': f"{article['title']}_{i}",
                'chunk_index': i,
                'total_chunks': len(chunks)
            })
        
        return chunks
    
    def _embed_chunks(self, chunks: List[Document]) -> np.ndarray:
        """
        Generate normalized embeddings for document chunks.
        
        Args:
            chunks: List of document chunks
            
        Returns:
            np.ndarray: Normalized embeddings array
        """
        # Extract text content for embedding
        texts = [chunk.page_content for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.embedding_model.encode(
            texts,
            show_progress_bar=False,
            convert_to_numpy=True
        )
        
        # Normalize embeddings to unit vectors
        normalized_embeddings = self._normalize_embeddings(embeddings)
        
        return normalized_embeddings
    
    def _batch_process_articles(self, batch_size: int = 100) -> Generator[tuple, None, None]:
        """
        Process articles in batches for memory efficiency.
        
        Args:
            batch_size: Number of articles to process in each batch
            
        Yields:
            tuple: (chunk_batch, embedding_batch, metadata_batch)
        """
        chunk_batch = []
        
        for article in self.wiki_processor.get_articles():
            # Chunk the article
            chunks = self._chunk_article(article)
            chunk_batch.extend(chunks)
            
            # Process batch when it reaches the target size
            if len(chunk_batch) >= batch_size:
                # Generate embeddings for the batch
                embeddings = self._embed_chunks(chunk_batch)
                
                # Prepare metadata
                metadatas = [chunk.metadata for chunk in chunk_batch]
                texts = [chunk.page_content for chunk in chunk_batch]
                ids = [chunk.metadata['chunk_id'] for chunk in chunk_batch]
                
                yield texts, embeddings, metadatas, ids
                
                # Reset batch
                chunk_batch = []
        
        # Process remaining chunks
        if chunk_batch:
            embeddings = self._embed_chunks(chunk_batch)
            metadatas = [chunk.metadata for chunk in chunk_batch]
            texts = [chunk.page_content for chunk in chunk_batch]
            ids = [chunk.metadata['chunk_id'] for chunk in chunk_batch]
            
            yield texts, embeddings, metadatas, ids
    
    def ingest_wiki_data(self, batch_size: int = 100) -> bool:
        """
        Ingest all wiki data into the vector store with optimized chunking.
        
        Args:
            batch_size: Number of chunks to process in each batch
            
        Returns:
            bool: True if ingestion successful, False otherwise
        """
        try:
            # Ensure we have processed wiki data
            if not self.wiki_processor.jsonl_output_path.exists():
                logger.error("No processed wiki data found. Run download_wiki.py first.")
                return False
            
            # Create or get collection
            self._create_collection()
            
            # Check if collection already has data
            existing_count = self.collection.count()
            if existing_count > 0:
                logger.info(f"Collection already contains {existing_count} embeddings")
                user_input = input("Do you want to reset and re-ingest? (y/N): ").strip().lower()
                if user_input == 'y':
                    logger.info("Resetting collection...")
                    self.chroma_client.delete_collection(self.collection_name)
                    self._create_collection()
                else:
                    logger.info("Using existing embeddings")
                    return True
            
            logger.info("Starting wiki data ingestion...")
            
            total_articles = self.wiki_processor.get_article_count()
            total_chunks = 0
            
            # Process articles in batches
            with tqdm(desc="Ingesting chunks", unit="chunks") as pbar:
                for texts, embeddings, metadatas, ids in self._batch_process_articles(batch_size):
                    # Add to ChromaDB
                    self.collection.add(
                        documents=texts,
                        embeddings=embeddings.tolist(),
                        metadatas=metadatas,
                        ids=ids
                    )
                    
                    batch_size_actual = len(texts)
                    total_chunks += batch_size_actual
                    pbar.update(batch_size_actual)
                    pbar.set_postfix({
                        'total_chunks': total_chunks,
                        'articles': total_articles
                    })
            
            logger.info(f"✅ Ingestion complete!")
            logger.info(f"📄 Processed {total_articles} articles into {total_chunks} chunks")
            logger.info(f"💾 Vector store saved to: {self.vector_store_dir}")
            
            # Verify the ingestion
            final_count = self.collection.count()
            logger.info(f"🔍 Verification: {final_count} embeddings in collection")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to ingest wiki data: {e}")
            return False
    
    def get_collection_info(self) -> Dict:
        """
        Get information about the current vector store collection.
        
        Returns:
            Dict: Collection metadata and statistics
        """
        try:
            if self.collection is None:
                self._create_collection()
            
            count = self.collection.count()
            metadata = self.collection.metadata
            
            return {
                'name': self.collection_name,
                'count': count,
                'metadata': metadata,
                'embedding_model': self.embedding_model_name,
                'embedding_dimension': self.embedding_dimension,
                'storage_path': str(self.vector_store_dir)
            }
            
        except Exception as e:
            logger.error(f"Failed to get collection info: {e}")
            return {}
    
    def test_retrieval(self, query: str, k: int = 5) -> List[Dict]:
        """
        Test the retrieval functionality with a sample query.
        
        Args:
            query: Test query string
            k: Number of results to retrieve
            
        Returns:
            List[Dict]: Retrieved documents with metadata
        """
        try:
            if self.collection is None:
                self._create_collection()
            
            # Generate query embedding
            query_embedding = self.embedding_model.encode([query])
            query_embedding = self._normalize_embeddings(query_embedding)
            
            # Search the collection
            results = self.collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=k,
                include=['documents', 'metadatas', 'distances']
            )
            
            # Format results
            retrieved_docs = []
            for i in range(len(results['documents'][0])):
                retrieved_docs.append({
                    'document': results['documents'][0][i],
                    'metadata': results['metadatas'][0][i],
                    'distance': results['distances'][0][i],
                    'similarity': 1 - results['distances'][0][i]  # Convert distance to similarity
                })
            
            return retrieved_docs
            
        except Exception as e:
            logger.error(f"Failed to test retrieval: {e}")
            return []
    
    def reset_collection(self) -> bool:
        """
        Reset the vector store collection (delete all data).
        
        Returns:
            bool: True if reset successful, False otherwise
        """
        try:
            logger.info(f"Resetting collection: {self.collection_name}")
            self.chroma_client.delete_collection(self.collection_name)
            self._create_collection()
            logger.info("✅ Collection reset successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to reset collection: {e}")
            return False


def main():
    """Main entry point for RAG ingestion."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Ingest Vintage Story wiki into vector store")
    parser.add_argument("--wiki-data-dir", default="wiki_data",
                       help="Directory containing processed wiki data")
    parser.add_argument("--vector-store-dir", default="chroma_vs_wiki",
                       help="Directory for vector store persistence")
    parser.add_argument("--batch-size", type=int, default=100,
                       help="Batch size for processing chunks")
    parser.add_argument("--test-query", type=str,
                       help="Test query to run after ingestion")
    parser.add_argument("--reset", action="store_true",
                       help="Reset the vector store before ingestion")
    parser.add_argument("--info-only", action="store_true",
                       help="Only show collection information")
    
    args = parser.parse_args()
    
    # Initialize ingester
    ingester = VintageStoryRAGIngester(
        wiki_data_dir=args.wiki_data_dir,
        vector_store_dir=args.vector_store_dir
    )
    
    if args.info_only:
        # Show collection information
        info = ingester.get_collection_info()
        print("📊 Collection Information:")
        for key, value in info.items():
            print(f"  {key}: {value}")
        return
    
    if args.reset:
        # Reset collection
        if not ingester.reset_collection():
            print("❌ Failed to reset collection!")
            exit(1)
    
    # Run ingestion
    success = ingester.ingest_wiki_data(batch_size=args.batch_size)
    
    if success:
        print("✅ Wiki ingestion completed successfully!")
        
        # Show collection info
        info = ingester.get_collection_info()
        print(f"📄 Total chunks: {info['count']}")
        print(f"🧠 Embedding model: {info['embedding_model']}")
        print(f"📐 Embedding dimension: {info['embedding_dimension']}")
        print(f"💾 Storage path: {info['storage_path']}")
        
        # Run test query if provided
        if args.test_query:
            print(f"\n🔍 Testing retrieval with query: '{args.test_query}'")
            results = ingester.test_retrieval(args.test_query, k=3)
            
            for i, result in enumerate(results, 1):
                print(f"\n--- Result {i} (similarity: {result['similarity']:.3f}) ---")
                print(f"Title: {result['metadata']['title']}")
                print(f"Text: {result['document'][:200]}...")
                
    else:
        print("❌ Wiki ingestion failed!")
        exit(1)


if __name__ == "__main__":
    main()