# Vintage Story Wiki RAG System - Enhanced Specification

## 1. Product Requirements Document (PRD)

### Vision
Provide Vintage Story players with a 100% offline, privacy-first "chat with the entire Vintage Story Wiki" experience on their own hardware using modern RAG best practices.

### Core Job Story
When I'm deep in a single-player world without internet, I want to ask the VS wiki anything and get instant, accurate answers so I can keep playing without alt-tabbing or searching through documentation.

### Primary Features
1. **One-click wiki ingestion**: Download and process the entire Vintage Story Wikipedia dump
2. **Optimized vector storage**: ChromaDB with domain-tuned embeddings and smart chunking
3. **Local LLM inference**: LM Studio-hosted Qwen3-4B model for natural language responses
4. **Dual interfaces**: CLI tool and clean web UI (localhost:8080) for querying
5. **100% offline operation**: No external calls once installed and configured
6. **Fast retrieval**: Sub-100ms average response time with reranking for accuracy

### Enhanced Features (Based on 2024 Best Practices)
- **Smart chunking**: Recursive character splitting with contextual overlap
- **Reranking pipeline**: Cross-encoder reranker for improved answer quality
- **Embedding optimization**: Normalized embeddings with domain-specific fine-tuning
- **Query expansion**: Automatic query reformulation for better retrieval
- **Answer validation**: Confidence scoring and source attribution

### Non-Goals
- Real-time wiki updates or synchronization
- Multi-user cloud hosting or collaboration features
- Voice input/output capabilities
- Mobile applications or responsive design
- Integration with game client

### Success Metrics
- **Performance**: <100ms average retrieval latency
- **Quality**: Answer judged "helpful" in ≥85% of 50 diverse test questions
- **Coverage**: Successfully answers questions across all major VS topics
- **Reliability**: 99.9% uptime for local services

---

## 2. Technical Architecture

\`\`\`mermaid
graph TD
    A[VS Wiki XML Dump] -->|WikiExtractor| B[Clean Text Articles]
    B -->|Smart Chunking| C[Contextual Chunks]
    C -->|Embedding Pipeline| D[ChromaDB Vector Store]
    D -->|Similarity Search| E[Retrieved Chunks]
    E -->|Cross-Encoder Reranker| F[Ranked Results]
    F -->|Context Assembly| G[LM Studio API]
    G -->|Qwen3-4B| H[Generated Answer]
    H --> I[CLI/Web Interface]
    
    J[Query] -->|Query Expansion| K[Enhanced Query]
    K --> D
\`\`\`

---

## 3. Technology Stack (2024 Optimized)

| Component | Technology | Rationale |
|-----------|------------|-----------|
| **LLM Runtime** | LM Studio | Local inference, OpenAI-compatible API, better resource management than Ollama |
| **LLM Model** | Qwen3-4B-Instruct | Latest model, excellent reasoning, 4B params for efficiency |
| **Embeddings** | all-MiniLM-L6-v2 | 384-dim, fast inference, good domain adaptation |
| **Vector DB** | ChromaDB | Python-native, persistent, 13% faster than Faiss for queries |
| **Orchestration** | LangChain | Mature ecosystem, excellent retriever abstractions |
| **Reranker** | sentence-transformers/ms-marco-MiniLM-L-6-v2 | Cross-encoder for precision |
| **Web Framework** | FastAPI | Async support, automatic OpenAPI docs, production-ready |
| **Data Processing** | WikiExtractor + custom pipeline | Clean text extraction with metadata preservation |

---

## 4. Implementation Plan

### 4.1 Environment Setup (10 minutes)

\`\`\`bash
# Create isolated environment
python3.11 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies with pinned versions
pip install --upgrade pip
pip install -r requirements.txt
\`\`\`

**requirements.txt:**
\`\`\`txt
chromadb==0.4.22
langchain==0.1.0
langchain-community==0.0.13
sentence-transformers==2.2.2
fastapi==0.108.0
uvicorn==0.25.0
requests==2.31.0
tqdm==4.66.1
beautifulsoup4==4.12.2
lxml==4.9.3
numpy==1.24.3
openai==1.6.1
\`\`\`

### 4.2 Wiki Data Acquisition & Processing (45 minutes)

**download_wiki.py:**
\`\`\`python
import requests
import xml.etree.ElementTree as ET
from pathlib import Path
import json
from tqdm import tqdm
from bs4 import BeautifulSoup
import re

class VintageStoryWikiProcessor:
    def __init__(self, output_dir="./wiki_data"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
    def download_wiki_dump(self):
        """Download the complete VS wiki dump"""
        url = "https://wiki.vintagestory.at/Special:Export"
        # Implementation for downloading all pages
        pass
        
    def clean_wiki_text(self, raw_text):
        """Clean and normalize wiki markup"""
        # Remove wiki markup, templates, etc.
        soup = BeautifulSoup(raw_text, 'html.parser')
        text = soup.get_text()
        # Additional cleaning
        text = re.sub(r'\{\{[^}]*\}\}', '', text)  # Remove templates
        text = re.sub(r'\[\[([^|\]]*\|)?([^\]]*)\]\]', r'\2', text)  # Clean links
        return text.strip()
        
    def process_dump_to_jsonl(self, xml_file):
        """Convert XML dump to clean JSONL format"""
        articles = []
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        for page in tqdm(root.findall('.//page')):
            title = page.find('title').text
            text_elem = page.find('.//text')
            if text_elem is not None:
                raw_text = text_elem.text or ""
                clean_text = self.clean_wiki_text(raw_text)
                if len(clean_text) > 100:  # Filter out stubs
                    articles.append({
                        'title': title,
                        'text': clean_text,
                        'url': f"https://wiki.vintagestory.at/wiki/{title.replace(' ', '_')}"
                    })
        
        # Save to JSONL
        output_file = self.output_dir / "vs_wiki_articles.jsonl"
        with open(output_file, 'w', encoding='utf-8') as f:
            for article in articles:
                f.write(json.dumps(article, ensure_ascii=False) + '\n')
                
        return output_file
\`\`\`

### 4.3 Smart Chunking & Embedding Pipeline (30 minutes)

**ingest.py:**
\`\`\`python
from langchain_community.document_loaders import JSONLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from sentence_transformers import CrossEncoder
import json
from pathlib import Path
from tqdm import tqdm

class VintageStoryRAGIngester:
    def __init__(self):
        # Optimized chunking based on 2024 research
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=400,  # Smaller chunks for better precision
            chunk_overlap=50,  # Minimal overlap as per research
            separators=["\n\n", "\n", ". ", " ", ""],
            keep_separator=True
        )
        
        # Use efficient embedding model
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}  # Unit length normalization
        )
        
        self.persist_directory = "./chroma_vs_wiki"
        
    def load_and_chunk_documents(self, jsonl_file):
        """Load articles and create optimized chunks"""
        documents = []
        
        with open(jsonl_file, 'r', encoding='utf-8') as f:
            for line in tqdm(f, desc="Loading articles"):
                article = json.loads(line)
                # Create document with metadata
                doc_text = f"Title: {article['title']}\n\n{article['text']}"
                chunks = self.text_splitter.create_documents(
                    [doc_text],
                    metadatas=[{
                        'title': article['title'],
                        'url': article['url'],
                        'source': 'vintage_story_wiki'
                    }]
                )
                documents.extend(chunks)
                
        return documents
    
    def create_vector_store(self, documents):
        """Create and persist ChromaDB vector store"""
        print(f"Creating vector store with {len(documents)} chunks...")
        
        vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory,
            collection_name="vintage_story_wiki"
        )
        
        # Explicitly persist
        vectorstore.persist()
        print(f"Vector store created and persisted to {self.persist_directory}")
        return vectorstore

def main():
    ingester = VintageStoryRAGIngester()
    
    # Load and process documents
    jsonl_file = "./wiki_data/vs_wiki_articles.jsonl"
    documents = ingester.load_and_chunk_documents(jsonl_file)
    
    # Create vector store
    vectorstore = ingester.create_vector_store(documents)
    
    print("Ingestion complete!")

if __name__ == "__main__":
    main()
\`\`\`

### 4.4 Enhanced Query Engine (25 minutes)

**query_engine.py:**
\`\`\`python
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from sentence_transformers import CrossEncoder
import openai
from typing import List, Dict, Any
import json

class VintageStoryQueryEngine:
    def __init__(self, lm_studio_url="http://localhost:1234/v1"):
        # Initialize embeddings (same as ingestion)
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        
        # Load vector store
        self.vectorstore = Chroma(
            persist_directory="./chroma_vs_wiki",
            embedding_function=self.embeddings,
            collection_name="vintage_story_wiki"
        )
        
        # Initialize reranker for precision
        self.reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
        
        # Configure LM Studio client
        self.client = openai.OpenAI(
            base_url=lm_studio_url,
            api_key="lm-studio"  # LM Studio doesn't require real API key
        )
        
        # Optimized retrieval parameters
        self.retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 10}  # Retrieve more for reranking
        )
        
    def expand_query(self, query: str) -> str:
        """Expand query with domain-specific terms"""
        # Simple query expansion - could be enhanced with synonyms
        vs_terms = {
            "steel": "steel blister steel iron",
            "food": "food cooking nutrition hunger",
            "animals": "animals livestock creatures mobs",
            "mining": "mining ores prospecting geology"
        }
        
        expanded = query
        for term, expansion in vs_terms.items():
            if term in query.lower():
                expanded += f" {expansion}"
                
        return expanded
    
    def rerank_documents(self, query: str, documents: List[Any]) -> List[Any]:
        """Rerank retrieved documents using cross-encoder"""
        if not documents:
            return documents
            
        # Prepare pairs for reranking
        pairs = [(query, doc.page_content) for doc in documents]
        scores = self.reranker.predict(pairs)
        
        # Sort by score (descending)
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Return top 5 reranked documents
        return [doc for doc, score in scored_docs[:5]]
    
    def generate_answer(self, query: str, context_docs: List[Any]) -> Dict[str, Any]:
        """Generate answer using LM Studio"""
        # Prepare context
        context = "\n\n".join([
            f"Source: {doc.metadata.get('title', 'Unknown')}\n{doc.page_content}"
            for doc in context_docs
        ])
        
        # Optimized prompt for Qwen3
        prompt = f"""You are an expert Vintage Story assistant. Answer the user's question using ONLY the provided context from the Vintage Story wiki.

Context:
{context}

Question: {query}

Instructions:
- Provide a clear, accurate answer based solely on the context
- If the context doesn't contain enough information, say so
- Include specific details like recipes, coordinates, or steps when available
- Mention relevant source articles when helpful

Answer:"""

        try:
            response = self.client.chat.completions.create(
                model="qwen3-4b-instruct",  # Adjust based on loaded model
                messages=[{"role": "user", "content": prompt}],
                temperature=0.7,
                max_tokens=500,
                top_p=0.8
            )
            
            answer = response.choices[0].message.content
            
            return {
                "answer": answer,
                "sources": [doc.metadata for doc in context_docs],
                "confidence": "high" if len(context_docs) >= 3 else "medium"
            }
            
        except Exception as e:
            return {
                "answer": f"Error generating answer: {str(e)}",
                "sources": [],
                "confidence": "error"
            }
    
    def query(self, question: str) -> Dict[str, Any]:
        """Main query method with full pipeline"""
        # Expand query
        expanded_query = self.expand_query(question)
        
        # Retrieve documents
        retrieved_docs = self.retriever.get_relevant_documents(expanded_query)
        
        # Rerank for precision
        reranked_docs = self.rerank_documents(question, retrieved_docs)
        
        # Generate answer
        result = self.generate_answer(question, reranked_docs)
        
        return result

# Global instance for CLI/API use
query_engine = VintageStoryQueryEngine()

def ask(question: str) -> str:
    """Simple interface for CLI"""
    result = query_engine.query(question)
    return result["answer"]
\`\`\`

### 4.5 CLI & Web Interface (15 minutes)

**cli.py:**
\`\`\`python
#!/usr/bin/env python3
import sys
import argparse
from query_engine import query_engine

def main():
    parser = argparse.ArgumentParser(description="Query the Vintage Story Wiki")
    parser.add_argument("query", nargs="+", help="Your question about Vintage Story")
    parser.add_argument("--verbose", "-v", action="store_true", help="Show sources and confidence")
    
    args = parser.parse_args()
    question = " ".join(args.query)
    
    print(f"🔍 Searching for: {question}")
    print("=" * 50)
    
    result = query_engine.query(question)
    
    print(result["answer"])
    
    if args.verbose:
        print("\n" + "=" * 50)
        print(f"Confidence: {result['confidence']}")
        print("Sources:")
        for source in result["sources"]:
            print(f"  - {source.get('title', 'Unknown')} ({source.get('url', 'No URL')})")

if __name__ == "__main__":
    main()
\`\`\`

**app.py (FastAPI Web Interface):**
\`\`\`python
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from query_engine import query_engine
import uvicorn

app = FastAPI(title="Vintage Story Wiki RAG", version="1.0.0")

class QueryRequest(BaseModel):
    query: str
    include_sources: bool = False

class QueryResponse(BaseModel):
    answer: str
    sources: list = []
    confidence: str = "medium"

@app.post("/api/query", response_model=QueryResponse)
async def query_wiki(request: QueryRequest):
    """Query the Vintage Story wiki"""
    try:
        result = query_engine.query(request.query)
        
        response = QueryResponse(
            answer=result["answer"],
            confidence=result["confidence"]
        )
        
        if request.include_sources:
            response.sources = result["sources"]
            
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/", response_class=HTMLResponse)
async def root():
    """Simple web interface"""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Vintage Story Wiki RAG</title>
        <style>
            body { font-family: Arial, sans-serif; max-width: 800px; margin: 0 auto; padding: 20px; }
            .query-box { width: 100%; padding: 10px; margin: 10px 0; }
            .answer-box { background: #f5f5f5; padding: 15px; margin: 10px 0; border-radius: 5px; }
            button { padding: 10px 20px; background: #007cba; color: white; border: none; border-radius: 5px; cursor: pointer; }
            button:hover { background: #005a87; }
        </style>
    </head>
    <body>
        <h1>🏺 Vintage Story Wiki Assistant</h1>
        <p>Ask anything about Vintage Story!</p>
        
        <input type="text" id="queryInput" class="query-box" placeholder="How do I make steel?" />
        <button onclick="askQuestion()">Ask</button>
        
        <div id="answer" class="answer-box" style="display:none;"></div>
        
        <script>
            async function askQuestion() {
                const query = document.getElementById('queryInput').value;
                if (!query) return;
                
                const answerDiv = document.getElementById('answer');
                answerDiv.style.display = 'block';
                answerDiv.innerHTML = 'Thinking...';
                
                try {
                    const response = await fetch('/api/query', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ query: query, include_sources: true })
                    });
                    
                    const result = await response.json();
                    answerDiv.innerHTML = `
                        <strong>Answer:</strong><br>
                        ${result.answer.replace(/\\n/g, '<br>')}
                        <br><br>
                        <small><strong>Confidence:</strong> ${result.confidence}</small>
                    `;
                } catch (error) {
                    answerDiv.innerHTML = 'Error: ' + error.message;
                }
            }
            
            document.getElementById('queryInput').addEventListener('keypress', function(e) {
                if (e.key === 'Enter') askQuestion();
            });
        </script>
    </body>
    </html>
    """

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "message": "Vintage Story RAG is running"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8080)
\`\`\`

### 4.6 Automation & Setup Scripts

**Makefile:**
```makefile
.PHONY: install download ingest serve test clean

# Install dependencies
install:
	python3 -m venv venv
	./venv/bin/pip install --upgrade pip
	./venv/bin/pip install -r requirements.txt

# Download and process wiki data
download:
	./venv/bin/python download_wiki.py

# Create vector embeddings
ingest:
	./venv/bin/python ingest.py

# Start web server
serve:
	./venv/bin/python app.py

# Run test queries
test:
	./venv/bin/python cli.py "How do I make steel?"
	./venv/bin/python cli.py "What animals can I domesticate?"
	./venv/bin/python cli.py "How do I find copper ore?"

# Clean generated files
clean:
	rm -rf ./wiki_data ./chroma_vs_wiki ./venv

# Full setup pipeline
setup: install download ingest
	@echo "Setup complete! Run 'make serve' to start the web interface"
