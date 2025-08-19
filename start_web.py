#!/usr/bin/env python3
"""
Startup script for the Vintage Story RAG Web Interface.

This script provides an easy way to start the web server with proper configuration.
"""

import os
import sys
import subprocess
from pathlib import Path

def check_requirements():
    """Check if all requirements are met."""
    
    print("🔍 Checking system requirements...")
    
    # Check if vector store exists
    vector_store_dir = Path("chroma_vs_wiki")
    if not vector_store_dir.exists():
        print("❌ Vector store not found at 'chroma_vs_wiki'")
        print("   Please run 'python ingest.py' first to create the vector store")
        return False
    
    print("✅ Vector store found")
    
    # Check if LM Studio is running (optional)
    try:
        import requests
        response = requests.get("http://localhost:1234/v1/models", timeout=2)
        if response.status_code == 200:
            print("✅ LM Studio is running and accessible")
        else:
            print("⚠️ LM Studio may not be running (will use fallback mode)")
    except:
        print("⚠️ LM Studio not accessible at localhost:1234 (will use fallback mode)")
    
    return True

def main():
    """Main startup function."""
    
    print("🏰 Vintage Story RAG Web Interface Startup")
    print("=" * 50)
    
    # Check requirements
    if not check_requirements():
        print("\n❌ Requirements not met. Please fix the issues above.")
        sys.exit(1)
    
    # Configuration
    host = os.getenv("HOST", "localhost")
    port = int(os.getenv("PORT", "8080"))
    
    print(f"\n🚀 Starting web server...")
    print(f"   Host: {host}")
    print(f"   Port: {port}")
    print(f"   Web Interface: http://{host}:{port}")
    print(f"   API Documentation: http://{host}:{port}/docs")
    print(f"   Alternative Docs: http://{host}:{port}/redoc")
    
    print(f"\n💡 Tips:")
    print(f"   - Press Ctrl+C to stop the server")
    print(f"   - Set HOST and PORT environment variables to customize")
    print(f"   - Ensure LM Studio is running for best experience")
    
    print(f"\n" + "=" * 50)
    
    try:
        # Start the server
        subprocess.run([
            sys.executable, "-m", "uvicorn", 
            "app:app",
            "--host", host,
            "--port", str(port),
            "--reload"
        ])
    except KeyboardInterrupt:
        print(f"\n\n🛑 Server stopped by user")
    except Exception as e:
        print(f"\n❌ Failed to start server: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()