#!/usr/bin/env python3
"""
Test which models are actually loaded and ready for inference in LM Studio.
"""

import asyncio
import aiohttp
import json


async def test_model_inference(model_id: str):
    """Test if a model can actually generate text."""
    url = "http://localhost:1234/v1/completions"
    
    payload = {
        "model": model_id,
        "prompt": "Hello, how are you?",
        "max_tokens": 10,
        "temperature": 0.1
    }
    
    async with aiohttp.ClientSession() as session:
        try:
            async with session.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=30)) as response:
                if response.status == 200:
                    data = await response.json()
                    if "choices" in data and data["choices"]:
                        text = data["choices"][0].get("text", "").strip()
                        return True, text
                    return True, "No text generated"
                else:
                    error_text = await response.text()
                    return False, error_text
        except Exception as e:
            return False, str(e)


async def find_loaded_models():
    """Find which models are actually loaded and ready for inference."""
    print("🔍 Testing Which Models Are Actually Loaded")
    print("=" * 60)
    
    # Get list of available models
    async with aiohttp.ClientSession() as session:
        async with session.get("http://localhost:1234/v1/models") as response:
            if response.status != 200:
                print("❌ Failed to get models list")
                return
            
            data = await response.json()
            models = data.get("data", [])
    
    print(f"Testing {len(models)} models for actual inference capability...\n")
    
    loaded_models = []
    embedding_models = []
    failed_models = []
    
    for i, model_data in enumerate(models):
        model_id = model_data["id"]
        print(f"[{i+1}/{len(models)}] Testing: {model_id}")
        
        success, result = await test_model_inference(model_id)
        
        if success:
            if "embedding" in model_id.lower():
                embedding_models.append(model_id)
                print(f"   ✅ Embedding model (not for text generation)")
            else:
                loaded_models.append((model_id, result))
                print(f"   ✅ LOADED - Generated: '{result}'")
        else:
            failed_models.append((model_id, result))
            if "Model is not llm" in result:
                print(f"   ⚠️  Not an LLM (likely embedding model)")
            elif "not found" in result.lower():
                print(f"   ❌ Not loaded")
            else:
                print(f"   ❌ Error: {result[:100]}...")
    
    print(f"\n📊 Summary:")
    print(f"   🟢 Loaded LLM models: {len(loaded_models)}")
    print(f"   🔵 Embedding models: {len(embedding_models)}")
    print(f"   🔴 Failed/Not loaded: {len(failed_models)}")
    
    if loaded_models:
        print(f"\n🚀 Ready for Text Generation:")
        for model_id, sample_text in loaded_models:
            print(f"   • {model_id}")
            print(f"     Sample: '{sample_text}'")
    
    if embedding_models:
        print(f"\n🔤 Embedding Models:")
        for model_id in embedding_models:
            print(f"   • {model_id}")
    
    return loaded_models, embedding_models, failed_models


async def main():
    """Main test function."""
    try:
        loaded, embedding, failed = await find_loaded_models()
        
        if loaded:
            print(f"\n💡 Recommendation: Use '{loaded[0][0]}' for text generation")
        else:
            print(f"\n⚠️  No LLM models are currently loaded for text generation")
            print("   Load a model in LM Studio to enable text generation")
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    asyncio.run(main())