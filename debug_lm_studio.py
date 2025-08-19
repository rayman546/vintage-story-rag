#!/usr/bin/env python3
"""
Debug script to see what LM Studio is actually returning.
"""

import asyncio
import aiohttp
import json


async def debug_lm_studio():
    """Debug LM Studio API responses."""
    print("🔍 Debugging LM Studio API")
    print("=" * 40)
    
    base_url = "http://localhost:1234/v1"
    
    async with aiohttp.ClientSession() as session:
        # Test basic connection
        print(f"Testing connection to: {base_url}")
        
        try:
            # Test models endpoint
            models_url = f"{base_url}/models"
            print(f"\n📡 GET {models_url}")
            
            async with session.get(models_url) as response:
                print(f"Status: {response.status}")
                print(f"Headers: {dict(response.headers)}")
                
                if response.status == 200:
                    try:
                        data = await response.json()
                        print(f"JSON Response:")
                        print(json.dumps(data, indent=2))
                        
                        # Analyze structure
                        print(f"\nResponse Analysis:")
                        print(f"Type: {type(data)}")
                        
                        if isinstance(data, dict):
                            print(f"Keys: {list(data.keys())}")
                            if "data" in data:
                                print(f"data type: {type(data['data'])}")
                                if isinstance(data['data'], list):
                                    print(f"data length: {len(data['data'])}")
                                    if data['data']:
                                        print(f"First item: {data['data'][0]}")
                        elif isinstance(data, list):
                            print(f"List length: {len(data)}")
                            if data:
                                print(f"First item: {data[0]}")
                    
                    except Exception as e:
                        text = await response.text()
                        print(f"Failed to parse JSON: {e}")
                        print(f"Raw text: {text}")
                else:
                    text = await response.text()
                    print(f"Error response: {text}")
        
        except Exception as e:
            print(f"Connection failed: {e}")
        
        # Test completions endpoint to see if it's working
        print(f"\n📡 Testing completions endpoint")
        completions_url = f"{base_url}/completions"
        
        try:
            test_payload = {
                "model": "test",
                "prompt": "Hello",
                "max_tokens": 1
            }
            
            async with session.post(completions_url, json=test_payload) as response:
                print(f"Completions status: {response.status}")
                if response.status != 200:
                    text = await response.text()
                    print(f"Completions error: {text}")
        
        except Exception as e:
            print(f"Completions test failed: {e}")


if __name__ == "__main__":
    asyncio.run(debug_lm_studio())