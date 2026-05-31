import os
import json
import httpx
import asyncio

async def list_models():
    api_key = os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        print("Error: GOOGLE_API_KEY environment variable not set.")
        return

    # Try both v1 and v1beta as some models are only in one or the other
    versions = ["v1", "v1beta"]
    
    for version in versions:
        url = f"https://generativelanguage.googleapis.com/{version}/models?key={api_key}"
        print(f"\n--- Fetching models from {version} ---")
        
        async with httpx.AsyncClient() as client:
            try:
                r = await client.get(url)
                if r.status_code != 200:
                    print(f"Error ({r.status_code}): {r.text}")
                    continue
                
                data = r.json()
                models = data.get("models", [])
                
                if not models:
                    print("No models found.")
                    continue
                
                for model in models:
                    name = model.get("name", "unknown")
                    methods = model.get("supportedGenerationMethods", [])
                    print(f"- {name}")
                    print(f"  Methods: {', '.join(methods)}")
                    
            except Exception as e:
                print(f"Failed to fetch {version}: {e}")

if __name__ == "__main__":
    asyncio.run(list_models())
