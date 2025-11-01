import os
from dotenv import load_dotenv
from pathlib import Path

print("Testing environment variables...")

# Try to load .env file
env_path = Path(__file__).parent / '.env'
print(f"Looking for .env file at: {env_path}")

if env_path.exists():
    print(".env file found!")
    load_dotenv(dotenv_path=env_path, override=True)
    
    # Read the file directly to verify its contents
    print("\nContents of .env file:")
    print("-" * 50)
    with open(env_path, 'r') as f:
        print(f.read().strip())
    print("-" * 50)
    
    # Check if the key is loaded
    api_key = os.getenv('GEMINI_API_KEY')
    print(f"\nGEMINI_API_KEY in environment: {'*' * 8 + api_key[-4:] if api_key else 'Not found'}")
    
    # Try to make a simple API call
    if api_key:
        print("\nTesting API key with a simple request...")
        import requests
        try:
            response = requests.get(
                f"https://generativelanguage.googleapis.com/v1beta/models/gemini-pro?key={api_key}",
                timeout=10
            )
            print(f"API Response Status: {response.status_code}")
            if response.status_code == 200:
                print("✅ API key is valid!")
            else:
                print(f"❌ API key validation failed with status {response.status_code}")
                print(f"Response: {response.text[:200]}...")  # Print first 200 chars of response
        except Exception as e:
            print(f"❌ Error making API request: {str(e)}")
    
else:
    print("❌ .env file not found!")
    print("Please make sure you have a .env file with your GEMINI_API_KEY")

print("\nEnvironment variables:")
for key, value in os.environ.items():
    if 'key' in key.lower() or 'token' in key.lower() or 'secret' in key.lower():
        print(f"{key}: {'*' * 8}{value[-4:] if value else ''}")
    else:
        print(f"{key}: {value}")
