import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

api_key = os.getenv('GEMINI_API_KEY')
print(f"API Key: {'*' * 8 + api_key[-4:] if api_key else 'Not found'}")

if not api_key:
    print("Error: GEMINI_API_KEY not found in environment variables")
    exit(1)

# Test the API key
import requests

try:
    print("\nTesting Gemini API...")
    response = requests.post(
        "https://generativelanguage.googleapis.com/v1/models/gemini-2.5-pro:generateContent",
        params={"key": api_key},
        json={
            "contents": [{"parts": [{"text": "Hello"}]}],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 400
            }
        }
    )
    
    print(f"Status Code: {response.status_code}")
    if response.status_code == 200:
        print("✅ API key is working!")
        try:
            response_data = response.json()
            if 'candidates' in response_data and len(response_data['candidates']) > 0:
                candidate = response_data['candidates'][0]
                if 'content' in candidate and 'parts' in candidate['content']:
                    print("Response:", candidate['content']['parts'][0].get('text', 'No text in response'))
                else:
                    print("Response format unexpected. Full response:", response_data)
            else:
                print("No candidates in response. Full response:", response_data)
        except Exception as e:
            print(f"Error parsing response: {str(e)}")
            print("Raw response:", response.text)
    else:
        print("❌ Error:", response.text)
        
except Exception as e:
    print(f"❌ Error making request: {str(e)}")
