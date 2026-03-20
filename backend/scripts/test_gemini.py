import os
import sys
import logging
import requests
import certifi
from dotenv import load_dotenv

# Add the parent directory to sys.path to allow importing from app
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Attempt to fix SSL errors for gRPC and requests on Windows
try:
    import certifi
    ca_path = certifi.where()
    os.environ['SSL_CERT_FILE'] = ca_path
    os.environ['REQUESTS_CA_BUNDLE'] = ca_path
    os.environ['GRPC_DEFAULT_SSL_ROOTS_PATH'] = ca_path
    print(f"--- Info: Using certificates from {ca_path} ---")
except ImportError:
    print("--- Warning: certifi not installed. Run: pip install certifi ---")

from app.core.config import settings
from app.core.llm_factory import get_llm

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_direct_api():
    """Test Gemini API via direct requests (can bypass SSL if needed)"""
    logger.info("--- Phase 1: Direct API Request (checking API Key) ---")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.GEMINI_MODEL}:generateContent?key={settings.GEMINI_API_KEY}"
    payload = {"contents": [{"parts": [{"text": "Say hello"}]}]}
    
    try:
        # We try without verification first to see if it's just a cert issue
        response = requests.post(url, json=payload, verify=False)
        if response.status_code == 200:
            logger.info("✅ Direct API call successful (SSL verification bypassed)")
            return True
        else:
            logger.error(f"❌ Direct API call failed: {response.status_code} - {response.text}")
            return False
    except Exception as e:
        logger.error(f"❌ Direct API call error: {e}")
        return False

def test_gemini_connectivity():
    """
    Test Gemini connectivity using the application's configuration.
    """
    logger.info("--- Phase 2: LangChain connectivity test ---")
    
    # Check if Gemini API key is configured
    if not settings.GEMINI_API_KEY:
        logger.error("❌ GEMINI_API_KEY is not set in environment or .env file.")
        return False
    
    # Try the direct check first
    test_direct_api()
    
    # Temporarily set provider to gemini if it's not already
    original_provider = settings.LLM_PROVIDER
    settings.LLM_PROVIDER = "gemini"
    
    try:
        logger.info(f"Target Model: {settings.GEMINI_MODEL}")
        
        # Get LLM instance from factory
        llm = get_llm(temperature=0.0)
        
        logger.info("Sending test message: 'Say hello!'")
        response = llm.invoke("Say hello!")
        
        content = response.content if hasattr(response, 'content') else str(response)
        logger.info(f"✅ Success! Response from Gemini: {content}")
        return True
        
    except Exception as e:
        logger.error(f"❌ LangChain Gemini test failed: {e}")
        logger.info("\n💡 SOLUTION: This often happens on Windows. Try running: pip install pip-system-certs")
        return False
    finally:
        # Restore original provider
        settings.LLM_PROVIDER = original_provider

if __name__ == "__main__":
    # Ensure .env is loaded
    load_dotenv()
    
    success = test_gemini_connectivity()
    if success:
        print("\n✨ Gemini connectivity test PASSED")
        sys.exit(0)
    else:
        print("\n❌ Gemini connectivity test FAILED")
        sys.exit(1)
