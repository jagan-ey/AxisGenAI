import logging
import os
from typing import Optional
from app.core.config import settings

# Common fix for Windows SSL issues with Gemini/gRPC
try:
    import certifi
    os.environ['SSL_CERT_FILE'] = certifi.where()
    os.environ['GRPC_DEFAULT_SSL_ROOTS_PATH'] = certifi.where()
except ImportError:
    pass

_logger = logging.getLogger(__name__)

class LLMFactory:
    """
    Factory to create LLM instances based on configuration.
    Currently supports Azure OpenAI and Google Gemini.
    """
    
    @staticmethod
    def create_llm(temperature: float = 0.0, **kwargs):
        """
        Creates and returns an LLM instance based on the LLM_PROVIDER setting.
        
        Args:
            temperature: The temperature to use for the LLM.
            **kwargs: Additional provider-specific keyword arguments.
            
        Returns:
            A LangChain Chat Model instance.
        """
        provider = settings.LLM_PROVIDER.lower()
        
        if provider == "gemini":
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                import google.generativeai as genai
                _logger.info(f"Initializing Gemini LLM (model: {settings.GEMINI_MODEL}, temperature: {temperature})")
                genai.configure(transport='rest')
                return ChatGoogleGenerativeAI(
                    model=settings.GEMINI_MODEL,
                    google_api_key=settings.GEMINI_API_KEY,
                    temperature=temperature,
                    **kwargs
                )
            except ImportError:
                _logger.error("langchain-google-genai not installed. Defaulting to Azure OpenAI.")
                # Fall through to Azure
        
        # Default to Azure OpenAI
        from langchain_openai import AzureChatOpenAI
        _logger.info(f"Initializing Azure OpenAI LLM (deployment: {settings.AZURE_DEPLOYMENT_NAME}, temperature: {temperature})")
        return AzureChatOpenAI(
            azure_endpoint=settings.AZURE_ENDPOINT,
            api_key=settings.OPENAI_API_KEY,
            api_version=settings.AZURE_API_VERSION,
            deployment_name=settings.AZURE_DEPLOYMENT_NAME,
            temperature=temperature,
            **kwargs
        )

def get_llm(temperature: float = None, **kwargs):
    """
    Convenience function to get an LLM instance.
    If temperature is None, it uses the default from settings.
    """
    if temperature is None:
        temperature = settings.LLM_TEMPERATURE
    return LLMFactory.create_llm(temperature=temperature, **kwargs)
