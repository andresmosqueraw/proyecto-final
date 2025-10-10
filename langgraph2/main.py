from langgraph.prebuilt import create_react_agent
from langchain_openai import AzureChatOpenAI
import os
from dotenv import load_dotenv

# Cargar variables de entorno desde .env
load_dotenv()

def get_weather(city: str) -> str:  
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

# Configuración para Azure OpenAI
azure_model = AzureChatOpenAI(
    azure_deployment="csbridge-gpt-4o-mini",  # Nombre del deployment
    azure_endpoint="https://csbridgeopenai.openai.azure.com/",
    api_version="2024-12-01-preview",
    api_key=os.getenv("AZURE_OPENAI_API_KEY")
)

# Crear el agente
agent = create_react_agent(
    model=azure_model,  
    tools=[get_weather],  
    prompt="You are a helpful assistant"  
)

# Ejemplo de uso del agente
if __name__ == "__main__":
    # Ejecutar el agente
    response = agent.invoke({
        "messages": [{"role": "user", "content": "What's the weather in San Francisco?"}]
    })
    
    print("Agent Response:")
    print(response["messages"][-1].content)