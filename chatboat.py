from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from dotenv import load_dotenv
import os

# Load environment variables
load_dotenv()

# Check if API key is loaded
if not os.getenv("GROQ_API_KEY"):
    raise ValueError("❌ GROQ_API_KEY not found. Check your .env file")

# Initialize model
model = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0.7
)

chat_history = [
    SystemMessage(content="You are a helpful AI assistant")
]

print("🤖 Chatbot started (type 'exit' to quit)\n")

while True:
    user_input = input("You: ")

    if user_input.lower() == "exit":
        print("👋 Exiting...")
        break

    chat_history.append(HumanMessage(content=user_input))

    response = model.invoke(chat_history)

    chat_history.append(AIMessage(content=response.content))
    print("AI:", response.content)
