from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate

from vector import retriever


template = """
You are a helpful AI assistant.

Use the retrieved information below to answer the user's question.
If the answer is not contained in the retrieved information, say you do not know.

Conversation history:
{history}

Retrieved information:
{documents}

User question:
{question}

Answer:
"""


# Load local LLM
model = OllamaLLM(
    model="gemma4:e2b"
)


# Create prompt chain
prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model


def handle_conversation():
    history = ""

    print("Welcome to your AI RAG chatbot!")
    print("Type 'exit' to end the conversation.\n")

    while True:
        user_input = input("You: ")

        if user_input.lower() == "exit":
            print("Bot: Goodbye! See you again soon!")
            break


        # Retrieve relevant documents from ChromaDB
        docs = retriever.invoke(user_input)


        # Convert documents into text
        retrieved_information = "\n".join(
            doc.page_content for doc in docs
        )


        # Generate response using LLM + RAG context
        result = chain.invoke({
            "history": history,
            "documents": retrieved_information,
            "question": user_input
        })


        print("Bot:", result)


        # Store conversation history
        history += (
            f"User: {user_input}\n"
            f"Assistant: {result}\n"
        )


if __name__ == "__main__":
    handle_conversation()