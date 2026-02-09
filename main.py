from langchain_ollama.llms import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate
from vector import retriever


model = OllamaLLM(model="llama3.2")

template = """
You are an expert in answering questions about restaurants.
Here are some relevant reviews:{reviews}
Here is the question you need to answer: {question}
"""

prompt = ChatPromptTemplate.from_messages([
    ("human", template)
])
chain = prompt | model

while True:
    print("\n\n-----------------------------------")
    question = input("Ask a question about restaurants (or 'q' to quit): ")
    print("\n\n")
    if question == "q":
        print("Goodbye!")
        break
    
    reviews = retriever.invoke(question)
    result = chain.invoke({
        "reviews": reviews,
        "question": question
    })
    print(result)

