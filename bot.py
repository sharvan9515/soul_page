import sys
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.memory import ConversationBufferMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from tools import get_all_tools

def main():
    load_dotenv()
    
    print("Initializing Agent...")
    
    # 1. Initialize LLM
    llm = ChatGroq(temperature=0, model_name="mixtral-8x7b-32768")
    
    # 2. Get Tools
    tools = get_all_tools()
    print(f"Loaded tools: {[t.name for t in tools]}")
    
    # 3. Create Prompt
    # The agent functionality needs a specific prompt structure.
    # We need a system message, the chat history, the user input, and the scratchpad for tools.
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful conversational assistant. You have access to tools to help answer questions. If you can't find the answer in the local documents, try searching the web or wikipedia."),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{input}"),
        MessagesPlaceholder(variable_name="agent_scratchpad"),
    ])
    
    # 4. Create Agent
    agent = create_tool_calling_agent(llm, tools, prompt)
    
    # 5. Create Agent Executor with Memory
    # We use a managed memory object here, but we need to feed it into the prompt manually if we weren't using AgentExecutor's internal memory management.
    # Actually, AgentExecutor allows passing 'memory' argument.
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    
    agent_executor = AgentExecutor(
        agent=agent, 
        tools=tools, 
        memory=memory,
        verbose=True,
        handle_parsing_errors=True
    )
    
    print("Bot is ready! Type 'exit', 'quit', or 'q' to stop.")
    print("--------------------------------------------------")
    
    # 6. Chat Loop
    while True:
        try:
            user_input = input("\nYou: ").strip()
            if not user_input:
                continue
                
            if user_input.lower() in ["exit", "quit", "q"]:
                print("Goodbye!")
                break
            
            # Run the agent
            response = agent_executor.invoke({"input": user_input})
            print(f"Bot: {response['output']}")
            
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"An error occurred: {e}")

if __name__ == "__main__":
    main()
