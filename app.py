import streamlit as st
from langchain_groq import ChatGroq
# Import create_tool_calling_agent instead
from langchain_classic.agents import AgentExecutor, create_tool_calling_agent
from langchain_classic.memory import ConversationBufferMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
import os

from tools import get_all_tools

# Page Config
st.set_page_config(page_title="Knowledge Bot", page_icon="🤖")

st.title("🤖 Conversational Knowledge Bot")

# Load environment variables
load_dotenv()

# Check for API Keys
if "GROQ_API_KEY" not in os.environ:
    st.error("GROQ_API_KEY not found in environment variables. Please check your .env file.")
    st.stop()

# Initialize Session State for Chat History and Agent
if "messages" not in st.session_state:
    st.session_state.messages = []

if "agent_executor" not in st.session_state:
    # Initialize the Agent only once
    with st.spinner("Initializing Agent..."):
        llm = ChatGroq(temperature=0, model_name="mixtral-8x7b-32768")
        tools = get_all_tools()
        
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a helpful conversational assistant. You have access to tools to help answer questions. If you can't find the answer in the local documents, try searching the web or wikipedia."),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ])
        
        # Use create_tool_calling_agent instead of functions agent
        agent = create_tool_calling_agent(llm, tools, prompt)
        
        # Memory needs to be persistent across reruns, but AgentExecutor with memory 
        # inside it might reset if we don't handle it carefully.
        # Actually, in Streamlit, keeping the executor in session state is usually enough.
        memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
        
        agent_executor = AgentExecutor(
            agent=agent, 
            tools=tools, 
            memory=memory,
            verbose=True,
            handle_parsing_errors=True
        )
        st.session_state.agent_executor = agent_executor

# Display Chat History
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Handle User Input
if prompt := st.chat_input("Ask me anything..."):
    # Add user message to state
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate Response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = st.session_state.agent_executor.invoke({"input": prompt})
                output_text = response["output"]
                st.markdown(output_text)
                st.session_state.messages.append({"role": "assistant", "content": output_text})
            except Exception as e:
                st.error(f"An error occurred: {e}")
