import sys
try:
    import langchain
    print(f"LangChain version: {langchain.__version__}")
except ImportError:
    print("LangChain not installed")

try:
    from langchain.agents import create_openai_functions_agent
    print("Successfully imported create_openai_functions_agent")
except ImportError as e:
    print(f"Failed to import create_openai_functions_agent: {e}")

try:
    from langchain.agents import create_tool_calling_agent
    print("Successfully imported create_tool_calling_agent")
except ImportError as e:
    print(f"Failed to import create_tool_calling_agent: {e}")

try:
    import langchain_groq
    print(f"LangChain Groq available")
except ImportError:
    print("LangChain Groq not installed")

try:
    from langchain.agents import AgentExecutor
    print("AgentExecutor importable from langchain.agents")
except ImportError:
    print("AgentExecutor NOT importable from langchain.agents")
