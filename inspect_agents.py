import langchain
import langchain.agents
import pprint

print(f"LangChain Version: {langchain.__version__}")
print("\nExports in langchain.agents:")
try:
    exports = dir(langchain.agents)
    pprint.pprint([e for e in exports if not e.startswith("_")])
except Exception as e:
    print(f"Error inspecting langchain.agents: {e}")

print("\nChecking specific attributes:")
print(f"hasattr(langchain.agents, 'AgentExecutor'): {hasattr(langchain.agents, 'AgentExecutor')}")
print(f"hasattr(langchain.agents, 'create_tool_calling_agent'): {hasattr(langchain.agents, 'create_tool_calling_agent')}")
print(f"hasattr(langchain.agents, 'create_openai_functions_agent'): {hasattr(langchain.agents, 'create_openai_functions_agent')}")
