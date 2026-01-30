from pathlib import Path
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_classic.tools.retriever import create_retriever_tool
from langchain_community.utilities import SerpAPIWrapper
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_classic.agents import Tool

def get_retriever_tool(persist_dir: str = "./vectorstore"):
    """
    Creates a tool for retrieving information from the local vector store.
    """
    if not Path(persist_dir).exists():
        return None
    
    embeddings = OpenAIEmbeddings()
    vectorstore = Chroma(persist_directory=persist_dir, embedding_function=embeddings)
    retriever = vectorstore.as_retriever()
    
    tool = create_retriever_tool(
        retriever,
        "search_local_docs",
        "Searches and returns excerpts from the local documents concerning the user's questions."
    )
    return tool

def get_search_tool():
    """
    Creates a tool for searching the web using SerpAPI.
    """
    try:
        search = SerpAPIWrapper()
        return Tool(
            name="web_search",
            description="Useful for when you need to answer questions about current events or if the local documents don't have the answer.",
            func=search.run,
        )
    except Exception:
        # If API key is missing or something fails, we skip this tool
        return None

def get_wikipedia_tool():
    """
    Creates a tool for searching Wikipedia.
    """
    api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=1000)
    tool = WikipediaQueryRun(api_wrapper=api_wrapper)
    tool.name = "wikipedia"
    tool.description = "A wrapper around Wikipedia. Useful for when you need to answer general knowledge questions."
    return tool

def get_all_tools():
    tools = []
    
    # Local Retriever
    retriever_tool = get_retriever_tool()
    if retriever_tool:
        tools.append(retriever_tool)
    
    # Web Search
    search_tool = get_search_tool()
    if search_tool:
        tools.append(search_tool)
        
    # Wikipedia
    wiki_tool = get_wikipedia_tool()
    if wiki_tool:
        tools.append(wiki_tool)
        
    return tools
