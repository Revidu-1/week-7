"""
LangGraph Extension: RAG with Conditional Summarizer
Includes a Summarizer node that activates only when retrieved documents are very long.
Otherwise, it skips summarization and returns results directly.
"""

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated, Sequence, Literal
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
import os

# Try OpenAI first, fallback to Ollama
try:
    from langchain_openai import ChatOpenAI
    if os.getenv('OPENAI_API_KEY'):
        llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0.7)
        print("Using OpenAI GPT-3.5-turbo")
    else:
        raise ValueError("OPENAI_API_KEY not set")
except:
    try:
        from langchain_community.llms import Ollama
        llm = Ollama(model="mistral", temperature=0.7)
        print("Using Ollama with Mistral model")
    except Exception as e:
        print(f"Error: {e}")
        print("Please install Ollama or set OPENAI_API_KEY")
        exit(1)


# Define the state
class GraphState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    documents: list[Document]
    total_length: int
    should_summarize: bool


def load_documents(file_paths):
    """Load text files and convert to LangChain Document format."""
    documents = []
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
        length_function=len,
    )
    
    for file_path in file_paths:
        print(f"Loading {file_path}...")
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        
        chunks = text_splitter.split_text(text)
        for chunk in chunks:
            documents.append(Document(
                page_content=chunk,
                metadata={"source": file_path, "filename": os.path.basename(file_path)}
            ))
        print(f"  Split into {len(chunks)} chunks")
    
    return documents


def retrieve_documents(state: GraphState) -> GraphState:
    """Retrieve relevant documents based on the question."""
    # Initialize vector store if not already done
    if not hasattr(retrieve_documents, 'vector_store'):
        file_paths = ['handbook.txt', 'faq.txt', 'blog.txt']
        documents = load_documents(file_paths)
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        retrieve_documents.vector_store = FAISS.from_documents(documents, embeddings)
        print("\nVector store created")
    
    # Get the latest question
    last_message = state["messages"][-1]
    question = last_message.content
    
    # Retrieve documents
    retriever = retrieve_documents.vector_store.as_retriever(search_kwargs={"k": 3})
    retrieved_docs = retriever.invoke(question)
    
    # Calculate total length
    total_length = sum(len(doc.page_content) for doc in retrieved_docs)
    
    # Condition: Summarize if total length > 1000 characters
    should_summarize = total_length > 1000
    
    print(f"\nRetrieved {len(retrieved_docs)} documents")
    print(f"Total length: {total_length} characters")
    print(f"Should summarize: {should_summarize}")
    
    return {
        **state,
        "documents": retrieved_docs,
        "total_length": total_length,
        "should_summarize": should_summarize
    }


def summarize_documents(state: GraphState) -> GraphState:
    """Summarize the retrieved documents."""
    documents = state["documents"]
    
    # Combine documents
    combined_text = "\n\n".join([
        f"Source: {doc.metadata.get('filename', 'unknown')}\n{doc.page_content}"
        for doc in documents
    ])
    
    # Create summarization prompt
    prompt = f"""Please provide a concise summary of the following documents:
    
{combined_text}

Summary:"""
    
    # Generate summary
    summary_message = llm.invoke(prompt)
    summary = summary_message.content if hasattr(summary_message, 'content') else str(summary_message)
    
    print(f"\nSummarized {len(documents)} documents")
    print(f"Summary length: {len(summary)} characters")
    
    # Add summary to messages
    summary_msg = AIMessage(content=f"Summary of retrieved documents:\n{summary}")
    
    return {
        **state,
        "messages": state["messages"] + [summary_msg]
    }


def answer_question(state: GraphState) -> GraphState:
    """Generate answer based on retrieved/summarized documents."""
    # Get the question
    question_msg = state["messages"][-1]
    question = question_msg.content
    
    # Get context (either original documents or summary)
    if state["should_summarize"]:
        # Use the summary from previous step
        context = state["messages"][-1].content
    else:
        # Use original documents
        context = "\n\n".join([
            f"Source: {doc.metadata.get('filename', 'unknown')}\n{doc.page_content}"
            for doc in state["documents"]
        ])
    
    # Create prompt
    prompt = f"""Based on the following context, answer the question.

Context:
{context}

Question: {question}

Answer:"""
    
    # Generate answer
    answer_message = llm.invoke(prompt)
    answer = answer_message.content if hasattr(answer_message, 'content') else str(answer_message)
    
    # Add answer to messages
    answer_msg = AIMessage(content=answer)
    
    return {
        **state,
        "messages": state["messages"] + [answer_msg]
    }


def should_summarize(state: GraphState) -> Literal["summarize", "skip_summarize"]:
    """Conditional routing: decide whether to summarize or skip."""
    if state.get("should_summarize", False):
        return "summarize"
    else:
        return "skip_summarize"


def create_rag_graph():
    """Create the LangGraph workflow with conditional summarization."""
    # Create the graph
    workflow = StateGraph(GraphState)
    
    # Add nodes
    workflow.add_node("retrieve", retrieve_documents)
    workflow.add_node("summarize", summarize_documents)
    workflow.add_node("answer", answer_question)
    
    # Set entry point
    workflow.set_entry_point("retrieve")
    
    # Add conditional edge after retrieve
    workflow.add_conditional_edges(
        "retrieve",
        should_summarize,
        {
            "summarize": "summarize",
            "skip_summarize": "answer"
        }
    )
    
    # Add edge from summarize to answer
    workflow.add_edge("summarize", "answer")
    
    # Add edge from answer to END
    workflow.add_edge("answer", END)
    
    # Compile the graph
    app = workflow.compile()
    
    return app


def demo_langgraph():
    """Demo the LangGraph RAG with conditional summarization."""
    print("="*80)
    print("LANGGRAPH EXTENSION: RAG WITH CONDITIONAL SUMMARIZER")
    print("="*80)
    
    # Create the graph
    app = create_rag_graph()
    
    print("\n" + "="*80)
    print("DEMO: Conditional Summarization")
    print("="*80 + "\n")
    
    # Question 1: Short question (should skip summarization)
    print("Question 1: Short query (should skip summarization)")
    print("-"*80)
    state1 = {"messages": [HumanMessage(content="How many days of PTO do employees get per year?")]}
    result1 = app.invoke(state1)
    print(f"\nAnswer: {result1['messages'][-1].content}\n")
    print("="*80 + "\n")
    
    # Question 2: Complex question (might trigger summarization)
    print("Question 2: Complex query (may trigger summarization)")
    print("-"*80)
    state2 = {"messages": [HumanMessage(content="Tell me everything about company policies, benefits, working hours, and employee resources.")]}
    result2 = app.invoke(state2)
    print(f"\nAnswer: {result2['messages'][-1].content[:500]}...\n")
    print(f"Total document length: {result2.get('total_length', 0)} characters")
    print(f"Summarization used: {result2.get('should_summarize', False)}")
    print("="*80 + "\n")


if __name__ == "__main__":
    demo_langgraph()
