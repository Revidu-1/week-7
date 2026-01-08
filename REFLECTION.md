# Reflection: LangChain vs LangGraph

**When would you use LangChain vs LangGraph in a real AI engineering project? What are the trade-offs?**

LangChain is ideal for **linear, sequential workflows** where steps follow a predictable pattern. It excels at building simple RAG pipelines, chatbot chains, and straightforward data processing workflows. Use LangChain for rapid prototyping, sequential workflows (e.g., retrieve → process → generate), or when leveraging pre-built chains like `ConversationalRetrievalChain`.

LangGraph shines when you need **complex control flow, conditional logic, cycles, or stateful workflows**. It's designed for multi-agent systems, complex decision trees, workflows with feedback loops, or scenarios requiring dynamic routing based on intermediate results (like conditional summarization).

**Trade-offs**: LangChain offers simplicity and faster development but can become unwieldy with complex logic. LangGraph provides powerful orchestration but requires more upfront design and can be overkill for simple use cases. The choice depends on workflow complexity: simple chains favor LangChain; complex, stateful systems favor LangGraph.

