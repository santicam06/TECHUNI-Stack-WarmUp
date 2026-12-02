# LAB_INSTRUCTIONS.md: 4-Day AI Engineer Practical Warm-Up Manual

**Target Role:** Ingeniero/a de Inteligencia Artificial (TECH Universidad - Bogotá)  
**Core Stack:** Python · LangChain · LangGraph · Claude Sonnet (OpenRouter) · ChromaDB · HuggingFace · PyTorch · Azure AI Foundry  
**Environment:** Google Colab + VS Code (`tech_ai_lab.ipynb`)  
**Methodology:** Active Manual Coding (Zero AI Autocomplete) · Theory-First · Modular Checkpoints  

---

## 🧭 QUICK-RESUME DASHBOARD & PROGRESS TRACKER

> **How to use this manual:**  
> This lab is designed to be **100% modular and resumable**. Whenever you finish a sub-step, mark its checkbox `[x]` below and update the **Current Bookmark**. If you take a break or your Google Colab runtime disconnects, read the **Session Recovery Cheat Sheet** right below to restore your state in under 60 seconds.

### 📌 Current Bookmark
* **Current Phase / Step:** `Phase 0.0 -> Step 0.1` *(Update this line whenever you pause work)*
* **Last Verified Checkpoint:** `None yet`
* **Notes / Blockers:** `None`

### ✅ Master Step-by-Step Checklist
* **PHASE 0.0: Environment Setup & VS Code Integration**
  * [x] **0.1** Read Theory: Google Colab & Remote Compute Runtimes
  * [x] **0.2** Connect VS Code (`tech_ai_lab.ipynb`) to Google Colab Runtime
  * [x] **0.3** Disable AI Autocomplete (VS Code & Colab)
  * [x] **0.4** Install Master Dependencies & Configure API Secrets
* **PHASE 1.0 (Day 1): RAG Fundamentals, Vector Search & Retrieval Mechanics**
  * [ ] **1.1** Read Theory: End-to-End RAG & Retrieval Mechanics
  * [ ] **1.2.1** Data Ingestion & Recursive Chunking (`RecursiveCharacterTextSplitter`)
  * [ ] **1.2.2** Vector Embeddings (`all-MiniLM-L6-v2`) & ChromaDB Indexing
  * [ ] **1.2.3** Two-Stage Retrieval with Cross-Encoder Reranking (`retrieve_and_rerank`)
  * [ ] **1.3** **Verification Checkpoint 1** (Tutor Code Review)
* **PHASE 2.0 (Day 2): State Machines & Agentic Orchestration (LangGraph + Claude)**
  * [ ] **2.1** Read Theory: AI Agents, State Machines & LangGraph Architecture
  * [ ] **2.2.1** Claude Setup (via OpenRouter) & `@tool` Definition (`search_tech_catalog`)
  * [ ] **2.2.2** State Schema Definition (`AcademicAdvisorState` with `TypedDict` & `add_messages`)
  * [ ] **2.2.3** Graph Nodes Construction (`call_model` & `ToolNode`)
  * [ ] **2.2.4** Graph Assembly, Conditional Routing (`tools_condition`) & Memory (`MemorySaver`)
  * [ ] **2.3** **Verification Checkpoint 2** (Multi-Turn Agent Test & Tutor Review)
* **PHASE 3.0 (Day 3): Deep Learning Fundamentals & Custom PyTorch Modeling**
  * [ ] **3.1** Read Theory: Deep Learning, Autograd & Hybrid Neural Guardrails
  * [ ] **3.2.1** Custom Neural Intent Classifier (`QueryIntentClassifier(nn.Module)`)
  * [ ] **3.2.2** Synthetic Tensor Prep & Manual Training Loop (`CrossEntropyLoss` + `AdamW`)
  * [ ] **3.2.3** Hybrid Guardrail Integration (`classify_intent` + `intent_guardrail_node` in LangGraph)
  * [ ] **3.3** **Verification Checkpoint 3** (Out-of-Scope Interception Test & Tutor Review)
* **PHASE 4.0 (Day 4): MLOps, Evaluation & Deployment (Azure AI Foundry)**
  * [ ] **4.1** Read Theory: Enterprise LLM MLOps & Core Evaluation Metrics
  * [ ] **4.2.1** Evaluation Dataset Formatting (`eval_dataset.jsonl`)
  * [ ] **4.2.2** Automated Evaluators (`Groundedness` & `Relevance` via `azure-ai-evaluation` / Fallback)
  * [ ] **4.2.3** Architectural Review & Technical Interview Defense (5 Tech Lead Questions)
  * [ ] **4.3** **Final Verification Checkpoint**

---

### 🔄 Session Recovery Cheat Sheet (If Google Colab Resets)
Google Colab reclaims idle virtual machines after inactivity, wiping in-memory variables and installed packages. When resuming after a disconnect:
1. **Always re-run Phase `0.4`** (Package installation + `OPENROUTER_API_KEY` setup).
2. **If resuming on Day 2:** Re-run your **Phase `1.2.1` – `1.2.3`** cells so `retrieve_and_rerank()` and your `Chroma` vector store exist in memory for your agent's tool.
3. **If resuming on Day 3:** Re-run **Phase `1.2.2`** (specifically your `HuggingFaceEmbeddings` instance, which transforms queries into `384`-dimensional vectors) and **Phase `2.2.1` – `2.2.4`** so you can attach the PyTorch guardrail node to your LangGraph workflow.
4. **If resuming on Day 4:** You only need **Phase `0.4`** (or your local Python environment) unless generating fresh agent responses for evaluation.

---

## 🛠️ PHASE 0.0: ENVIRONMENT SETUP & VS CODE INTEGRATION

### 0.1 Theoretical Foundation: Google Colab & Remote Compute Runtimes
* **What is it?** Google Colab (Colaboratory) is a cloud-hosted Jupyter notebook service providing on-demand access to remote virtual machines equipped with CPUs and GPUs.
* **Why do we use it?** Deep learning libraries (`PyTorch`, `TensorFlow`, `sentence-transformers`) and vector databases (`ChromaDB`) rely on heavy C++/CUDA binaries. Running your notebook kernel on Colab while writing code inside VS Code gives you the ergonomics of a local IDE with zero local environment friction or RAM/CPU bottlenecks.
* **How does it work under the hood?** Your local VS Code editor acts purely as a frontend client. Every time you execute a cell (`Shift + Enter`), VS Code serializes the Python code over an encrypted WebSocket tunnel to the remote Colab Linux container, executes it against cloud hardware, and streams stdout/stderr back to your screen.

---

### 0.2 Step 0.2: Connecting VS Code to Google Colab Runtimes

#### Practical Instructions
Choose **Option A** (Recommended IDE workflow) or **Option B** (Browser fallback):

1. **Option A: VS Code Jupyter Extension with Remote Colab Kernel**
   * Open VS Code in this workspace and ensure the official **Jupyter** (`ms-toolsai.jupyter`) and **Google Colab** extensions are installed.
   * Open `tech_ai_lab.ipynb`.
   * Click **Select Kernel** (top-right corner of the notebook editor) $\to$ **Select Another Kernel...** $\to$ **Google Colab** (or **Existing Jupyter Server...** if connecting via URL).
   * Authenticate with your Google account and select a CPU runtime (or **T4 GPU** when you reach Day 3).
2. **Option B: Direct Google Colab Browser Mode**
   * If corporate/network firewalls block remote WebSocket tunnels, upload `tech_ai_lab.ipynb` directly to [colab.research.google.com](https://colab.research.google.com) and work there.

#### 🤔 Socratic Check
* *When you run `import platform; print(platform.platform())` inside `tech_ai_lab.ipynb` on Windows VS Code connected to Colab, why does it print `Linux-...-x86_64` instead of `Windows`?*

---

### 0.3 Step 0.3: Disabling AI Autocomplete (Crucial for Muscle Memory)

#### Concept & Why It Matters
In technical interviews and live architectural debugging, relying on inline ghost-text completion masks gaps in your recall of imports, method signatures, and tensor operations. Disabling autocomplete forces active retrieval in your brain, rebuilding true fluency in 4 days.

#### Practical Instructions
1. **In VS Code:**
   * Open Settings (`Ctrl + ,` or `Cmd + ,`).
   * Search for `inline suggest` and set **`Editor > Inline Suggest: Enabled`** (`"editor.inlineSuggest.enabled"`) to **`false`**.
   * Temporarily disable **GitHub Copilot** / **Codeium** / **Cursor Tab** extensions for this workspace.
2. **In Google Colab (if using Browser Mode):**
   * Navigate to **Tools** $\to$ **Settings** $\to$ **AI Assistance**.
   * Check **"Hide generative AI features"** and uncheck **"Show code completion suggestions"**.

---

### 0.4 Step 0.4: Package Installation & API Secret Configuration
- [ ] **Status:** Pending

#### Concept & Why It Matters
Production AI systems never hardcode API keys in source code or notebooks (where they leak into Git history). Using `getpass` injects credentials directly into the process environment dictionary (`os.environ`) at runtime without echoing characters to cell outputs.

#### Practical Instructions
Run the following two setup cells at the top of `tech_ai_lab.ipynb`:

```python
# Cell 0.4A: Master Dependency Installation
packages = [
    "langchain",
    "langgraph",
    "langchain-openai",
    "langchain-community",
    "langchain-huggingface",
    "langchain-text-splitters",
    "chromadb",
    "langchain-chroma",
    "sentence-transformers",
    "pydantic>=2.10.0",
    "azure-ai-projects",
    "azure-ai-evaluation",
]

%pip install --quiet -U {" ".join(packages)}
```

> **💡 Compatibility Note:** If you copied strict futuristic version pins from `AGENTS.md` (e.g., `sentence-transformers>=6.2.0`) and `pip` raises a `No matching distribution found` error on standard PyPI, use the unpinned `-U` (upgrade to latest stable) list above so `pip` resolves the newest compatible versions automatically.

```python
# Cell 0.4B: Secure API Credential Injection
import os
from getpass import getpass

if "OPENROUTER_API_KEY" not in os.environ and "ANTHROPIC_API_KEY" not in os.environ:
    os.environ["OPENROUTER_API_KEY"] = getpass("Enter OpenRouter API Key: ")

if "AZURE_AI_FOUNDRY_ENDPOINT" not in os.environ:
    os.environ["AZURE_AI_FOUNDRY_ENDPOINT"] = getpass(
        "Enter Azure AI Endpoint (or press Enter to use local fallback on Day 4): "
    )
```

#### ✅ Verification to Proceed
* Confirm both cells execute with zero errors and `bool(os.environ.get("OPENROUTER_API_KEY"))` returns `True`.

---

## 📚 PHASE 1.0 (DAY 1): RAG FUNDAMENTALS, VECTOR SEARCH & RETRIEVAL MECHANICS

### 1.1 Architectural Theory: What is RAG and How Does Two-Stage Retrieval Work?
**Retrieval-Augmented Generation (RAG)** grounds Large Language Models on private, up-to-date institutional knowledge (such as **TECH Universidad** academic programs) without costly fine-tuning. Instead of hoping the LLM memorized course requirements during pre-training, we dynamically retrieve relevant text segments and inject them into the prompt context window.

```
[Raw Documents] 
      │  (1. Chunking: RecursiveCharacterTextSplitter)
      ▼
[Text Chunks] 
      │  (2. Bi-Encoder Embedding: all-MiniLM-L6-v2 -> ℝ^384)
      ▼
[ChromaDB Vector Index] ◄─── [User Query] (Embedded to ℝ^384)
      │
      │  (3. Stage 1 Fast Vector Search: Top k=10 Candidates)
      ▼
[10 Candidate Chunks]
      │  (4. Stage 2 Cross-Encoder Reranker: Full Cross-Attention Scoring)
      ▼
[Top k=3 High-Precision Context Chunks]
```

**Why Two Stages?**
1. **Stage 1 (Bi-Encoder Vector Search):** Embeds documents and queries *independently* into fixed vectors ($\mathbb{R}^{384}$) and compares them via Cosine/Euclidean distance. It is blazingly fast over millions of documents, but compresses an entire paragraph into a single vector, losing fine-grained token interactions.
2. **Stage 2 (Cross-Encoder Reranking):** Feeds `(query, chunk)` *together* into a Transformer so self-attention runs across every query word and document word simultaneously. It is too slow to run on an entire database, but running it on the top $k=10$ candidates yields dramatically higher precision for the final $k=3$ chunks.

---

### 1.2 Step-by-Step Practical Tasks

#### Step 1.2.1: Data Ingestion and Chunking Implementation
- [ ] **Status:** Pending

* **Concept & Mechanics:** Raw documents are often too long to embed accurately as a single vector and exceed optimal retrieval granularity. **Chunking** slices documents into smaller windows (`chunk_size`) while retaining a shared sliding tail (`chunk_overlap`) so sentences cut near boundaries don't lose semantic meaning. Unlike naive slicing (`text[0:300]`), `RecursiveCharacterTextSplitter` splits hierarchically using `["\n\n", "\n", " ", ""]`—keeping paragraphs and complete sentences together whenever possible.
* **Your Task:**
  1. Create a list of at least **3 `Document` objects** representing distinct TECH Universidad programs:
     * *Maestría en Inteligencia Artificial* (include admission requirements, duration, horarios, and core subjects like Deep Learning and Computer Vision).
     * *Diplomado en MLOps y Despliegue Cloud* (include tools like Docker, Azure AI Foundry, CI/CD, requirements, and schedule).
     * *Curso de Python Avanzado para Ciencia de Datos* (include syllabus topics, prerequisites, and modality).
     * *(Tip: Make each description at least 500–800 characters long so chunking actually produces multiple overlapping chunks per program!)*
  2. Write a function `chunk_documents(docs: list[Document], chunk_size: int = 300, chunk_overlap: int = 50) -> list[Document]` using `RecursiveCharacterTextSplitter`.
* **Resources & Breadcrumbs:**
  ```python
  from langchain_core.documents import Document
  from langchain_text_splitters import RecursiveCharacterTextSplitter

  # Breadcrumb: Document structure
  sample_doc = Document(
      page_content="...",
      metadata={"program": "Maestría en IA", "faculty": "Ingeniería"}
  )
  ```
* **🤔 Socratic Check:**
  1. *Why do we use `RecursiveCharacterTextSplitter` instead of splitting strictly every 300 characters?*
  2. *What problem occurs during retrieval if `chunk_overlap` is set to `0` and an admission requirement spans across characters 285–320?*
* **Expected Output:** Calling `chunks = chunk_documents(raw_docs)` returns a `list[Document]` (ideally $\ge 10$ chunks total) where each element preserves its parent `metadata` dictionary and has `len(chunk.page_content) <= 300`.

---

#### Step 1.2.2: Embedding Generation and ChromaDB Vector Storage
- [ ] **Status:** Pending

* **Concept & Mechanics:** An **Embedding Model** maps discrete text into a continuous dense vector space ($\mathbb{R}^d$). Specifically, `sentence-transformers/all-MiniLM-L6-v2` maps any string into a **$384$-dimensional vector** where semantically related concepts (e.g., *"requisitos de ingreso"* and *"título profesional requerido"*) point in similar directions. **ChromaDB** indexes these vectors using HNSW (Hierarchical Navigable Small World) graphs for sub-millisecond nearest-neighbor lookup.
* **Your Task:**
  1. Instantiate `HuggingFaceEmbeddings` using model `"sentence-transformers/all-MiniLM-L6-v2"` (or `"all-MiniLM-L6-v2"`).
  2. Create a `Chroma` vector store from your chunked documents using `Chroma.from_documents(...)`.
  3. Test a raw baseline query with `.similarity_search_with_score(query, k=3)` and inspect the returned `(Document, float)` tuples.
* **Resources & Breadcrumbs:**
  ```python
  from langchain_huggingface import HuggingFaceEmbeddings
  from langchain_chroma import Chroma

  # Breadcrumb: Initializing embeddings & indexing chunks
  embedding_model = HuggingFaceEmbeddings(model_name="...")
  vectorstore = Chroma.from_documents(documents=..., embedding=...)
  ```
* **🤔 Socratic Check:**
  1. *How does chunk size impact vector resolution? What happens to the embedding vector if a single chunk is 5,000 characters long covering 6 different topics vs. 300 characters covering 1 specific topic?*
  2. *In Chroma's `.similarity_search_with_score()`, does a lower score or a higher score mean closer similarity by default (L2 distance vs. cosine similarity)?*
* **Expected Output:** An active `vectorstore` object and a test printout showing `(Document, score)` pairs for a sample query.

---

#### Step 1.2.3: Two-Stage Retrieval with Cross-Encoder Reranking
- [ ] **Status:** Pending

* **Concept & Mechanics:** As noted in `1.1`, a **Bi-Encoder** (`all-MiniLM-L6-v2`) encodes query $Q$ and chunk $C$ separately: $\text{score} = \text{sim}(E(Q), E(C))$. A **Cross-Encoder** (`cross-encoder/ms-marco-MiniLM-L-6-v2`) concatenates them as `[CLS] Q [SEP] C [SEP]` and passes the pair through all Transformer layers together: $\text{score} = F(Q, C)$. This captures nuanced relevance (such as negations or exact program matches) that vector distance alone often misses.
* **Your Task:**
  1. Initialize `reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")`.
  2. Implement `retrieve_and_rerank(query: str, top_k_initial: int = 10, top_k_final: int = 3) -> list[str]`:
     * Handle edge cases first (e.g., empty query string or empty candidate list).
     * **Stage 1:** Fetch `top_k_initial` candidate `Document` objects from `vectorstore`.
     * **Stage 2:** Build `[query, doc.page_content]` pairs for all candidates and pass them to `reranker.predict(pairs)`.
     * **Stage 3:** Zip candidates with their Cross-Encoder scores, sort in **descending** order (highest logit score = most relevant), and return the top `top_k_final` chunk strings (`list[str]`).
* **Resources & Breadcrumbs:**
  ```python
  from sentence_transformers import CrossEncoder

  reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

  def retrieve_and_rerank(
      query: str, top_k_initial: int = 10, top_k_final: int = 3
  ) -> list[str]:
      # 1. Stage 1 retrieval from Chroma
      # 2. Pair construction: [[query, doc.page_content] for doc in ...]
      # 3. CrossEncoder scoring, descending sort, slice [:top_k_final]
      ...
  ```
* **🤔 Socratic Check:**
  1. *Why don't we skip ChromaDB altogether and just run the Cross-Encoder directly across every chunk in our database?*
  2. *Notice that in Stage 1, Chroma L2 distance uses ascending order (smaller = closer), whereas in Stage 2, Cross-Encoder logits use descending order (higher = more relevant). What bug happens if you forget `reverse=True` when sorting Cross-Encoder scores?*
* **Expected Output:** Calling `retrieve_and_rerank("¿Cuáles son los requisitos de la Maestría en IA?")` returns an ordered `list[str]` of the 3 most relevant chunks.

---

### 1.3 🛡️ Verification Checkpoint 1 (End of Day 1)
- [ ] **Status:** Pending

Before moving to Phase 2.0, present your manually written code and output for **Steps `1.2.1` – `1.2.3`** to your AI Tutor. Verify against this checklist:
1. Clean Python type annotations (`list[Document]`, `str`, `int`, `list[str]`).
2. Defensive check for empty queries or empty search results inside `retrieve_and_rerank`.
3. Correct descending sort on Cross-Encoder scores.

---

## 🤖 PHASE 2.0 (DAY 2): STATE MACHINES & AGENTIC ORCHESTRATION (LANGGRAPH + CLAUDE)

### 2.1 Architectural Theory: AI Agents, State Machines & LangGraph
A standard LLM call is a single stateless transformation ($\text{Prompt} \to \text{Completion}$). An **AI Agent** embeds an LLM inside a **State Machine loop** where the model can reason about what information it lacks, emit a structured request to invoke an external **Tool** (like your Day 1 RAG pipeline), inspect the tool's output, and decide whether to call another tool or answer the user.

**LangGraph** models this loop explicitly as a directed graph:
1. **State (`TypedDict`):** The single source of truth passed between steps (conversation messages, metadata, scores).
2. **Nodes:** Pure Python functions `node(state) -> partial_state_update` that perform work (calling Claude or executing a tool).
3. **Edges & Conditional Edges:** Routing rules that inspect the current state and decide which node executes next.
4. **Checkpointer (`MemorySaver`):** Automatically snapshots the graph state after every step under a `thread_id`, enabling multi-turn conversational memory.

```
       +-------------------+
       |    [ START ]      |
       +---------+---------+
                 |
                 v
       +-------------------+
       |   agent_node      | <---+
       |  (call_model)     |     |
       +---------+---------+     |
                 |               |
       (Conditional Edge)        | (Appends ToolMessage to State)
        tools_condition          |
          /           \          |
  [Has Tool Call]   [No Tool Call]
        /               \        |
       v                 v       |
+--------------+     +-------+   |
|  tools_node  +-----+  END  |   |
+------+-------+     +-------+   |
       |                         |
       +-------------------------+
```

---

### 2.2 Step-by-Step Practical Tasks

#### Step 2.2.1: Claude Setup (via OpenRouter) and Structured Tool Definition
- [ ] **Status:** Pending

* **Concept & Mechanics:** When you give an LLM "tools", **the LLM never executes Python code itself**. Instead, LangChain inspects your Python function's name, type hints, and docstring via the `@tool` decorator and compiles them into a JSON Schema. When Claude sees a question about TECH Universidad courses, instead of guessing, it returns an `AIMessage` containing a structured `tool_calls=[{"name": "search_tech_catalog", "args": {"query": "..."}}]` payload for your runtime to execute.
* **Your Task:**
  1. Instantiate `ChatOpenAI` pointing to OpenRouter (`base_url="https://openrouter.ai/api/v1"`) with `temperature=0` and `api_key=os.environ["OPENROUTER_API_KEY"]`.
     * *Model ID Note:* Use `model="anthropic/claude-sonnet-5.5"` as specified in the lab architecture (if OpenRouter requires a currently active alias on your account such as `"anthropic/claude-sonnet-4.5"` or `"anthropic/claude-3.7-sonnet"`, verify with a quick `llm.invoke("Hola")` test).
  2. Define a tool function decorated with `@tool` named `search_tech_catalog(query: str) -> str` that calls your Day 1 `retrieve_and_rerank(query)` function and joins the top reranked chunks into a clean string.
  3. Write a clear, descriptive **docstring** inside `search_tech_catalog`—Claude relies on this docstring to know *when* and *how* to invoke the tool.
* **Resources & Breadcrumbs:**
  ```python
  from langchain_openai import ChatOpenAI
  from langchain_core.tools import tool

  llm = ChatOpenAI(
      model="anthropic/claude-sonnet-5.5",
      api_key=os.environ["OPENROUTER_API_KEY"],
      base_url="https://openrouter.ai/api/v1",
      temperature=0,
  )

  @tool
  def search_tech_catalog(query: str) -> str:
      """Explain clearly to Claude what this tool searches and when to use it."""
      ...
  ```
* **🤔 Socratic Check:**
  1. *What happens if you omit the docstring or parameter type annotation (`query: str`) on a function decorated with `@tool`?*
  2. *Why do we set `temperature=0` for an agent responsible for tool selection and academic advising?*
* **Expected Output:** Inspecting `search_tech_catalog.name`, `search_tech_catalog.description`, and `search_tech_catalog.args` displays a valid structured schema.

---

#### Step 2.2.2: Defining State Schema with `TypedDict`
- [ ] **Status:** Pending

* **Concept & Mechanics:** In LangGraph, when a node finishes executing, it returns a dictionary update like `{"messages": [ai_response]}`. By default, returning a key overwrites its previous value in the state. By annotating `messages` with `Annotated[list, add_messages]`, we attach a **reducer function** (`add_messages`) that tells LangGraph: *"Do not overwrite the conversation history—append new messages to the existing list (or merge by message ID)."*
* **Your Task:**
  Define `AcademicAdvisorState(TypedDict)` with two fields:
  1. `messages`: `Annotated[list, add_messages]`
  2. `academic_score`: `float` (represents a student eligibility/confidence score or state metric)
* **Resources & Breadcrumbs:**
  ```python
  from typing import Annotated, TypedDict
  from langgraph.graph.message import add_messages

  class AcademicAdvisorState(TypedDict):
      # Define messages with add_messages reducer and academic_score
      ...
  ```
* **🤔 Socratic Check:**
  * *If you defined `messages: list` instead of `messages: Annotated[list, add_messages]`, what would happen to the user's original question (`HumanMessage`) as soon as `call_model` returns `{"messages": [ai_message]}`?*
* **Expected Output:** A clean `AcademicAdvisorState` class definition.

---

#### Step 2.2.3: Building Graph Nodes and Binding Tools
- [ ] **Status:** Pending

* **Concept & Mechanics:** Calling `llm_with_tools = llm.bind_tools([search_tech_catalog])` creates a runnable wrapper that automatically attaches the JSON tool schemas to every API call sent to Claude. We then need two graph nodes:
  1. `call_model(state: AcademicAdvisorState) -> dict`: Passes `state["messages"]` to `llm_with_tools.invoke(...)` and returns `{"messages": [response]}`.
  2. `tools_node`: An instance of LangGraph's `ToolNode([search_tech_catalog])`, which reads `tool_calls` from the last `AIMessage`, runs your Python function, and wraps the return value into a `ToolMessage`.
* **Your Task:**
  1. Bind `[search_tech_catalog]` to your `llm` instance.
  2. Implement `call_model(state: AcademicAdvisorState) -> dict`.
  3. Instantiate `tool_node = ToolNode([search_tech_catalog])`.
* **Resources & Breadcrumbs:**
  ```python
  from langgraph.prebuilt import ToolNode

  llm_with_tools = llm.bind_tools([...])

  def call_model(state: AcademicAdvisorState) -> dict:
      # Invoke llm_with_tools with state["messages"] and return state update dict
      ...
  ```
* **🤔 Socratic Check:**
  * *Why must `call_model` return `{"messages": [response]}` (a list inside a dict) rather than returning `response` directly?*
* **Expected Output:** Both `call_model` and `tool_node` defined and ready to wire into the graph.

---

#### Step 2.2.4: Assembling the Dynamic Graph with Conditional Edges & Memory
- [ ] **Status:** Pending

* **Concept & Mechanics:** Now we wire the state machine together using `StateGraph(AcademicAdvisorState)`:
  * Every turn begins at `START -> "agent"`.
  * After `"agent"` (`call_model`) runs, `tools_condition` inspects the latest `AIMessage`:
    * If `response.tool_calls` is non-empty, `tools_condition` routes to `"tools"`.
    * If `response.tool_calls` is empty, `tools_condition` routes to `END`.
  * After `"tools"` executes, a normal edge `"tools" -> "agent"` loops back so Claude can read the retrieved RAG context and formulate the final natural-language answer.
  * Finally, compiling with `MemorySaver()` persists conversation state keyed by `config={"configurable": {"thread_id": "..."}}`.
* **Your Task:**
  1. Instantiate `workflow = StateGraph(AcademicAdvisorState)`.
  2. Register nodes `"agent"` (`call_model`) and `"tools"` (`tool_node`).
  3. Add edges:
     * `START` $\to$ `"agent"`
     * Conditional edge from `"agent"` using `tools_condition`
     * `"tools"` $\to$ `"agent"`
  4. Instantiate `memory = MemorySaver()` and compile: `app = workflow.compile(checkpointer=memory)`.
* **Resources & Breadcrumbs:**
  ```python
  from langgraph.graph import StateGraph, START, END
  from langgraph.prebuilt import tools_condition
  from langgraph.checkpoint.memory import MemorySaver

  workflow = StateGraph(AcademicAdvisorState)
  # Add nodes, edges, conditional edges, and compile with MemorySaver()
  ```
* **🤔 Socratic Check:**
  1. *What would happen if you forgot to add the edge from `"tools"` back to `"agent"`?*
  2. *Why does `app.invoke(...)` require `config={"configurable": {"thread_id": "student_1"}}` when compiled with a checkpointer? What happens if you change `"thread_id"` to `"student_2"`?*
* **Expected Output:** A compiled `CompiledStateGraph` (`app`).

---

### 2.3 🛡️ Verification Checkpoint 2 (End of Day 2)
- [ ] **Status:** Pending

Run a **two-turn conversation test** using the same `thread_id`:
* **Turn 1:** *"Hola, quiero saber sobre la Maestría en Inteligencia Artificial y sus requisitos."*
* **Turn 2:** *"¿Y cuáles son sus horarios y materias principales?"* *(Notice how Turn 2 uses a pronoun "sus" without repeating the program name—testing that `MemorySaver` preserved Turn 1!)*

Present your code and multi-turn output to your AI Tutor for verification.

---

## 🧠 PHASE 3.0 (DAY 3): DEEP LEARNING FUNDAMENTALS & CUSTOM PYTORCH MODELING

### 3.1 Architectural Theory: Deep Learning, Autograd & Hybrid AI Guardrails
Calling a frontier LLM like Claude Sonnet for every single incoming message is slow (hundreds of milliseconds to seconds) and expensive—especially when users send off-topic spam (*"¿Cómo hacer una pizza?"*) or simple routing intents.

In enterprise **Hybrid AI Architectures**, we place a lightweight, custom **Deep Learning Classifier** (built in **PyTorch**) right in front of the LLM graph:
* **How PyTorch Works Under the Hood:** PyTorch processes multi-dimensional arrays called **Tensors** ($\mathbb{R}^{\text{batch} \times d}$) and tracks every mathematical operation in a **Dynamic Computation Graph (`autograd`)**.*(Note: While TensorFlow historically relied on static graph compilation before execution, PyTorch's eager `nn.Module` paradigm executes operations dynamically line-by-line like standard Python, making custom architectures easy to debug.)*
* **Architectural Bridge to Day 1:** Remember how our Day 1 `HuggingFaceEmbeddings("all-MiniLM-L6-v2")` converts any query into a **$384$-dimensional vector**? Our PyTorch neural network will take that exact `384`-d vector as input and classify the query in $< 2\text{ ms}$ into one of 3 intents before Claude is ever called!

---

### 3.2 Step-by-Step Practical Tasks

#### Step 3.2.1: Designing a Neural Intent Classifier (`torch.nn.Module`)
- [ ] **Status:** Pending

* **Concept & Mechanics:** Every custom neural network in PyTorch subclasses `torch.nn.Module` and implements two methods:
  1. `__init__(self, ...)`: Instantiates the learnable layers (`nn.Linear`, `nn.Dropout`) and non-linear activations (`nn.ReLU`).
  2. `forward(self, x: torch.Tensor) -> torch.Tensor`: Defines how an input tensor flows through those layers to produce output **logits** (unnormalized raw scores for each class).
  * **Why No Softmax at the Output Layer?** In PyTorch, `nn.CrossEntropyLoss` internally fuses `nn.LogSoftmax` and `nn.NLLLoss` using the log-sum-exp trick for numerical stability. Applying `Softmax` before `CrossEntropyLoss` squashes gradients and degrades training!
* **Your Task:**
  Build `class QueryIntentClassifier(nn.Module)` classifying `384`-d query embeddings into **3 classes**:
  * `0`: `ACADEMIC_QUERY` (Route to RAG Agent)
  * `1`: `ADMISSIONS_PRICING` (Route to Human Admissions Transfer)
  * `2`: `OUT_OF_SCOPE` (Block immediately)
  * **Exact Layer Architecture:**
    * Layer 1: `Linear(384 -> 128)` $\to$ `ReLU()` $\to$ `Dropout(p=0.2)`
    * Layer 2: `Linear(128 -> 64)` $\to$ `ReLU()`
    * Output Layer: `Linear(64 -> 3)` *(Raw logits—no activation after this layer!)*
  * Instantiate `model = QueryIntentClassifier(input_dim=384, hidden_dim=128, num_classes=3)`.
* **Resources & Breadcrumbs:**
  ```python
  import torch
  import torch.nn as nn

  class QueryIntentClassifier(nn.Module):
      def __init__(self, input_dim: int = 384, hidden_dim: int = 128, num_classes: int = 3):
          super().__init__()
          # Define layers or nn.Sequential(...)
          ...

      def forward(self, x: torch.Tensor) -> torch.Tensor:
          # Return raw logits of shape (batch_size, num_classes)
          ...
  ```
* **🤔 Socratic Check:**
  1. *Why do we omit `Softmax` from the final layer of `QueryIntentClassifier` when training with `nn.CrossEntropyLoss`?*
  2. *What is the purpose of `nn.Dropout(p=0.2)` between layers during training, and why must it be disabled during inference?*
* **Expected Output:** Passing a dummy batch `torch.randn(4, 384)` into `model(...)` returns a tensor of shape `torch.Size([4, 3])`.

---

#### Step 3.2.2: Synthetic Data Prep & Training Loop Mechanics
- [ ] **Status:** Pending

* **Concept & Mechanics:** Training a neural network in PyTorch follows a fundamental 5-step heartbeat every epoch:
  1. `optimizer.zero_grad()`: Clears old gradients from the previous step (PyTorch accumulates gradients into `.grad` buffers by default!).
  2. `logits = model(X_batch)`: Forward pass computing predictions.
  3. `loss = criterion(logits, y_batch)`: Computes scalar error between predictions and ground-truth integer labels.
  4. `loss.backward()`: Backpropagation—computes $\frac{\partial \mathcal{L}}{\partial W}$ for every weight via the chain rule.
  5. `optimizer.step()`: Updates weights in the direction that reduces loss.
* **Your Task:**
  1. Create synthetic training data (or better yet, include embedded prototype queries from your `embedding_model` alongside synthetic samples so Class `0` learns academic queries and Class `2` learns out-of-scope queries like cooking/sports!):
     * Baseline tensor specs: `X_train` of shape `(32, 384)` (`dtype=torch.float32`) and `y_train` of shape `(32,)` (`dtype=torch.long`, values in `{0, 1, 2}`).
     * *(Pro Tip for Step 3.2.3: If you embed a few real Spanish phrases for Class 0 like "¿Qué materias tiene la maestría?" and Class 2 like "¿Cómo hacer una pizza de pepperoni?" into `X_train` with their true labels in `y_train`, your classifier will genuinely classify them accurately in Step 3.2.3!)*
  2. Initialize `criterion = nn.CrossEntropyLoss()` and `optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)`.
  3. Set `model.train()` and run a training loop for at least `10` epochs (or `30` epochs if training on embedded phrases), printing the epoch number and `loss.item()`.
* **Resources & Breadcrumbs:**
  ```python
  criterion = nn.CrossEntropyLoss()
  optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)

  model.train()
  for epoch in range(10):
      # 1. zero_grad  2. forward  3. loss  4. backward  5. step
      ...
  ```
* **🤔 Socratic Check:**
  1. *Why do we explicitly call `optimizer.zero_grad()` before `loss.backward()` on every epoch? What mathematically happens to the gradients if you omit that line?*
  2. *Why does `nn.CrossEntropyLoss` require `y_train` to be a 1D tensor of class indices (`torch.long`, shape `(N,)`) rather than floats?*
* **Expected Output:** Console output showing loss steadily decreasing across epochs.

---

#### Step 3.2.3: Integrating the Neural Classifier as a Guardrail Node in LangGraph
- [ ] **Status:** Pending

* **Concept & Mechanics:** Now we bridge **PyTorch** and **LangGraph** into a single hybrid pipeline. During inference, we switch the model to `model.eval()` (disabling Dropout randomness) and wrap the forward pass in `with torch.no_grad():` (disabling autograd memory tracking for faster inference).
  ```
  [ START ] ──► [ intent_guardrail_node (PyTorch) ]
                         │
            (Conditional Intent Router)
             /           |            \
     [Class 0:      [Class 1:       [Class 2:
    ACADEMIC_QUERY] ADMISSIONS]    OUT_OF_SCOPE]
          /              |               \
         ▼               ▼                ▼
   [ agent_node ]   [ END (Transfer) ]  [ END (Blocked) ]
  ```
* **Your Task:**
  1. Write `classify_intent(query_text: str) -> int`:
     * Switch `model.eval()`.
     * Embed `query_text` using your Day 1 `embedding_model.embed_query(query_text)` and convert it to a PyTorch tensor of shape `(1, 384)`.
     * Inside `with torch.no_grad():`, run `logits = model(tensor)` and extract the predicted integer class (`0`, `1`, or `2`) using `torch.argmax(logits, dim=-1).item()`.
  2. Build a LangGraph node `intent_guardrail_node(state: AcademicAdvisorState) -> dict` (and/or conditional routing function):
     * Extract the text of the latest user message (`state["messages"][-1].content`).
     * Compute `intent_id = classify_intent(user_text)`.
     * If `intent_id == 2` (`OUT_OF_SCOPE`): Append an `AIMessage` politely rejecting the off-topic query without calling Claude.
     * If `intent_id == 1` (`ADMISSIONS_PRICING`): Append an `AIMessage` transferring the student to a human admissions advisor (or handle routing accordingly).
     * If `intent_id == 0` (`ACADEMIC_QUERY`): Route execution forward to `"agent"` (`call_model`).
  3. Rebuild and compile your `StateGraph` with `START -> "guardrail"` and a conditional edge routing based on the classified intent.
* **Resources & Breadcrumbs:**
  ```python
  from langchain_core.messages import AIMessage

  def classify_intent(query_text: str) -> int:
      model.eval()
      with torch.no_grad():
          vec = embedding_model.embed_query(query_text)
          x = torch.tensor([vec], dtype=torch.float32)
          logits = model(x)
          return int(torch.argmax(logits, dim=-1).item())
  ```
* **🤔 Socratic Check:**
  1. *What is the difference between `model.eval()` and `with torch.no_grad():`? Why do we need **both** during production inference?*
  2. *How much cloud API cost and latency do we save every time `intent_guardrail_node` catches an `OUT_OF_SCOPE` message locally?*
* **Expected Output:** A compiled hybrid LangGraph where `intent_guardrail_node` runs first on every turn.

---

### 3.3 🛡️ Verification Checkpoint 3 (End of Day 3)
- [ ] **Status:** Pending

Demonstrate two live graph invocations:
1. **Out-of-Scope Prompt:** *"¿Cómo hacer una pizza de pepperoni?"* $\to$ Verify that the PyTorch guardrail classifies it as `OUT_OF_SCOPE` (`2`), returns the rejection message, and **terminates at `END` without invoking Claude**.
2. **Academic Prompt:** *"¿Qué temas cubre la Maestría en Inteligencia Artificial?"* $\to$ Verify that the PyTorch guardrail classifies it as `ACADEMIC_QUERY` (`0`) and routes to Claude + RAG tool.

Share your code and outputs with your AI Tutor for review.

---

## ☁️ PHASE 4.0 (DAY 4): MLOPS, EVALUATION & DEPLOYMENT (AZURE AI FOUNDRY)

### 4.1 Architectural Theory: Enterprise LLM MLOps & Core Evaluation Metrics
Building an agent prototype is only 20% of the engineering lifecycle; the remaining 80% is proving that it doesn't hallucinate or regress when prompts, models, or course catalogs change. **Azure AI Foundry** (formerly Azure AI Studio) provides enterprise governance, tracing, and automated **LLM-as-a-Judge** evaluation pipelines.

In LLM MLOps, classical accuracy ($y == \hat{y}$) fails because valid text responses aren't identical character-for-character. Instead, we audit three core triad metrics (typically graded on a **1.0 to 5.0 scale**):
1. **Groundedness:** Does every claim in the `response` come *strictly* from the retrieved `context`? (Detects hallucinations).
2. **Relevance:** Does the `response` directly and completely answer the user's `query`?
3. **Retrieval Score:** Did the RAG pipeline fetch `context` chunks that actually contain the answer to the `query`?

---

### 4.2 Step-by-Step Practical Tasks

#### Step 4.2.1: Structuring Evaluation Datasets for Azure AI Standards
- [ ] **Status:** Pending

* **Concept & Mechanics:** Azure AI Evaluation SDK expects benchmark datasets in **JSON Lines (`.jsonl`)** format, where every line is an independent, self-contained JSON object containing `"query"`, `"context"`, and `"response"`. Why `.jsonl` instead of a single giant `.json` array? Because `.jsonl` files can be streamed line-by-line in parallel without loading gigabytes of logs into RAM.
  * **Offline Evaluation vs. Online Monitoring:**
    * **Offline Evaluation:** Batch-running a curated golden dataset (`eval_dataset.jsonl`) in CI/CD before deploying a new prompt or model version.
    * **Online Monitoring:** Sampling live production traffic asynchronously to track latency spikes, guardrail rejection rates, and groundedness drift over time.
* **Your Task:**
  1. Create at least **3 evaluation records** (either generated dynamically by running queries through your RAG/Agent pipeline or structured from your test turns) containing keys `"query"`, `"context"`, and `"response"`.
  2. Write a Python function `export_eval_jsonl(records: list[dict], filepath: str = "eval_dataset.jsonl") -> None` that writes one valid JSON object per line using `json.dumps(..., ensure_ascii=False)`.
* **Resources & Breadcrumbs:**
  ```python
  import json

  # Target schema per line in eval_dataset.jsonl:
  # {"query": "...", "context": "...", "response": "..."}
  def export_eval_jsonl(records: list[dict], filepath: str = "eval_dataset.jsonl") -> None:
      ...
  ```
* **🤔 Socratic Check:**
  * *Why do we set `ensure_ascii=False` when exporting Spanish academic datasets to `.jsonl`?*
* **Expected Output:** A generated `eval_dataset.jsonl` file on disk containing at least 3 valid JSONL lines, verified by reading and parsing each line back with `json.loads()`.

---

#### Step 4.2.2: Implementing Automated Evals with `azure-ai-evaluation` (or Local Fallback)
- [ ] **Status:** Pending

* **Concept & Mechanics:** Under the hood, **LLM-as-a-Judge** evaluators (like Azure's `GroundednessEvaluator` and `RelevanceEvaluator`) send the `(query, context, response)` tuple to a judge model along with a strict rubric (1 = completely ungrounded/irrelevant, 5 = fully grounded/relevant) and parse a structured score + reasoning output. When running offline or without an active Azure OpenAI judge deployment, you can implement deterministic/LLM-backed Pydantic evaluators that follow the exact same interface contract.
* **Your Task:**
  1. Load the records from `eval_dataset.jsonl`.
  2. Evaluate each sample for **Groundedness** (`1.0–5.0`) and **Relevance** (`1.0–5.0`):
     * **Path A (If connected to Azure AI Foundry endpoint):** Use `GroundednessEvaluator` and `RelevanceEvaluator` from `azure.ai.evaluation`.
     * **Path B (Local / OpenRouter Fallback Sandbox):** Build a clean evaluator using `Pydantic` (`BaseModel` with `Field(ge=1, le=5)`) and your OpenRouter LLM (or deterministic token-overlap + semantic alignment scoring) that grades each `(query, context, response)` row on the 1–5 scale.
  3. Compute the aggregate summary dictionary across all samples:
     ```python
     {
         "groundedness_score": float,  # mean score (1.0 - 5.0)
         "relevance_score": float,     # mean score (1.0 - 5.0)
         "total_eval_samples": int
     }
     ```
* **Resources & Breadcrumbs:**
  ```python
  from pydantic import BaseModel, Field

  class EvalScore(BaseModel):
      groundedness: float = Field(..., ge=1.0, le=5.0)
      relevance: float = Field(..., ge=1.0, le=5.0)
      reasoning: str
  ```
* **🤔 Socratic Check:**
  1. *Can an LLM response have a **Relevance** score of `5.0` but a **Groundedness** score of `1.0`? Give a concrete example in the context of TECH Universidad.*
  2. *Why is it dangerous to use the exact same prompt and temperature for both generating answers and judging them without a structured rubric?*
* **Expected Output:** Printed per-sample scores and the final aggregated dictionary matching `{ "groundedness_score": ..., "relevance_score": ..., "total_eval_samples": 3 }`.

---

#### Step 4.2.3: Architecture Review & Technical Interview Defense
- [ ] **Status:** Pending

* **Concept & Goal:** In a senior AI Engineer interview, writing code is half the assessment; defending your architectural trade-offs is what secures the offer.
* **Your Task:**
  Prepare concise, high-signal technical answers for the following **5 Architectural Defense Questions**. When ready, notify your AI Tutor to start the live simulation:
  1. **Resilience & Rate Limits:** *"How do you handle rate limits (`HTTP 429`), transient network timeouts, and retries when calling Anthropic Claude in production?"*
     * *(Hint: Think exponential backoff with jitter, `max_retries` on `ChatOpenAI`, fallback models, and circuit breakers.)*
  2. **Two-Stage RAG Justification:** *"Why did you split retrieval into Chroma vector similarity ($k=10$) + Cross-Encoder reranking ($k=3$) instead of simply passing $k=10$ chunks directly to Claude?"*
     * *(Hint: Think Bi-Encoder vs. Cross-Encoder attention accuracy, "Lost in the Middle" context degradation, and input token cost/latency.)*
  3. **Hybrid Neural Guardrails:** *"How does your custom PyTorch `QueryIntentClassifier` improve p95 latency and reduce monthly cloud LLM expenditure?"*
     * *(Hint: Compare $<2\text{ ms}$ local forward pass on 384-d embeddings vs. paid external LLM tokens for out-of-scope traffic.)*
  4. **Agent Loop Safety:** *"How do you debug and prevent an agent trapped in an infinite tool-calling loop inside LangGraph?"*
     * *(Hint: Think LangGraph `recursion_limit`, state loop counters, clear tool error messages, and tracing via LangSmith / Azure AI Tracing.)*
  5. **Multi-Tenant Security:** *"How do you ensure zero data leakage across different university faculties or client tenants on Azure and ChromaDB?"*
     * *(Hint: Think Chroma collections/metadata namespace filtering, scoped `thread_id` per authenticated user session, and Azure RBAC / Managed Identities.)*

---

### 4.3 🏆 Final Verification Checkpoint (Course Completion)
- [ ] **Status:** Pending

Once you complete **Steps `4.2.1` – `4.2.2`** and defend your architecture in **Step `4.2.3`** with your AI Tutor, mark all checkboxes in the **Master Progress Tracker** at the top of this file as `[x]`. You are warmed up and ready for the technical evaluation!
