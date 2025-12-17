import streamlit as st
import openai
from llama_index.llms.openai import OpenAI
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, Settings
from crewai import Agent, Task, Crew, Process
from langchain_openai import ChatOpenAI

st.set_page_config(
    page_title="Chat with Streamlit docs (CrewAI + LlamaIndex)",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="auto",
    menu_items=None
)

openai.api_key = st.secrets.openai_key

st.title("🤖 Chat with Streamlit docs (CrewAI + LlamaIndex)")
st.info(
    "This enhanced version combines **LlamaIndex RAG** for document retrieval with **CrewAI multi-agent system** for sophisticated question answering.",
    icon="💡"
)

if "messages" not in st.session_state.keys():
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Ask me a question about Streamlit's open-source Python library! I use a team of specialized AI agents to provide comprehensive answers.",
        }
    ]


@st.cache_resource(show_spinner=False)
def load_data():
    """Load Streamlit documentation and create vector index."""
    reader = SimpleDirectoryReader(input_dir="./data", recursive=True)
    docs = reader.load_data()
    Settings.llm = OpenAI(
        model="gpt-3.5-turbo",
        temperature=0.2,
        system_prompt="""You are an expert on
        the Streamlit Python library and your
        job is to answer technical questions.
        Assume that all questions are related
        to the Streamlit Python library. Keep
        your answers technical and based on
        facts – do not hallucinate features.""",
    )
    index = VectorStoreIndex.from_documents(docs)
    return index


@st.cache_resource(show_spinner=False)
def create_documentation_crew():
    """Create a CrewAI crew for processing documentation queries."""

    llm = ChatOpenAI(
        model="gpt-4",
        temperature=0.2,
        openai_api_key=st.secrets.openai_key
    )

    # Agent 1: Documentation Analyst
    doc_analyst = Agent(
        role='Documentation Analyst',
        goal='Analyze retrieved documentation and identify key information relevant to the question',
        backstory="""You are an expert at reading and analyzing Streamlit documentation.
        You excel at finding the most relevant information, identifying important details,
        and understanding how different concepts relate to each other. You can spot
        outdated information and focus on current best practices.""",
        verbose=True,
        allow_delegation=False,
        llm=llm
    )

    # Agent 2: Code Example Specialist
    code_specialist = Agent(
        role='Code Example Specialist',
        goal='Create clear, working code examples based on documentation',
        backstory="""You are a Streamlit expert who writes clean, efficient code examples.
        You know all the Streamlit APIs and can provide working code that demonstrates
        best practices. You avoid deprecated features and focus on the most current,
        stable APIs.""",
        verbose=True,
        allow_delegation=False,
        llm=llm
    )

    # Agent 3: Technical Educator
    educator = Agent(
        role='Technical Educator',
        goal='Synthesize documentation and code into clear, beginner-friendly explanations',
        backstory="""You are skilled at teaching Streamlit to developers of all levels.
        You can take technical documentation and code examples and explain them in
        a clear, accessible way. You anticipate follow-up questions and provide
        comprehensive yet concise answers.""",
        verbose=True,
        allow_delegation=False,
        llm=llm
    )

    return {
        'doc_analyst': doc_analyst,
        'code_specialist': code_specialist,
        'educator': educator
    }


def get_relevant_docs(query, index, top_k=5):
    """Retrieve relevant documentation using LlamaIndex."""
    retriever = index.as_retriever(similarity_top_k=top_k)
    nodes = retriever.retrieve(query)

    # Format retrieved documents
    docs_text = "\n\n---\n\n".join([
        f"**Source {i+1}:**\n{node.get_content()}"
        for i, node in enumerate(nodes)
    ])

    return docs_text


def answer_with_crew(question, retrieved_docs, agents):
    """Use CrewAI multi-agent system to answer the question using retrieved docs."""

    # Task 1: Analyze documentation
    analysis_task = Task(
        description=f"""Analyze the retrieved Streamlit documentation to answer this question: "{question}"

        Retrieved Documentation:
        {retrieved_docs}

        Your task:
        1. Identify the most relevant information for answering the question
        2. Note any important caveats, warnings, or best practices
        3. Identify what concepts or APIs are most relevant
        4. Determine if the question can be fully answered with this documentation

        Provide a structured analysis.""",
        agent=agents['doc_analyst'],
        expected_output="A structured analysis identifying relevant information, key concepts, and important considerations"
    )

    # Task 2: Create code examples
    code_task = Task(
        description=f"""Based on the documentation analysis, create code examples for: "{question}"

        Requirements:
        - Use only APIs and features mentioned in the retrieved documentation
        - Provide complete, working examples
        - Follow Streamlit best practices
        - Include comments explaining key parts
        - Keep examples simple and focused

        If no code is needed, explain why.""",
        agent=agents['code_specialist'],
        expected_output="Working code examples with explanations, or an explanation of why code isn't needed",
        context=[analysis_task]
    )

    # Task 3: Synthesize answer
    education_task = Task(
        description=f"""Create a comprehensive answer to: "{question}"

        Use the documentation analysis and code examples to provide a clear, helpful answer.

        Guidelines:
        - Start with a direct answer to the question
        - Use markdown formatting
        - Include code examples if relevant
        - Mention any important gotchas or best practices
        - Keep it concise but complete
        - Assume the user is learning Streamlit

        The answer should be based entirely on the retrieved documentation.""",
        agent=agents['educator'],
        expected_output="A complete, well-formatted answer using markdown with code examples as needed",
        context=[analysis_task, code_task]
    )

    # Create and run the crew
    crew = Crew(
        agents=[agents['doc_analyst'], agents['code_specialist'], agents['educator']],
        tasks=[analysis_task, code_task, education_task],
        process=Process.sequential,
        verbose=False
    )

    result = crew.kickoff()
    return str(result)


# Load index and create crew
with st.spinner("🔄 Loading Streamlit documentation..."):
    index = load_data()

if 'crew_agents' not in st.session_state:
    with st.spinner("🚀 Initializing CrewAI agents..."):
        st.session_state.crew_agents = create_documentation_crew()

# Sidebar with information
with st.sidebar:
    st.header("🤖 How It Works")
    st.markdown("""
    ### Two-Stage Process:

    **Stage 1: LlamaIndex RAG**
    - Retrieves relevant documentation
    - Uses vector similarity search
    - Finds top 5 most relevant sections

    **Stage 2: CrewAI Multi-Agent**
    - 📊 **Analyst**: Analyzes retrieved docs
    - 💻 **Code Specialist**: Creates examples
    - ✍️ **Educator**: Synthesizes answer

    This combines the best of both worlds:
    - **LlamaIndex** ensures answers are grounded in actual documentation
    - **CrewAI** ensures answers are comprehensive and well-explained
    """)

    st.markdown("---")
    st.info("💡 Try asking about st.columns, session_state, or st.cache_data!")

# Chat input
if prompt := st.chat_input("Ask a question"):
    st.session_state.messages.append({"role": "user", "content": prompt})

# Display message history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# Generate response if needed
if st.session_state.messages[-1]["role"] != "assistant":
    with st.chat_message("assistant"):
        with st.status("🔍 Searching documentation...", expanded=False) as status:
            # Stage 1: Retrieve relevant docs with LlamaIndex
            retrieved_docs = get_relevant_docs(prompt, index, top_k=5)
            status.update(label="📄 Found relevant documentation")

        with st.status("🤖 Agents are collaborating...", expanded=True) as status:
            # Stage 2: Use CrewAI to generate comprehensive answer
            response = answer_with_crew(prompt, retrieved_docs, st.session_state.crew_agents)
            status.update(label="✅ Answer ready!", state="complete")

        # Display response
        st.markdown(response)

        # Add to history
        message = {"role": "assistant", "content": response}
        st.session_state.messages.append(message)

# Show comparison
with st.expander("🆚 Comparison: Original vs CrewAI Enhanced"):
    st.markdown("""
    ### Original (LlamaIndex Only)
    ```
    User Question
        ↓
    Retrieve Docs (LlamaIndex)
        ↓
    Single LLM Generates Answer
        ↓
    Response
    ```

    **Pros:** Fast, simple
    **Cons:** Single perspective, variable quality

    ---

    ### CrewAI Enhanced (This Version)
    ```
    User Question
        ↓
    Retrieve Docs (LlamaIndex)
        ↓
    Documentation Analyst (reviews docs)
        ↓
    Code Specialist (creates examples)
        ↓
    Technical Educator (synthesizes answer)
        ↓
    Response
    ```

    **Pros:**
    - Multiple expert perspectives
    - Dedicated code review
    - Better explanations
    - More comprehensive answers

    **Trade-off:** Slightly slower due to multi-agent collaboration
    """)
