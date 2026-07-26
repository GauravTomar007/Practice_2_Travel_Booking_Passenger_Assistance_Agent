import os
from pathlib import Path
from typing import List

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.tools import tool
from langchain_community.document_loaders import (
    PyPDFLoader, TextLoader, Docx2txtLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

DATA_DIR = Path("data")
CHROMA_DIR = "chroma_db"
COLLECTION_NAME = "travel_support_documents"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SUPPORTED_SUFFIXES = {".pdf", ".txt", ".docx"}
TOP_K = 3

# These globals may be initialised inside main/build_agent so tools can use them.
retriever = None
supported_files: List[Path] = []

def normalize_text(value: str) -> str:
    # TODO: strip outer whitespace and collapse repeated internal whitespace.
    text = str(value).strip()
    text = " ".join(text.split())
    return text

def discover_supported_files(data_dir: Path) -> List[Path]:
    # TODO: validate folder, keep direct PDF/TXT/DOCX files only, sort, reject empty.
    files = []
    for file_path in data_dir.iterdir():
        if file_path.suffix.lower() in SUPPORTED_SUFFIXES:
            files.append(file_path)
    files.sort()
    return files


def load_documents(file_paths: List[Path]):
    # TODO: use the correct loader and attach source_file/source_type metadata.
    documents = []
    for file_path in file_paths:
        suffix = file_path.suffix.lower()
        if suffix == ".pdf":
            loader = PyPDFLoader(str(file_path))
        elif suffix == ".docx":
            loader = Docx2txtLoader(str(file_path))
        elif suffix == ".txt":
            loader = TextLoader(str(file_path))

        loaded = loader.load()

        for doc in loaded:
            doc.metadata["source_file"] = file_path.name
            doc.metadata["source_type"] = suffix[1:]  # remove the dot
        documents += loaded
    return documents


def split_documents(documents):
    # TODO: RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100).
    if not documents:
        raise Exception("NO document to split.")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=600, chunk_overlap=100)
    chunks = text_splitter.split_documents(documents)
    return chunks

model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def build_vector_store(chunks=None):
    # TODO: create HuggingFaceEmbeddings and a persistent Chroma collection.
    if Path(CHROMA_DIR).exists():
        vector_db = Chroma(
            persist_directory=CHROMA_DIR,
            embedding_function=model,
            collection_name=COLLECTION_NAME
        )
    else:
        vector_db = Chroma.from_documents(
            documents=chunks,
            persist_directory=CHROMA_DIR,
            embedding= model,
            collection_name=COLLECTION_NAME
        )
    return vector_db

def create_retriever(vector_store):
    # TODO: similarity retriever with search_kwargs={"k": TOP_K}.
    ret = vector_store.as_retriever(search_kwargs={"k":TOP_K})
    return ret


def format_context(documents) -> str:
    # TODO: return blocks beginning with [Source: exact_filename].
    context = "\n\n".join("[Source: " + i.metadata.get("source_file", "unknown") + "]\n" + i.page_content for i in documents)
    return context

@tool
def search_travel_documents(query: str) -> str:
    """Search the supplied documents for flight booking holds, name corrections, ticket changes, cancellation timing, hotel rules, package deposits, baggage reporting, schedule disruption, special assistance evidence."""
    # TODO: validate, retrieve, format, and return evidence only.
    clean = normalize_text(query)
    if clean == "":
        return "Please provide a valid string"
    
    vector_store = build_vector_store()
    ret = create_retriever(vector_store)
    docs = ret.invoke(clean)
    formated_docs = format_context(docs)
    return formated_docs

@tool
def list_travel_sources() -> str:
    """List the supplied knowledge filenames."""
    # TODO: return these filenames from discovery, in sorted order:
    # Flight_Booking_and_Change_Policy.pdf, Hotel_and_Package_Guidelines.txt, Disruption_and_Assistance_Procedures.docx
    files = discover_supported_files(DATA_DIR)
    names = [file.name for file in files]
    names.sort()
    return "\n".join(names)

@tool
def get_travel_rule_excerpt(keyword: str, source_name: str) -> str:
    """Return relevant evidence from one requested source document."""
    # TODO: retrieve by keyword and keep only the requested source.
    vector_store = build_vector_store()
    ret = create_retriever(vector_store)
    docs = ret.invoke(keyword)

    matched = []
    for doc in docs:
        if doc.metadata.get("source_file", "").lower() == source_name.lower():
            matched.append(doc)
    return format_context(matched)

@tool
def prepare_travel_case(reason: str, evidence_source: str) -> str:
    """Create a deterministic hand-off note for the travel support advisor or supplier liaison team."""
    # TODO: return exactly:
    # TRAVEL CASE | Reason: <reason> | Evidence: <source>
    return "TRAVEL CASE | Reason: " + reason + " | Evidence: " + evidence_source

def build_agent():
    # TODO: expose retriever to tools.
    # TODO: initialise Gemini 3.1 Flash Lite with temperature=0.
    # TODO: create an agent using exactly the four required tools.
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise Exception("Api key is not laoded")
    
    model = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        temperature=0,
        google_api_key = api_key
    )

    prompt = (
    "You are a travel booking and passenger assistance assistant. "
    "Answer only from the supplied documents. "
    "Always call search_travel_documents before answering a normal question. "
    "If the user names a file, use get_travel_rule_excerpt. "
    "If the user asks which files are loaded, use list_travel_sources. "
    "For cancellations, refunds, baggage loss, schedule disruption or special "
    "assistance needing human review, get evidence and then call prepare_travel_case. "
    "You cannot issue refunds, rebook flights, confirm compensation, or promise "
    "money will be credited. "
    "Always mention the exact source filename and keep documented numbers exact. "
    "If evidence is not enough, say the supplied documents do not answer the question."
)

    tools = [search_travel_documents, list_travel_sources, get_travel_rule_excerpt, prepare_travel_case]

    agent = create_agent(model=model, tools=tools, system_prompt=prompt)
    return agent

def main() -> None:
    # TODO: validate key -> discover -> load -> split -> index -> retrieve -> agent.
    # TODO: read one question, invoke the agent, print only the final response.
    files = discover_supported_files(DATA_DIR)
    docs = load_documents(files)
    chunks = split_documents(docs)
    build_vector_store(chunks)

    agent = build_agent()

    question = input("Ask me anything: ")
    response = agent.invoke({
        "messages": [{"role":"user", "content": question}]
    })
    final_res = response["messages"][-1]
    print(final_res.content[0]["text"])

if __name__ == "__main__":
    main()
