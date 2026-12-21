import os
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, START, END
from typing import TypedDict
import psycopg

load_dotenv()
app = FastAPI()

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0)

def get_db():
    return psycopg.connect(os.getenv("DATABASE_URL"))

def init_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS chat_history (
                id SERIAL PRIMARY KEY,
                question TEXT,
                answer TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS documents (
                id SERIAL PRIMARY KEY,
                content TEXT,
                embedding vector(384)
            )
        """)
        conn.commit()

init_db()

splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

class State(TypedDict):
    question: str
    context: str
    answer: str

def retrieve(state: State):
    q_vec = embeddings.embed_query(state["question"])
    vec_str = "[" + ",".join(str(x) for x in q_vec) + "]"
    with get_db() as conn:
        rows = conn.execute(
            "SELECT content FROM documents ORDER BY embedding <=> %s::vector LIMIT 3",
            (vec_str,)
        ).fetchall()
    context = "\n\n".join(r[0] for r in rows) if rows else ""
    return {"context": context}

def generate(state: State):
    if not state["context"]:
        return {"answer": "No relevant content found in the documents."}
    prompt = f"""Answer the question using ONLY the context below.
If the answer is not in the context, say you don't know.

Context:
{state['context']}

Question: {state['question']}"""
    response = llm.invoke(prompt)
    return {"answer": response.content}

def save(state: State):
    with get_db() as conn:
        conn.execute(
            "INSERT INTO chat_history (question, answer) VALUES (%s, %s)",
            (state["question"], state["answer"])
        )
        conn.commit()
    return state

graph = StateGraph(State)
graph.add_node("retrieve", retrieve)
graph.add_node("generate", generate)
graph.add_node("save", save)
graph.add_edge(START, "retrieve")
graph.add_edge("retrieve", "generate")
graph.add_edge("generate", "save")
graph.add_edge("save", END)
chain = graph.compile()

class Question(BaseModel):
    text: str

class Document(BaseModel):
    text: str

@app.post("/upload")
def upload(doc: Document):
    chunks = splitter.split_text(doc.text)
    saved = 0
    with get_db() as conn:
        for chunk in chunks:
            vec = embeddings.embed_query(chunk)
            vec_str = "[" + ",".join(str(x) for x in vec) + "]"
            conn.execute(
                "INSERT INTO documents (content, embedding) VALUES (%s, %s::vector)",
                (chunk, vec_str)
            )
            saved += 1
        conn.commit()
    return {"chunks_saved": saved}

@app.post("/ask")
def ask(q: Question):
    result = chain.invoke({"question": q.text})
    return {"answer": result["answer"]}

@app.get("/")
def root():
    return {"status": "ok"}