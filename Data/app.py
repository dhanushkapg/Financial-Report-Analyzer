from fastapi import FastAPI,Request,HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel,Field
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
import os
from pathlib import Path
import re

#dictory mappings

APP_DIR = Path(__file__).resolve().parent

RESEARCH_DIR = APP_DIR.parent




STATIC_DIR = RESEARCH_DIR / "static"
TEMPLATES_DIR = RESEARCH_DIR / "templates"

ENV_FILE = RESEARCH_DIR /".env"
CHROMA_DIR = APP_DIR / "chroma_db"



#check if exist:
print("Static folder:", STATIC_DIR, STATIC_DIR.exists())
print("Templates folder:", TEMPLATES_DIR, TEMPLATES_DIR.exists())
print("ChromaDB folder:", CHROMA_DIR, CHROMA_DIR.exists())


# Initialise FastAPI
app = FastAPI(title="Annual Report AI Assistant")

app.mount(
    "/static",
    StaticFiles(directory=str(STATIC_DIR)),
    name="static"
)

templates = Jinja2Templates(
    directory=str(TEMPLATES_DIR)
)





load_dotenv(ENV_FILE)

GROQ_API_KEY=os.getenv("GROQ_API_KEY")

if GROQ_API_KEY: 
    print("API key retreival success")
else:
    print("Unable retreive API Key")






embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)


vectorstore = Chroma(
    collection_name="annual_report",
    embedding_function=embeddings,
    persist_directory=CHROMA_DIR
)

llm_groq = ChatGroq(
    model="openai/gpt-oss-20b",
    temperature=0,
    api_key=GROQ_API_KEY
)


# set_prompt=ChatPromptTemplate.from_messages([("system",""" You are an AI assistant specialised in analysing
#         the company's annual report.

#         Answer questions using only the provided context.

#         content : {context}
# """),("human","{question}")])
set_prompt=ChatPromptTemplate.from_messages([("system","""As a expert of LB Finance Sri Lanka please answer question using provieded {context}. Dont make assumptions"""),("human","{question}")])

class QuestionRequest(BaseModel):
    query: str = Field(min_length=3, max_length=1000)


@app.get("/", response_class=HTMLResponse)
def home(request: Request):

    # return templates.TemplateResponse(
    #     "index.html",
    #     {"request": request}
     return templates.TemplateResponse(
        request=request,
        name="index.html"
     
    )


@app.post("/ask")
def ask_question(request_data: QuestionRequest):

    try:
        question = request_data.query.strip()

        if not question:
            raise HTTPException(
                status_code=400,
                detail="Please enter a valid question."
            )

        # Retrieve relevant documents
        results = vectorstore.similarity_search_with_score(
            question,
            k=4
        )

        if not results:
            return {
                "answer": "I could not find relevant information in the annual report.",
                "sources": []
            }

        part_context = []
        sources = []

        # Process retrieved documents
        for doc, score in results:

            start_page = doc.metadata.get("page_start")
            end_page = doc.metadata.get("page_end")
            section = doc.metadata.get("section_path")
            content = doc.page_content

            part_context.append(f"""
                Page: {start_page} to {end_page}
                Section: {section}
                Content: {content}
                Distance score: {score}
            """)

            sources.append({
                "page_start": start_page,
                "page_end": end_page,
                "section": section
            })

        # Combine all retrieved chunks into one string
        context = "\n\n".join(part_context)

        # Create RAG chain
        rag_chain = set_prompt | llm_groq

        response = rag_chain.invoke({
            "context": context,
            "question": question
        })
        clean_text = response.text.replace("\u202f", " ")
        clean_text = clean_text.replace("\u00a0", " ")
        clean_text = re.sub(r" +", " ", clean_text)
        return {
            "answer": clean_text,
            "sources": sources
        }

    except HTTPException:
        raise

    except Exception as e:

        print("Application error:", str(e))

        raise HTTPException(
            status_code=500,
            detail="Unable to process your question. Please try again."
        )
        