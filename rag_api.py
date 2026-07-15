from fastapi import FastAPI, UploadFile
from fastapi.responses import HTMLResponse

from langchain_community.document_loaders import (
    PyPDFLoader,
    Docx2txtLoader,
    CSVLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document

from pydantic import BaseModel
from dotenv import load_dotenv

import shutil
import os
import uuid
import pandas as pd


# ==========================================
# LOAD ENV
# ==========================================

load_dotenv()


# ==========================================
# FASTAPI
# ==========================================

app = FastAPI(
    title="Multiple File RAG API",
    version="1.0.0"
)


# ==========================================
# SETTINGS
# ==========================================

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "rag_documents"

ALLOWED_EXTENSIONS = {
    "pdf",
    "docx",
    "csv",
    "xlsx",
    "xls"
}


# ==========================================
# EMBEDDING MODEL
# ==========================================

embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)


# ==========================================
# GROQ LLM
# ==========================================

groq_api_key = os.getenv("GROQ_API_KEY")

if not groq_api_key:
    raise ValueError(
        "GROQ_API_KEY not found in .env file"
    )


llm = ChatGroq(
    api_key=groq_api_key,
    model="llama-3.3-70b-versatile"
)


# ==========================================
# PROMPT
# ==========================================

prompt = ChatPromptTemplate.from_template(
    """
You are a document question answering assistant.

Use only the provided context to answer the question.

If the answer is not available in the context,
say "I don't know".

Context:
{context}

Question:
{question}

Answer:
"""
)


# ==========================================
# TEXT SPLITTER
# ==========================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100
)


# ==========================================
# CHROMA VECTOR STORE
# ==========================================

vectorstore = Chroma(
    collection_name=COLLECTION_NAME,
    embedding_function=embeddings,
    persist_directory=CHROMA_PATH
)


# ==========================================
# FILE LOADER
# ==========================================

def load_file(
    file_path: str,
    filename: str
):

    if "." not in filename:
        return []


    extension = filename.rsplit(
        ".",
        1
    )[-1].lower()


    # PDF

    if extension == "pdf":

        loader = PyPDFLoader(
            file_path
        )

        return loader.load()


    # DOCX

    elif extension == "docx":

        loader = Docx2txtLoader(
            file_path
        )

        return loader.load()


    # CSV

    elif extension == "csv":

        loader = CSVLoader(
            file_path
        )

        return loader.load()


    # EXCEL

    elif extension in [
        "xlsx",
        "xls"
    ]:

        df = pd.read_excel(
            file_path
        )

        text = df.to_string(
            index=False
        )

        return [
            Document(
                page_content=text,
                metadata={
                    "source": filename
                }
            )
        ]


    return []


# ==========================================
# HOME
# ==========================================

@app.get("/")
async def home():

    return {
        "message": "Multiple File RAG API is running",
        "upload_page": "/upload-page",
        "swagger": "/docs"
    }


# ==========================================
# CUSTOM MULTIPLE FILE UPLOAD PAGE
# ==========================================

@app.get(
    "/upload-page",
    response_class=HTMLResponse
)
async def upload_page():

    return """
    <!DOCTYPE html>

    <html>

    <head>

        <title>Multiple File RAG Upload</title>

        <style>

            body {
                font-family: Arial;
                background: #f4f6f8;
                padding: 50px;
            }

            .container {
                background: white;
                max-width: 600px;
                margin: auto;
                padding: 40px;
                border-radius: 10px;
                box-shadow: 0 0 10px #ccc;
            }

            h1 {
                text-align: center;
            }

            input {
                margin-top: 20px;
                width: 100%;
            }

            button {
                margin-top: 30px;
                padding: 12px;
                width: 100%;
                background: #009688;
                color: white;
                border: none;
                cursor: pointer;
                font-size: 16px;
            }

            button:hover {
                background: #00796b;
            }

        </style>

    </head>


    <body>

        <div class="container">

            <h1>
                Multiple File RAG Upload
            </h1>

            <p>
                Supported:
                PDF, DOCX, CSV, XLSX, XLS
            </p>


            <form
                action="/upload"
                method="post"
                enctype="multipart/form-data"
            >

                <input
                    type="file"
                    name="files"
                    multiple
                    required
                >


                <button type="submit">

                    Upload Files

                </button>

            </form>

        </div>

    </body>

    </html>
    """


# ==========================================
# MULTIPLE FILE UPLOAD
# ==========================================

@app.post("/upload")
async def upload_files(
    files: list[UploadFile]
):

    global vectorstore


    all_chunks = []

    uploaded_files = []


    for file in files:

        filename = file.filename


        if not filename:

            uploaded_files.append({
                "filename": "Unknown",
                "status": "Failed"
            })

            continue


        # Get extension

        if "." not in filename:

            uploaded_files.append({
                "filename": filename,
                "status": "Unsupported format"
            })

            continue


        extension = filename.rsplit(
            ".",
            1
        )[-1].lower()


        # Validate extension

        if extension not in ALLOWED_EXTENSIONS:

            uploaded_files.append({
                "filename": filename,
                "status": "Unsupported format"
            })

            continue


        # Unique temporary filename

        temp_filename = (
            f"uploaded_"
            f"{uuid.uuid4()}."
            f"{extension}"
        )


        try:

            # ==================================
            # SAVE FILE
            # ==================================

            with open(
                temp_filename,
                "wb"
            ) as buffer:

                shutil.copyfileobj(
                    file.file,
                    buffer
                )


            # ==================================
            # LOAD DOCUMENT
            # ==================================

            documents = load_file(
                temp_filename,
                filename
            )


            if not documents:

                uploaded_files.append({
                    "filename": filename,
                    "status": "No content found"
                })

                continue


            # ==================================
            # SPLIT DOCUMENT
            # ==================================

            chunks = splitter.split_documents(
                documents
            )


            # ==================================
            # ADD METADATA
            # ==================================

            for chunk in chunks:

                chunk.metadata[
                    "source_file"
                ] = filename


            all_chunks.extend(
                chunks
            )


            uploaded_files.append({
                "filename": filename,
                "status": "Uploaded",
                "chunks": len(chunks)
            })


        except Exception as error:

            uploaded_files.append({
                "filename": filename,
                "status": "Failed",
                "error": str(error)
            })


        finally:

            # Delete temporary file

            if os.path.exists(
                temp_filename
            ):

                os.remove(
                    temp_filename
                )


            await file.close()


    # ==========================================
    # ADD DOCUMENTS TO CHROMA
    # ==========================================

    if all_chunks:

        vectorstore.add_documents(
            documents=all_chunks
        )


    return {
        "message": "Files processed successfully",
        "total_files": len(files),
        "total_chunks": len(all_chunks),
        "files": uploaded_files
    }


# ==========================================
# QUESTION MODEL
# ==========================================

class QuestionRequest(BaseModel):

    question: str


# ==========================================
# ASK QUESTION
# ==========================================

@app.post("/ask")
async def ask_question(
    req: QuestionRequest
):

    question = req.question.strip()


    if not question:

        return {
            "error": "Question cannot be empty"
        }


    # ==========================================
    # CHECK VECTOR DATABASE
    # ==========================================

    document_count = (
        vectorstore
        ._collection
        .count()
    )


    if document_count == 0:

        return {
            "error": "Please upload files first!"
        }


    # ==========================================
    # RETRIEVER
    # ==========================================

    retriever = vectorstore.as_retriever(
        search_kwargs={
            "k": 5
        }
    )


    # ==========================================
    # RETRIEVE DOCUMENTS
    # ==========================================

    relevant_chunks = retriever.invoke(
        question
    )


    if not relevant_chunks:

        return {
            "answer": "I don't know",
            "sources": []
        }


    # ==========================================
    # CREATE CONTEXT
    # ==========================================

    context = "\n\n".join(

        chunk.page_content

        for chunk in relevant_chunks

    )


    # ==========================================
    # LLM CHAIN
    # ==========================================

    chain = prompt | llm


    response = chain.invoke({

        "context": context,

        "question": question

    })


    # ==========================================
    # GET SOURCE FILES
    # ==========================================

    sources = list({

        chunk.metadata.get(
            "source_file",
            chunk.metadata.get(
                "source",
                "Unknown"
            )
        )

        for chunk in relevant_chunks

    })


    # ==========================================
    # RESPONSE
    # ==========================================

    return {

        "question": question,

        "answer": response.content,

        "sources": sources

    }