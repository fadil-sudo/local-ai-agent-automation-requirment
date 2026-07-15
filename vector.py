from __future__ import annotations

import os
from typing import Any

import pandas as pd
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings


candidate_df = pd.read_csv("candidate_job_role_dataset.csv")
embeddings = OllamaEmbeddings(model="mxbai-embed-large")

db_location = "./chroma_langchain_db"

vector_store = Chroma(
    collection_name="candidate_job_role",
    embedding_function=embeddings,
    persist_directory=db_location,
)

if not os.path.exists(os.path.join(db_location, "chroma.sqlite3")):
    documents = []
    ids = []

    for index, row in candidate_df.iterrows():
        document = Document(
            page_content=(
                f"ID: {row['candidate_id']}\n"
                f"Job role: {row['job_role']}\n"
                f"Qualification: {row['qualification']}\n"
                f"Experience: {row['experience_level']}\n"
                f"Skills: {row['skills']}"
            ),
            metadata={
                "candidate_id": int(row["candidate_id"]),
                "job_role": row["job_role"],
                "qualification": row["qualification"],
                "experience_level": row["experience_level"],
                "skills": row["skills"],
            },
            id=str(index),
        )
        ids.append(str(index))
        documents.append(document)

    vector_store.add_documents(documents=documents, ids=ids)


def get_retriever(k: int = 5) -> Any:
    return vector_store.as_retriever(search_kwargs={"k": k})