# Local AI Candidate Matching Assistant

This project builds a local AI-assisted candidate matching system using:
- Python
- LangChain
- Chroma vector database
- Ollama local LLM
- a CSV-based candidate dataset

## Project Goal

The system helps users search and rank candidates for a job role by combining:
1. semantic retrieval with Chroma,
2. rule-based filtering based on role, experience, and skills,
3. a lightweight ranking pipeline,
4. and optional LLM-based summarization.

## Main Components

- `main.py` – interactive CLI entry point
- `vector.py` – loads the candidate dataset and builds the Chroma vector store
- `candidate_pipeline.py` – parses the user request, retrieves relevant candidates, ranks them, and builds a summary
- `candidate_job_role_dataset.csv` – local candidate dataset used for matching

## Architecture Overview

The workflow is:
1. User enters a hiring request or query.
2. The system extracts expected job role, experience level, and required skills.
3. Relevant candidates are retrieved from Chroma.
4. Candidates are ranked using a rule-based scoring system.
5. A summary is generated to explain the top matches.

## Requirements

Install the Python dependencies:

```bash
pip install -r requirment.txt
```

You also need Ollama installed locally and running, with a model such as `llama3.2` available.

## How to Run

From the project directory, run:

```bash
python main.py
```

Then enter a prompt such as:

```text
ID :Urutkan kandidat untuk posisi AI Engineer senior berdasarkan skill, pengalaman, dan kualifikasi.
```

```text
EN :Rank candidates for the Senior AI Engineer position based on skills, experience, and qualifications.
```

## Notes

- This project is designed for local experimentation and prototyping.
- The ranking logic is deterministic and based on structured data, which helps reduce hallucinations compared to relying only on the LLM.
- The LLM is used mainly for explanation and summarization, not as the sole source of truth.

## Security and Repository Notes

Sensitive local files and generated artifacts are excluded from Git by the `.gitignore` file, including:
- local dataset files,
- vector database files,
- Python environment folders,
- and other local runtime artifacts.
