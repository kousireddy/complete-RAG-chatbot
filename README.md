# Chat With PDF (Basic RAG - CLI)

## Overview

This project is a Retrieval-Augmented Generation (RAG) application built using LangChain, Groq, HuggingFace Embeddings, and Chroma Vector Database.

The application allows users to ask questions about a PDF document. Instead of relying only on the LLM's training data, the system retrieves relevant content from the PDF and uses it as context to generate accurate answers.

---

## Features

* Load PDF documents
* Split documents into chunks
* Generate semantic embeddings
* Store vectors in Chroma
* Retrieve relevant chunks
* Generate answers using Groq LLM
* Command-line chat interface

---

## Tech Stack

* LangChain
* Groq (Llama 3.3)
* Chroma Vector Database
* HuggingFace Embeddings
* PyPDF
* Python

---

## Architecture

PDF
↓
Document Loader
↓
Text Splitter
↓
Embeddings
↓
Chroma Vector Store
↓
Retriever
↓
Groq LLM
↓
Answer

---

## Installation

```bash
pip install langchain
pip install langchain-groq
pip install langchain-community
pip install langchain-text-splitters
pip install langchain-huggingface
pip install langchain-chroma
pip install sentence-transformers
pip install pypdf
pip install python-dotenv
```

## Environment Variables

Create a .env file:

```env
GROQ_API_KEY=your_groq_api_key
```

## Usage

Place your PDF file inside the project folder.

Run:

```bash
python app.py
```

Ask questions:

```text
Ask: What is docker?
Ask: Explain docker.
Ask: What is containarization?
```

Exit:

```text
exit
```

## Learning Concepts

This project demonstrates:

* PDF Loading
* Document Chunking
* Embeddings
* Vector Databases
* Retrieval
* Prompt Engineering
* Retrieval-Augmented Generation (RAG)

## Future Improvements

* Conversational Memory
* Multiple PDF Support
* Source Citations
* Streaming Responses
* LangGraph Integration
* LangSmith Tracing
