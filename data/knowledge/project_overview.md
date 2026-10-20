# Project Overview

This project is a local-first chatbot system that can answer questions using a retrieval-augmented generation (RAG) pipeline.

The system combines three layers of context:
1. A local knowledge base built from Markdown and text documents.
2. A retrieval step that finds the most relevant document chunks for the user's question.
3. Live context from external sources such as news headlines.

This architecture helps the assistant stay grounded in relevant information instead of relying only on model memory.
