# Chat with PDF

Chat with PDF is a beginner-friendly Retrieval-Augmented Generation (RAG)
project built with Python and Streamlit. Upload a text-based PDF, ask a
question, and receive an answer grounded in the PDF's contents.

## What the App Does

1. Reads text from an uploaded PDF with `pypdf`.
2. Splits the text into chunks of about 500 characters.
3. Converts every chunk into an embedding with `all-MiniLM-L6-v2`.
4. Stores the embeddings in a FAISS vector index.
5. Converts the user's question into an embedding.
6. Retrieves the three most similar PDF chunks.
7. Sends the retrieved context and question to `gemini-2.5-flash`.
8. Displays the generated answer in Streamlit.

## Architecture

```text
Uploaded PDF
    |
    v
pypdf text extraction
    |
    v
500-character text chunks
    |
    v
Sentence Transformer embeddings
    |
    v
FAISS IndexFlatL2
    |
    +---- User question -> Question embedding
                          |
                          v
                 Top 3 relevant chunks
                          |
                          v
                Context + question sent
                 to Gemini 2.5 Flash
                          |
                          v
                   Streamlit answer
```

## Folder Structure

```text
ChatWithPDF/
|-- .env.example       # Example environment variable file
|-- .gitignore         # Keeps secrets, caches, and local files out of Git
|-- app.py             # Streamlit UI and complete RAG pipeline
|-- pyrightconfig.json # Basic Python type-checking configuration
|-- requirements.txt   # Python dependencies
`-- README.md          # Setup and educational documentation
```

## Installation

### 1. Create a Virtual Environment

From the project folder, create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

The first run downloads the `all-MiniLM-L6-v2` embedding model, so it can take
a little longer than later runs.

### 3. Add Your Gemini API Key

Create a file named `.env` in the project folder. You can use `.env.example`
as a template:

```env
GEMINI_API_KEY=your_real_gemini_api_key_here
```

Create a free API key in
[Google AI Studio](https://aistudio.google.com/app/apikey). Do not commit your
`.env` file or share your API key.

The repository includes `.env.example` so other developers know which variable to set. Your real `.env` file is ignored by Git.

### 4. Run the App

```bash
streamlit run app.py
```

Streamlit will print a local URL, usually `http://localhost:8501`. Open it in
your browser, upload a PDF, and ask a question.

## What Are Embeddings?

An embedding is a list of numbers that represents the meaning of text.
Sentences with similar meanings usually have embeddings that are close
together mathematically.

In this project, the Sentence Transformers model `all-MiniLM-L6-v2` creates an
embedding for every PDF chunk. It also creates an embedding for the user's
question. Comparing these vectors helps the app find text related to the
question even when the exact words are different.

## What Is a Vector Database?

A vector database stores embeddings and searches for similar vectors. This
project uses FAISS, a library designed for fast similarity search.

`IndexFlatL2` stores each chunk embedding and compares vectors using L2
distance. A smaller L2 distance means two embeddings are more similar. The app
uses FAISS to retrieve the three PDF chunks closest to the question embedding.

## How the RAG Flow Works

RAG stands for Retrieval-Augmented Generation:

1. **Retrieve:** FAISS finds the three PDF chunks most relevant to the user's
   question.
2. **Augment:** The app adds those chunks to the prompt as context.
3. **Generate:** Gemini reads the context and generates an answer.

This approach gives the model useful information from the PDF without sending
the entire document for every question. The prompt also tells the model to say
when the retrieved context does not contain an answer.

## Example Questions

- What is the main topic of this document?
- Summarize the key findings.
- What conclusions does the author make?
- Which dates or deadlines are mentioned?
- Explain the most important idea in simple terms.

## Beginner Notes

- This app works best with PDFs that contain selectable text.
- Scanned PDFs usually need Optical Character Recognition (OCR), which is not
  included in this beginner project.
- The FAISS index is kept in Streamlit session memory. It is recreated when a
  new PDF is uploaded or when the app restarts.
- Gemini offers a free tier with usage limits. Free-tier prompts may be used
  by Google to improve its products.

## Publishing Notes

Before pushing this project to a public repository, make sure `.env`, `.venv/`, `__pycache__/`, and any uploaded private PDFs are not committed. The included `.gitignore` is configured to keep those local files out of Git.

