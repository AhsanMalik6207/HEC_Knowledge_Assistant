
import streamlit as st
import pdfplumber
import json
import re
import hashlib
import numpy as np
import faiss

from pathlib import Path
from docx import Document
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. APPLICATION CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Enterprise Knowledge Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 Enterprise Knowledge Assistant")

st.write(
    "Upload your documents and search information "
    "from your organizational knowledge base."
)


# --------------------------------------------------
# 2. CONSTANTS
# --------------------------------------------------

DATA_DIR = Path("knowledge_store")

INDEX_FILE = DATA_DIR / "faiss_index.bin"
METADATA_FILE = DATA_DIR / "metadata.json"
MANIFEST_FILE = DATA_DIR / "manifest.json"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

EMBEDDING_MODEL = "all-MiniLM-L6-v2"


# --------------------------------------------------
# 3. LOAD EMBEDDING MODEL
# --------------------------------------------------

@st.cache_resource
def load_embedding_model():

    model = SentenceTransformer(
        EMBEDDING_MODEL
    )

    return model


model = load_embedding_model()


# --------------------------------------------------
# 4. DOCUMENT EXTRACTION FUNCTIONS
# --------------------------------------------------

def extract_pdf(file):

    extracted_data = []

    with pdfplumber.open(file) as pdf:

        for page_number, page in enumerate(
            pdf.pages, start=1
        ):

            text = page.extract_text()

            if text and text.strip():

                extracted_data.append({

                    "text": text,

                    "filename": file.name,

                    "page": page_number,

                    "section": "General"

                })

    return extracted_data


def extract_docx(file):

    doc = Document(file)

    extracted_data = []

    current_section = "General"

    for paragraph in doc.paragraphs:

        text = paragraph.text.strip()

        if not text:
            continue

        style = paragraph.style.name.lower()

        if "heading" in style or style == "title":

            current_section = text

        else:

            extracted_data.append({

                "text": text,

                "filename": file.name,

                "page": None,

                "section": current_section

            })

    return extracted_data


def extract_txt(file):

    text = file.read().decode(
        "utf-8",
        errors="ignore"
    )

    return [{

        "text": text,

        "filename": file.name,

        "page": None,

        "section": "General"

    }]


def extract_md(file):

    text = file.read().decode(
        "utf-8",
        errors="ignore"
    )

    extracted_data = []

    current_section = "General"

    content = []

    for line in text.splitlines():

        heading = re.match(r"^#{1,6}\s+(.+)", line)

        if heading:

            if content:

                extracted_data.append({

                    "text": "\n".join(content),

                    "filename": file.name,

                    "page": None,

                    "section": current_section

                })

                content = []

            current_section = heading.group(1).strip()

        else:

            content.append(line)

    if content:

        extracted_data.append({

            "text": "\n".join(content),

            "filename": file.name,

            "page": None,

            "section": current_section

        })

    return extracted_data


# --------------------------------------------------
# 5. DOCUMENT ROUTER
# --------------------------------------------------

def extract_document(file):

    extension = Path(file.name).suffix.lower()

    if extension == ".pdf":

        return extract_pdf(file)

    elif extension == ".docx":

        return extract_docx(file)

    elif extension == ".txt":

        return extract_txt(file)

    elif extension == ".md":

        return extract_md(file)

    else:

        return []


# --------------------------------------------------
# 6. TEXT CHUNKING
# --------------------------------------------------

def create_chunks(documents):

    chunks = []

    for document in documents:

        text = re.sub(
            r"\s+",
            " ",
            document["text"]
        ).strip()

        start = 0

        while start < len(text):

            end = min(
                start + CHUNK_SIZE,
                len(text)
            )

            chunk_text = text[start:end].strip()

            if chunk_text:

                year_match = re.search(
                    r"\b(?:19|20)\d{2}\b",
                    chunk_text
                )

                chunks.append({

                    "text": chunk_text,

                    "filename": document["filename"],

                    "page": document.get("page"),

                    "section": document.get(
                        "section",
                        "General"
                    ),

                    "year": (
                        year_match.group(0)
                        if year_match else None
                    )

                })

            if end == len(text):
                break

            start = end - CHUNK_OVERLAP

    return chunks


# --------------------------------------------------
# 7. DOCUMENT FINGERPRINT
# --------------------------------------------------

def create_manifest(files):

    manifest = {}

    for file in files:

        file_hash = hashlib.sha256(
            file.getvalue()
        ).hexdigest()

        manifest[file.name] = file_hash

    return manifest


# --------------------------------------------------
# 8. CREATE FAISS VECTOR DATABASE
# --------------------------------------------------

def create_vector_database(chunks):

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# --------------------------------------------------
# 9. SAVE KNOWLEDGE BASE
# --------------------------------------------------

def save_knowledge_base(index, chunks, manifest):

    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    faiss.write_index(
        index,
        str(INDEX_FILE)
    )

    with open(
        METADATA_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            chunks,
            file,
            indent=4,
            ensure_ascii=False
        )

    with open(
        MANIFEST_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )


# --------------------------------------------------
# 10. LOAD EXISTING KNOWLEDGE BASE
# --------------------------------------------------

def load_knowledge_base():

    if not (
        INDEX_FILE.exists()
        and METADATA_FILE.exists()
        and MANIFEST_FILE.exists()
    ):

        return None, [], {}

    index = faiss.read_index(
        str(INDEX_FILE)
    )

    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        metadata = json.load(file)

    with open(
        MANIFEST_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        manifest = json.load(file)

    return index, metadata, manifest


# --------------------------------------------------
# 11. SEMANTIC SEARCH
# --------------------------------------------------

def search_documents(
    question,
    index,
    metadata,
    selected_document,
    selected_section
):

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    )

    scores, indices = index.search(
        query_embedding,
        min(30, index.ntotal)
    )

    results = []

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx < 0:
            continue

        chunk = metadata[idx]

        if (
            selected_document != "All documents"
            and chunk["filename"] != selected_document
        ):
            continue

        if (
            selected_section != "All sections"
            and chunk["section"] != selected_section
        ):
            continue

        results.append({

            "score": float(score),

            "text": chunk["text"],

            "filename": chunk["filename"],

            "page": chunk["page"],

            "section": chunk["section"],

            "year": chunk["year"]

        })

    return results[:5]


# --------------------------------------------------
# 12. SIDEBAR
# --------------------------------------------------

st.sidebar.title("Knowledge Base")

uploaded_files = st.sidebar.file_uploader(

    "Upload documents",

    type=["pdf", "docx", "txt", "md"],

    accept_multiple_files=True

)


# Load existing knowledge base

index, metadata, saved_manifest = load_knowledge_base()


# Analyze uploaded documents

if uploaded_files:

    current_manifest = create_manifest(
        uploaded_files
    )

    if current_manifest != saved_manifest:

        if st.sidebar.button(
            "Analyze Documents",
            type="primary"
        ):

            with st.spinner(
                "Analyzing uploaded documents..."
            ):

                documents = []

                for file in uploaded_files:

                    documents.extend(
                        extract_document(file)
                    )

                chunks = create_chunks(
                    documents
                )

                if not chunks:

                    st.error(
                        "No readable text found."
                    )

                else:

                    index = create_vector_database(
                        chunks
                    )

                    save_knowledge_base(
                        index,
                        chunks,
                        current_manifest
                    )

                    st.success(
                        f"Successfully analyzed {len(chunks)} chunks."
                    )

                    st.rerun()

    else:

        st.sidebar.success(
            "Documents already analyzed."
        )


# --------------------------------------------------
# 13. DOCUMENT FILTERS
# --------------------------------------------------

if metadata:

    document_names = sorted({

        item["filename"]
        for item in metadata

    })

    selected_document = st.sidebar.selectbox(

        "Search documents",

        ["All documents"] + document_names

    )

    available_sections = sorted({

        item["section"]
        for item in metadata

        if (
            selected_document == "All documents"
            or item["filename"] == selected_document
        )

    })

    selected_section = st.sidebar.selectbox(

        "Filter by section / heading",

        ["All sections"] + available_sections

    )

else:

    selected_document = "All documents"

    selected_section = "All sections"


# --------------------------------------------------
# 14. MAIN SEARCH INTERFACE
# --------------------------------------------------

st.subheader("Ask your documents")

question = st.text_input(

    "Enter your question",

    placeholder="Ask something about your uploaded documents..."

)


if st.button("Search Documents"):

    if not metadata or index is None:

        st.warning(
            "Please upload and analyze documents first."
        )

    elif not question.strip():

        st.warning(
            "Please enter a question."
        )

    else:

        with st.spinner(
            "Searching your knowledge base..."
        ):

            results = search_documents(

                question,

                index,

                metadata,

                selected_document,

                selected_section

            )

        if not results or results[0]["score"] < 0.28:

            st.warning(
                "I cannot find the intended information "
                "from the uploaded documents"
            )

        else:

            st.success(
                f"Found {len(results)} relevant source chunks."
            )

            for i, result in enumerate(
                results,
                start=1
            ):

                with st.expander(
                    f"Source {i}: {result['filename']}",
                    expanded=True
                ):

                    st.write(
                        "**Exact extracted text:**"
                    )

                    st.write(
                        result["text"]
                    )

                    st.divider()

                    st.write(
                        f"**Document:** {result['filename']}"
                    )

                    st.write(
                        f"**Page:** {result['page'] or 'Not available'}"
                    )

                    st.write(
                        f"**Section:** {result['section']}"
                    )

                    st.write(
                        f"**Year:** {result['year'] or 'Not identified'}"
                    )

                    st.write(
                        f"**Similarity score:** {result['score']:.4f}"
                    )


# --------------------------------------------------
# 15. FOOTER
# --------------------------------------------------

st.sidebar.divider()

st.sidebar.caption(
    "Enterprise Knowledge Assistant | "
    "Powered by Python, FAISS and Sentence Transformers"
)
