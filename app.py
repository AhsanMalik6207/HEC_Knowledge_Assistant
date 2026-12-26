import numpy as np
import faiss
from pathlib import Path
from docx import Document
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="Enterprise Knowledge Assistant", page_icon="📚", layout="wide")

# Visible professional light theme
st.markdown("""
<style>
.stApp,[data-testid="stAppViewContainer"]{background:#F5F7FB;color:#172033}
[data-testid="stHeader"]{background:rgba(245,247,251,.95)}
.main .block-container{max-width:1200px;padding-top:2rem;padding-bottom:3rem}
[data-testid="stSidebar"]{background:#E9EEF5;border-right:1px solid #D5DDE8}
[data-testid="stSidebar"] *{color:#172033!important}
h1,h2,h3,h4{color:#14213D!important;font-weight:700!important}
p,label,li,.stMarkdown{color:#263449}
div[data-baseweb="input"]>div,div[data-baseweb="select"]>div,div[data-testid="stTextInput"] input{
 background:#FFFFFF!important;color:#172033!important;border:1px solid #AAB8CA!important;border-radius:8px!important}
div[data-baseweb="select"] input{color:#172033!important}
div[data-testid="stFileUploader"] section{background:#FFFFFF!important;border:1px dashed #8293AA!important;border-radius:10px!important}
div[data-testid="stFileUploader"] section *{color:#263449!important}
.stButton>button{background:#2457C5!important;color:#FFFFFF!important;border:1px solid #2457C5!important;border-radius:8px!important;font-weight:600!important;padding:.55rem 1rem!important}
.stButton>button:hover{background:#1746A2!important;border-color:#1746A2!important;color:#FFFFFF!important}
[data-testid="stExpander"]{background:#FFFFFF;border:1px solid #D7DFEA;border-radius:10px}
[data-testid="stExpander"] summary{color:#172033!important;font-weight:600}
[data-testid="stCaptionContainer"]{color:#526176!important}
.metadata-card{background:#FFFFFF;border:1px solid #D7DFEA;border-left:4px solid #2457C5;border-radius:8px;padding:12px 15px;margin:8px 0 14px;color:#263449}
hr{border-color:#D5DDE8!important}
</style>
""", unsafe_allow_html=True)

st.title("📚 Enterprise Knowledge Assistant")
st.markdown("Upload your documents and search information from your organizational knowledge base.")

DATA_DIR = Path("knowledge_store")
INDEX_FILE = DATA_DIR / "faiss_index.bin"
METADATA_FILE = DATA_DIR / "metadata.json"
MANIFEST_FILE = DATA_DIR / "manifest.json"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL)

model = load_embedding_model()

# Document extraction
def extract_pdf(file):
    data = []
    with pdfplumber.open(file) as pdf:
        for page_no, page in enumerate(pdf.pages, start=1):
            text = page.extract_text()
            if text and text.strip():
                data.append({"text": text, "filename": file.name, "page": page_no, "section": "General"})
    return data
