import os
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from huggingface_hub import InferenceClient

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Models must be served by a HuggingFace Inference Provider; older models such as
# Mistral-7B / Zephyr / Qwen2.5-7B are no longer deployed on any provider.
DEFAULT_LLM_MODEL = "openai/gpt-oss-20b"

SYSTEM_PROMPT = (
    "You are an assistant for question-answering tasks. "
    "Use ONLY the retrieved context below to answer the question. "
    'If the answer is not in the context, say "I don\'t know." '
    "Keep your answer concise and factual."
)


def load_document(file_path: str) -> list:
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext in (".txt", ".md"):
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return loader.load()


def build_vectorstore(file_path: str) -> tuple:
    docs = load_document(file_path)
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vectorstore = FAISS.from_documents(chunks, embeddings)
    return vectorstore, len(docs), len(chunks)


class RAGPipeline:
    def __init__(self, vectorstore: FAISS, hf_token: str, model_id: str = DEFAULT_LLM_MODEL):
        self.retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
        self.model_id = model_id
        self.client = InferenceClient(provider="auto", token=hf_token)

    def query(self, question: str, model_id: str | None = None) -> dict:
        model = model_id or self.model_id
        source_docs = self.retriever.invoke(question)
        context = "\n\n".join(doc.page_content for doc in source_docs)

        messages = [
            {"role": "system", "content": f"{SYSTEM_PROMPT}\n\nContext:\n{context}"},
            {"role": "user", "content": question},
        ]

        try:
            response = self.client.chat_completion(
                model=model,
                messages=messages,
                max_tokens=1024,
                temperature=0.1,
            )
        except Exception as e:
            if "model_not_supported" in str(e) or "not supported by any provider" in str(e):
                raise RuntimeError(
                    f"Model '{model}' is not available on any Inference Provider enabled "
                    "for your HuggingFace account. Pick another model, or enable more "
                    "providers at https://huggingface.co/settings/inference-providers"
                ) from e
            raise
        answer = (response.choices[0].message.content or "").strip()

        page_refs = sorted(
            {doc.metadata.get("page", i) for i, doc in enumerate(source_docs)}
        )
        return {
            "answer": answer,
            "source_chunks": [doc.page_content[:200] for doc in source_docs],
            "page_refs": page_refs,
        }
