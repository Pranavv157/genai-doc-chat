from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.chat_models import ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter


class RAGService:

    def __init__(self):
        self.retriever = None
        self.llm = None

    def build_index(self, file_path: str):
        loader = PyPDFLoader(file_path)
        docs = loader.load()

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=150
        )

        chunks = splitter.split_documents(docs)

        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )

        vectordb = FAISS.from_documents(chunks, embeddings)

        self.retriever = vectordb.as_retriever()

        self.llm = ChatOllama(
            model="llama3",
            temperature=0
        )

    def ask(self, question: str):
        if not self.retriever:
            raise Exception("Index not built. Call build_index() first.")

        docs = self.retriever.invoke(question)

        context = "\n".join([d.page_content for d in docs])

        prompt = f"""
        Answer using ONLY the context below.

        Context:
        {context}

        Question:
        {question}

        Answer:
        """

        response = self.llm.invoke(prompt)

        return response.content

