from fastapi import FastAPI, UploadFile, File
import os
from app.services.rag import RAGService

app = FastAPI()

rag = RAGService()

UPLOAD_DIR = "uploads"


# Upload + index document

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    
    os.makedirs(UPLOAD_DIR, exist_ok=True)  # create folder if not exists
    
    file_path = f"{UPLOAD_DIR}/{file.filename}"

    # save file
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)

    # build index
    rag.build_index(file_path)

    return {"message": "File indexed successfully"}
@app.get("/ask")
def ask(q: str):

    answer = rag.ask(q)

    return {"answer": answer}
