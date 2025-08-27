from fastapi import FastAPI, UploadFile, File
from typing import List
import os
from app.utils import save_upload, auto_edit
from app.crew_setup import run_agents

api = FastAPI(title="Instagram Agentic AI")

@api.post("/generate_post")
async def generate_post(files: List[UploadFile] = File(...)):
    photo_paths = []
    for file in files:
        raw = await file.read()
        path = save_upload(raw, file.filename)
        # quick auto edit so editor agent has something tangible
        edited = auto_edit(path)
        photo_paths.append(edited)

    result = run_agents(photo_paths)

    return {"photos": photo_paths, "agentic_result": result}
