from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from pipeline import run_pipeline
from email_fetcher import fetch_emails

app = FastAPI(
    title="Legal Complaint Analyzer — Day 1",
    description="Real-world NLP pipeline: IMAP email fetch + local model inference",
    version="1.0.0"
)

class TextRequest(BaseModel):
    text: str

@app.get("/")
def root():
    return {"status": "running", "service": "Legal Complaint Analyzer"}

@app.post("/analyze/text")
def analyze_text(req: TextRequest):
    if len(req.text.strip()) < 10:
        raise HTTPException(status_code=400, detail="Text too short")
    return {"input": req.text, "analysis": run_pipeline(req.text)}

@app.get("/analyze/emails")
def analyze_emails(limit: int = 10):
    try:
        emails = fetch_emails(limit=limit)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Email fetch failed: {str(e)}")

    results = []
    for mail in emails:
        full_text = f"{mail['subject']} {mail['body']}"
        analysis = run_pipeline(full_text)
        results.append({
            "email_meta": {
                "from": mail["from"],
                "date": mail["date"],
                "subject": mail["subject"]
            },
            "analysis": analysis
        })

    return {"total": len(results), "results": results}