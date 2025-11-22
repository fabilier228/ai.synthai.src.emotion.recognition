from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
from emotion_classifier import classify_text

app = FastAPI(
    title="Emotion Recognition API",
    description="Microservice for emotion detection in text",
    version="1.0.0"
)

class TextRequest(BaseModel):
    text: str
    return_probs: bool = False
    threshold: Optional[float] = None

class BatchTextRequest(BaseModel):
    texts: List[str]
    return_probs: bool = False
    threshold: Optional[float] = None

class EmotionResponse(BaseModel):
    label: str
    probs: Optional[List[float]] = None

@app.get("/")
async def root():
    return {
        "service": "Emotion Recognition API",
        "status": "healthy",
        "version": "1.0.0"
    }

@app.get("/health")
async def health_check():
    return {"status": "ok"}

@app.post("/detect_emotion", response_model=EmotionResponse)
async def detect_emotion(request: TextRequest):
    """
    Detect emotion in a single text string.
    
    - **text**: The text to analyze (required)
    - **return_probs**: Return probability distribution (optional, default: False)
    - **threshold**: Confidence threshold for uncertain classification (optional)
    """
    try:
        if not request.text or not request.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        result = classify_text(
            request.text, 
            return_probs=request.return_probs,
            threshold=request.threshold
        )
        
        if isinstance(result, dict):
            return EmotionResponse(
                label=result["label"],
                probs=result.get("probs")
            )
        else:
            return EmotionResponse(label=result)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing text: {str(e)}")

@app.post("/detect_emotion_batch")
async def detect_emotion_batch(request: BatchTextRequest):
    """
    Detect emotions in multiple text strings.
    
    - **texts**: List of texts to analyze (required)
    - **return_probs**: Return probability distributions (optional, default: False)
    - **threshold**: Confidence threshold for uncertain classification (optional)
    """
    try:
        if not request.texts or len(request.texts) == 0:
            raise HTTPException(status_code=400, detail="Texts list cannot be empty")
        
        results = classify_text(
            request.texts,
            return_probs=request.return_probs,
            threshold=request.threshold
        )
        
        return {"results": results}
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing texts: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8082)
