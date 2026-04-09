# Emotion Recognition Microservice

FastAPI-based microservice for emotion detection in text using transformers.

## Features
- Single text emotion detection
- Batch text processing
- Probability distribution output
- Confidence threshold support

## API Endpoints

### `POST /detect_emotion`
Detect emotion in a single text.

**Request:**
```json
{
  "text": "This is amazing!",
  "return_probs": false,
  "threshold": 0.7
}
```

**Response:**
```json
{
  "label": "positive",
  "probs": null
}
```

### `POST /detect_emotion_batch`
Detect emotions in multiple texts.

**Request:**
```json
{
  "texts": ["Great product!", "Very disappointed"],
  "return_probs": true
}
```

### `GET /health`
Health check endpoint.

## Local Development

```bash
pip install -r requirements.txt
python main.py
```

Server runs on http://localhost:8082

## Integration Test Reports

Install test report tooling:

```bash
pip install -r requirements-dev.txt
```

Generate integration tests with XML and HTML reports:

```bash
python3 -m pytest tests/integration_test.py \
  --junitxml=reports/integration/junit.xml \
  --html=reports/integration/report.html --self-contained-html
```

Generated artifacts:

- `reports/integration/junit.xml` (JUnit XML for CI)
- `reports/integration/report.html` (HTML report)

## Docker

```bash
docker build -t emotion-recognition .
docker run -p 8082:8082 emotion-recognition
```
