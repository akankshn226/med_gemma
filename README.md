# MedGemma Medical Pre-screening Pipeline

A FastAPI-based medical intake backend that uses a vision-language model for patient screening and summary report generation.

## Project Structure

- `FastAPI/`
  - `main.py` - FastAPI application
  - `Dockerfile` - GPU-enabled Docker image definition
  - `docker-compose.yml` - Service definition with NVIDIA GPU reservations
  - `requirements.txt` - Runtime dependencies
  - `requirements-dev.txt` - Development and test dependencies
  - `tests/test_main.py` - Unit tests for `/chat` and `/generate-report`
- `ansible/deploy.yml` - Local Ansible playbook for Docker Compose deployment
- `.github/workflows/ci.yml` - CI pipeline for static analysis and tests

## Getting Started

### Run locally

1. Activate the Python virtual environment:
   ```powershell
   e:\med-gemma\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r FastAPI/requirements.txt -r FastAPI/requirements-dev.txt
   ```
3. Start the FastAPI app:
   ```powershell
   uvicorn FastAPI.main:app --host 0.0.0.0 --port 8000
   ```

### Run tests

Set the test environment to avoid loading the large Hugging Face model:

```powershell
$env:TEST_ENVIRONMENT = 'true'
python -m pytest FastAPI/tests/test_main.py -q
```

## Docker

Build and run the container with GPU support using Docker Compose:

```powershell
cd FastAPI
docker-compose up -d --build
```

The service will be available at `http://localhost:8000`.

## Ansible Deployment

Run the local deployment playbook from the repository root:

```powershell
ansible-playbook ansible/deploy.yml
```

This playbook checks that Docker is running and then starts `docker-compose up -d --build` in the `FastAPI` directory.

## GitHub Actions CI

The workflow defined in `.github/workflows/ci.yml` runs on pushes to `main` and performs:

- dependency installation
- `flake8` static analysis
- `pytest FastAPI/tests/test_main.py`

## Notes

- `FastAPI/main.py` loads the `google/medgemma-4b-it` model using `torch_dtype=torch.bfloat16` and `device_map="auto"`.
- Session history is stored in memory via `sessions = {}`.
- The `/chat` endpoint maintains conversational context.
- The `/generate-report` endpoint appends a final summary instruction and returns a structured SOAP report.
