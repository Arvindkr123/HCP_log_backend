# AI First CRM Backend

This backend powers the HCP interaction logging flow for the AI-first CRM application. It exposes a small FastAPI service that accepts raw interaction notes, uses an LLM to structure them into usable CRM fields, stores the result in a local SQLite database, and returns a response that can be consumed by the frontend.

## What this backend does

The backend is responsible for:

- receiving interaction notes from the frontend
- extracting structured fields such as HCP name, interaction type, date, time, attendees, topics, materials, outcomes, sentiment, samples, and follow-ups
- saving the completed interaction log to the database
- returning both the saved record and the AI-generated draft/graph response

## Main architecture

The project is organized into a few focused modules:

- [src/app.py](src/app.py) - creates the FastAPI app and includes the API router
- [src/controllers/interaction_controller.py](src/controllers/interaction_controller.py) - defines the HTTP endpoints
- [src/services/interaction_service.py](src/services/interaction_service.py) - coordinates persistence and response building
- [src/services/llm_service.py](src/services/llm_service.py) - handles LLM-based extraction and response generation
- [src/schemas.py](src/schemas.py) - defines the Pydantic schema for interaction payloads
- [src/utils/db.py](src/utils/db.py) - initializes SQLite and SQLAlchemy session handling

## API endpoints

### Health check
- GET /health
- Returns a simple status message to confirm the API is running.

### Create interaction from a note
- POST /interactions/from-note
- Accepts a raw note and optional current form state.
- The backend forwards the note to the LLM service, which fills in structured values.
- The resulting interaction is saved to the database and returned to the client.

### List interactions
- GET /interactions
- Returns all saved interaction logs from the database.

## Request flow

1. The client sends a note to the /interactions/from-note endpoint.
2. The controller builds a basic payload and passes it to the interaction service.
3. The service asks the LLM service to generate a structured interaction draft.
4. The service normalizes the AI output, saves it to SQLite, and formats the final response.
5. The API returns the saved record along with metadata such as missing fields and filled fields.

## AI extraction flow

The LLM layer is built around LangChain and LangGraph.

It uses a tool-based extraction schema so the model is guided to return structured values instead of free-form text. The service also normalizes common issues such as:

- date and time format cleanup
- placeholder values like "n/a" or "not mentioned"
- follow-up formatting
- list and message normalization

This makes the AI output more consistent before it is stored.

## Database

The backend uses SQLite with SQLAlchemy.

- Database file: interaction.db
- Table: interactions_logs
- The database is initialized automatically when the app starts.

## Local setup

### 1. Create and activate a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```bash
pip install -e .
```

### 3. Set environment variables

Create a .env file in the project root if needed and add your LLM credentials, for example:

```env
GROQ_API_KEY=your_key_here
```

### 4. Run the backend

```bash
uvicorn src.app:app --reload
```

The API will be available at:

- http://127.0.0.1:8000/docs for Swagger UI
- http://127.0.0.1:8000/redoc for ReDoc

## Testing

Run tests with:

```bash
pytest
```

## Notes

- The project currently uses a local SQLite database, so it is suitable for development and demos.
- The backend is designed to be simple and extendable; adding a production database or a more advanced LLM pipeline later would be straightforward.
- CORS is enabled for the local frontend at http://localhost:5173 and http://127.0.0.1:5173.
