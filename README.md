# cmpy CVD Equipment AI Assistant

End-to-end AI solution on Azure for semiconductor equipment support.
Demonstrates RAG, LLM agents, MCP, predictive analytics, and Azure deployment.

## Architecture

```
Documents (PDF/TXT)
      │
      ▼
Azure Blob Storage ──► Document Chunker ──► Azure AI Search (vector index)
                                                    │
                                              RAG Pipeline
                                                    │
                                         Azure OpenAI (GPT-4o)
                                                    │
                                          LangGraph ReAct Agent
                                         ┌──────────┴──────────┐
                                   search_docs          predict_failure
                                         │                      │
                                  AI Search              scikit-learn model
                                                                │
                                                    MCP Server (stdio)
                                                                │
                                                    FastAPI (HTTP)
                                                                │
                                                  Azure Container Apps
```

## Features

| Feature | Technology |
|---|---|
| Hybrid search (keyword + vector) | Azure AI Search |
| RAG pipeline | Azure OpenAI + AI Search |
| ReAct AI agent with tools | LangGraph |
| MCP protocol server | `mcp` Python SDK |
| Predictive maintenance model | scikit-learn GradientBoosting |
| REST API | FastAPI |
| Infrastructure as code | Azure Bicep |
| Container deployment | Azure Container Apps |

## Quick Start

### 1. Prerequisites
- Azure subscription with Azure OpenAI access
- Python 3.12+

### 2. Deploy Azure infrastructure
```bash
az group create --name rg-cmpy --location westeurope
az deployment group create \
  --resource-group rg-cmpy \
  --template-file infra/main.bicep
```

### 3. Configure environment
```bash
cp .env.example .env
# Fill in the values from Azure portal
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Generate synthetic manuals and index them
```bash
python scripts/generate_manuals.py   # creates data/manuals/*.txt
python -m ingestion.indexer          # embeds + uploads to AI Search
```

### 6. Train the predictive model
```bash
python -m analytics.train
```

### 7. Run locally
```bash
uvicorn api.main:app --reload
# API docs: http://localhost:8000/docs
```

### 8. Use via MCP (Claude Desktop)
Add to `claude_desktop_config.json`:
```json
{
  "mcpServers": {
    "cmpy-assistant": {
      "command": "python",
      "args": ["-m", "mcp_server.server"],
      "cwd": "/path/to/azure-ai-assistant"
    }
  }
}
```

## API Examples

**RAG query:**
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the steps to resolve error E003?"}'
```

**Agent (multi-tool):**
```bash
curl -X POST http://localhost:8000/agent \
  -H "Content-Type: application/json" \
  -d '{"message": "Reactor at 1250°C, 45 mTorr, 800 sccm, 2200h since maintenance. Risk?"}'
```

**Failure prediction:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"temperature_celsius": 1250, "pressure_mtorr": 45, "gas_flow_sccm": 800, "hours_since_maintenance": 2200}'
```

## Deploy to Azure Container Apps

```bash
# Build and push image
az acr build --registry <acr-name> --image cmpy-assistant:latest .

# Update container app
az containerapp update \
  --name cmpy-api \
  --resource-group rg-cmpy \
  --image <acr-name>.azurecr.io/cmpy-assistant:latest
```

## Project Structure

```
├── scripts/          generate_manuals.py — synthetic doc generation
├── ingestion/        chunker.py, indexer.py — doc pipeline to AI Search
├── rag/              pipeline.py — hybrid search + GPT-4o generation
├── agents/           tools.py, graph.py — LangGraph ReAct agent
├── mcp_server/       server.py — MCP protocol server
├── analytics/        train.py, predict.py — failure prediction model
├── api/              main.py — FastAPI REST API
├── infra/            main.bicep — Azure infrastructure
└── data/             manuals/, failure_model.joblib
```
