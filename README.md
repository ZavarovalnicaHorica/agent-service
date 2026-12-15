# Horica – AgentService

AI-assisted vehicle insurance claim processing using Python, LangGraph, Groq and Apache Kafka.

## Functionality

- Deterministic risk assessment and automatic approval of eligible claims.
- Data agent for retrieving claim, policy and document information.
- Recommendation agent for multimodal evidence analysis.
- Human-in-the-Loop review, approval, rejection and reanalysis.
- Error handling, retries and duplicate event protection.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
docker compose up -d
```

Configure the LLM API key and Kafka settings in `.env`.

## Run

In separate terminals:

```bash
python mock_server.py
python main.py --apply-mock
python test_producer.py claim-002
```

## Testing

```bash
python -m pytest -q
python -u run_visual_claims.py --delay 65 --timeout 600
```

- 49 automated tests passed.
- 20/20 live visual workflow tests passed.
- All three employee decision paths and reanalysis tested.

By default the business services are mocked. With `--real-services` the agent reads the real ClaimsService,
PolicyService and DocumentService (REST, signed in as an AGENT account) and calls RiskService over gRPC with TLS
(`real_services.py`; settings in `.env.example`). Detailed visual accuracy evaluation remains future work.

```bash
python main.py --real-services            # real model (LLM key in .env)
python main.py --real-services --mock-llm # simulated model
```