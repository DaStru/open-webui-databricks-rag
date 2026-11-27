# Open WebUI Agentic RAG with Databricks AI Search

![Open WebUI Databricks AI Search RAG](./assets/demo.gif)

An [Open WebUI](https://openwebui.com/) Pipe Function that turns [Databricks AI Search](https://www.databricks.com/product/artificial-intelligence/ai-search) into an agentic RAG. Each configured AI Search Endpoint is exposed as its own model in Open WebUI, and every answer is scoped to what the signed-in user is allowed to see.

See [my blog post](https://strunje.com/post/2026/11/open-webui-databricks-rag/) for more information.

## What it does

- **Authenticate as the signed-in user**: The user's JWT is exchanged for a Databricks OAuth token via OAuth token federation
- **Search**: An agent runs a hybrid search across all indexes the user can access in parallel, and sorts chunks by relevance
- **Iterate**: If the chunks don't answer the question, the agent rewrites the query and searches again, up to a configurable limit
- **Answer with citations**: The agent writes a grounded answer in the format Open WebUI needs for citations and streams it back

## Prerequisites

- An Open WebUI instance with SSO login enabled
- A Databricks workspace with:
  - An AI Search Endpoint and at least one AI Search Index created over a source table or view. See [Databricks' docs](https://docs.databricks.com/aws/en/ai-search/create-ai-search).
  - An account federation policy configured for OAuth token federation. See [the docs](https://docs.databricks.com/aws/en/dev-tools/auth/oauth-federation-policy#configure-account).
  - The signed-in users granted `SELECT` on the indexes they should be able to query
- An OpenAI-compatible connection configured in Open WebUI (used by the RAG agent for query writing, evaluation, and answering)

## Installation

1. In Open WebUI, go to Workspace → Functions and click + to create a new function
2. Paste the contents of [pipe-function.py](./pipe-function.py) into the editor and save it
3. Enable the function

## Configuration

The function is configured through its Valves:

| Valve | Default | Description |
| --- | --- | --- |
| `DATABRICKS_WORKSPACE_HOST` | `https://your-workspace.cloud.databricks.com` | URL of your Databricks workspace |
| `AI_SEARCH_ENDPOINTS` | `[{"endpoint_name": "my_endpoint", "name": "My Search Endpoint"}]` | JSON list of AI Search Endpoints to expose as Open WebUI models. Each entry needs an `endpoint_name` (the Databricks endpoint name) and an optional `name` (the display name shown in Open WebUI). |
| `MODEL` | `gpt-6.1-terra` | Model ID (as configured in your Open WebUI connection) used by the RAG agent |
| `CONTENT_COLUMN` | `content` | Index column containing the text of each chunk |
| `SOURCE_COLUMN` | `uri` | Index column containing the URI or name of the source document of each chunk |
| `MAX_SEARCH_ITERATIONS` | `3` | Maximum number of searches the agent may run for a single question before it must answer with what it has |
| `NUM_RESULTS` | `5` | Number of chunks to retrieve per index per search |
| `SYSTEM_PROMPT` | *(built-in)* | System prompt for the RAG agent |