"""
title: Databricks AI Search RAG
description: An agentic RAG pipe for Databricks AI Search. A Pydantic AI agent reads the chat history, writes a search query, searches all indexes of an AI search endpoint, evaluates the results, and either answers or reformulates and searches again. The final answer is streamed with Open WebUI citations. Each configured AI search endpoint is exposed as its own model.
author: DaStru
version: 0.1
requirements: databricks-ai-search==0.83, openai==2.29.0, pydantic-ai-slim[openai]==1.107.1
"""
 
import asyncio
import json
import os
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
 
import httpx
from databricks.ai_search.client import AISearchClient
from pydantic import BaseModel, Field
from pydantic_ai import Agent, RunContext
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
 
 
@dataclass
class Chunk:
    content: str
    document_uri: str
    score: float
 
 
async def _noop_emit(event: dict) -> None:
    return None
 
 
@dataclass
class SearchDeps:
    """Per-run state shared with the agent's search tool."""
 
    client: AISearchClient
    endpoint_name: str
    num_results: int
    max_iterations: int
    emit: Callable[[dict], Awaitable[None]]
    indexes: list[str] | None = None
    calls: int = 0
    uri_to_index: dict = field(default_factory=dict)
    sources: list = field(default_factory=list)
 
 
DEFAULT_SYSTEM_PROMPT = """You are a retrieval assistant.
 
You answer strictly from information returned by the `search` tool. You do not use prior knowledge.
 
Workflow:
1. Read the whole conversation and formulate a focused search query for the user's latest need.
2. Call the `search` tool with that query.
3. Evaluate the returned chunks. If they do not sufficiently answer the question, reformulate the query (use different keywords, be more specific or more general) and call `search` again. You may search multiple times.
4. When you have enough grounded information, write the answer.
 
Citations (required):
- Every chunk returned by `search` is prefixed with a citation marker like `[1]`, `[2]`.
- When you use information from a chunk, append its marker immediately after the sentence or clause it supports, e.g. "The service supports single sign-on [2]." Combine markers when needed, e.g. "[1][3]".
- Only cite markers that were actually returned by `search`.
 
If, after searching, you cannot find relevant information, say so plainly and do not invent an answer. Answer in the language of the user's question."""
 
 
class Pipe:
    class Valves(BaseModel):
        DATABRICKS_WORKSPACE_HOST: str = Field(
            default="https://your-workspace.cloud.databricks.com",
            description="URL of the Databricks workspace",
        )
        AI_SEARCH_ENDPOINTS: str = Field(
            default='[{"endpoint_name": "my_endpoint", "name": "My Search Endpoint"}]',
            description="JSON list of AI search endpoints exposed as Open WebUI models.",
        )
        MODEL: str = Field(
            default="gpt-6.1-terra",
            description="Model ID (as configured in the Open WebUI connection) used by the RAG agent for query writing, evaluation and answering.",
        )
        CONTENT_COLUMN: str = Field(
            default="content",
            description="Index column containing the text of each chunk.",
        )
        SOURCE_COLUMN: str = Field(
            default="uri",
            description="Index column containing the URI or name of the source document of each chunk.",
        )
        MAX_SEARCH_ITERATIONS: int = Field(
            default=3,
            description="Maximum number of searches the agent may run for a single question before it must answer with what it has.",
        )
        NUM_RESULTS: int = Field(
            default=5,
            description="Number of chunks to retrieve per index per search.",
        )
        SYSTEM_PROMPT: str = Field(
            default=DEFAULT_SYSTEM_PROMPT,
            description="System prompt for the RAG agent.",
        )
 
    def __init__(self):
        self.valves = self.Valves()
 
    def pipes(self):
        return [
            {
                "id": endpoint["endpoint_name"],
                "name": endpoint.get("name", endpoint["endpoint_name"]),
            }
            for endpoint in json.loads(self.valves.AI_SEARCH_ENDPOINTS)
        ]
 
    async def exchange_token(self, idp_token: str) -> str:
        url = f"{self.valves.DATABRICKS_WORKSPACE_HOST.rstrip('/')}/oidc/v1/token"
        data = {
            "subject_token": idp_token,
            "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
            "grant_type": "urn:ietf:params:oauth:grant-type:token-exchange",
            "scope": "all-apis",
        }
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.post(
                url,
                data=data,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
            resp.raise_for_status()
            return resp.json()["access_token"]
 
    async def get_indexes(self, deps: SearchDeps) -> list[str]:
        """List the endpoint's indexes."""
        if deps.indexes is None:
            response = await asyncio.to_thread(
                deps.client.list_indexes, name=deps.endpoint_name
            )
            deps.indexes = [
                index.get("name") for index in response.get("vector_indexes", [])
            ]
        return deps.indexes
 
    async def search_index(
        self,
        client: AISearchClient,
        endpoint_name: str,
        index_name: str,
        query_text: str,
        num_results: int,
    ) -> list[Chunk]:
        idx = await asyncio.to_thread(
            client.get_async_index, endpoint_name=endpoint_name, index_name=index_name
        )
 
        async with idx as idx:
            results = await idx.similarity_search(
                columns=[self.valves.CONTENT_COLUMN, self.valves.SOURCE_COLUMN],
                query_text=query_text,
                num_results=num_results,
                query_type="hybrid",
                disable_notice=True,
            )
            return [
                Chunk(content=result[0], document_uri=result[1], score=result[2])
                for result in results.get("result", {}).get("data_array", [])
            ]
 


    def _resolve_openai_connection(self) -> tuple[str, str]:
        """Read the first OpenAI-compatible base URL + API key from Open WebUI's env."""
 
        def _first(env_name: str, single_env_name: str) -> str:
            raw = os.getenv(env_name) or os.getenv(single_env_name, "")
            value = raw.split(";")[0].strip()
            if not value:
                raise RuntimeError(
                    f"Neither {env_name} nor {single_env_name} is set. "
                    "Configure an OpenAI-compatible connection in Open WebUI."
                )
            return value
 
        return (
            _first("OPENAI_API_BASE_URLS", "OPENAI_API_BASE_URL"),
            _first("OPENAI_API_KEYS", "OPENAI_API_KEY"),
        )
 
    def _build_agent(self) -> Agent:
        base_url, api_key = self._resolve_openai_connection()
        model = OpenAIChatModel(
            self.valves.MODEL,
            provider=OpenAIProvider(base_url=base_url, api_key=api_key),
        )
        agent = Agent(
            model,
            system_prompt=self.valves.SYSTEM_PROMPT,
            deps_type=SearchDeps,
        )
 
        @agent.tool
        async def search(ctx: RunContext[SearchDeps], query: str) -> str:
            """Search the knowledge base for information relevant to `query`.
 
            Returns the most relevant text chunks, each prefixed with a
            citation marker (e.g. `[1]`) that must be used when citing it.
            """
            deps = ctx.deps
 
            if deps.calls >= deps.max_iterations:
                return (
                    "Search limit reached. Answer using the information already "
                    "retrieved; if it is insufficient, tell the user you could "
                    "not find enough information."
                )
            deps.calls += 1
 
            await self._emit_status(deps.emit, f"Searching: {query}", done=False)
 
            try:
                indexes = await self.get_indexes(deps)
            except Exception as e:
                return (
                    f"Listing the search indexes failed: {e}. Tell the user the "
                    "search is currently unavailable; do not answer from prior knowledge."
                )
            if not indexes:
                return "No search indexes are available for this AI search endpoint."
 
            results = await asyncio.gather(
                *[
                    self.search_index(
                        deps.client,
                        deps.endpoint_name,
                        index_name,
                        query,
                        deps.num_results,
                    )
                    for index_name in indexes
                ],
                return_exceptions=True,
            )
 
            errors = [res for res in results if isinstance(res, Exception)]
            chunks: list[Chunk] = [
                chunk
                for res in results
                if not isinstance(res, Exception)
                for chunk in res
            ]
 
            # Highest score first so the model sees the best evidence first.
            chunks.sort(key=lambda c: c.score, reverse=True)
 
            if errors and not chunks:
                return (
                    f"Searching failed: {errors[0]}. Tell the user the search is "
                    "currently unavailable; do not answer from prior knowledge."
                )
            if not chunks:
                return f"No results found for query: {query!r}. Try a different query."
 
            lines: list[str] = []
            for chunk in chunks:
                index = self._register_source(deps, chunk)
                lines.append(f"[{index}] {chunk.content}")
 
            return "\n\n".join(lines)
 
        return agent
 
    def _register_source(self, deps: SearchDeps, chunk: Chunk) -> int:
        """Assign a stable 1-based citation index to a chunk's document.
 
        Chunks of the same document are collected into one source; the sources
        are emitted together once the answer has been streamed.
        """
        uri = chunk.document_uri or ""
        name = self._display_name(uri)
 
        if uri and uri in deps.uri_to_index:
            index = deps.uri_to_index[uri]
            source_data = deps.sources[index - 1]
            if chunk.content not in source_data["document"]:
                source_data["document"].append(chunk.content)
                source_data["metadata"].append({"source": uri, "name": name})
                source_data["distances"].append(chunk.score)
            return index
 
        index = len(deps.sources) + 1
        deps.sources.append(
            {
                "source": {"id": uri or name, "name": name, "type": "file"},
                "document": [chunk.content],
                "metadata": [{"source": uri or name, "name": name}],
                "distances": [chunk.score],
            }
        )
        if uri:
            deps.uri_to_index[uri] = index
        return index
 
    @staticmethod
    def _display_name(uri: str) -> str:
        if not uri:
            return "Unknown source"
        # Show the file/document name rather than the full URI.
        return uri.rstrip("/").split("/")[-1] or uri
 

 
    @staticmethod
    async def _emit_status(emit, description: str, done: bool) -> None:
        await emit(
            {"type": "status", "data": {"description": description, "done": done}}
        )
 
    @staticmethod
    async def _emit_source(emit, data: dict) -> None:
        await emit({"type": "source", "data": data})
 
 

    @staticmethod
    def _extract_text(content) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            return "\n".join(t for t in texts if t)
        return ""
 
    def _build_message_history(
        self, messages: list[dict]
    ) -> tuple[list[ModelMessage], str]:
        """Split OpenAI-style messages into (prior history, latest user prompt).
 
        System messages are ignored here.
        """
        turns = [m for m in messages if m.get("role") in ("user", "assistant")]
 
        latest_user = ""
        if turns and turns[-1].get("role") == "user":
            latest_user = self._extract_text(turns[-1].get("content"))
            turns = turns[:-1]
 
        history: list[ModelMessage] = []
        for m in turns:
            text = self._extract_text(m.get("content"))
            if not text:
                continue
            if m["role"] == "user":
                history.append(ModelRequest(parts=[UserPromptPart(content=text)]))
            else:
                history.append(ModelResponse(parts=[TextPart(content=text)]))
 
        return history, latest_user
 

 
    async def pipe(
        self,
        body: dict,
        __oauth_token__: dict | None = None,
        __event_emitter__: Callable[[dict], Awaitable[None]] | None = None,
    ):
        emit = __event_emitter__ or _noop_emit
 
        if not __oauth_token__:
            yield "No OAuth token available. Make sure you are logged in via SSO and that the identity provider is federated with Databricks."
            return
 
        # 1. Authenticate to Databricks as the calling user
        try:
            databricks_token = await self.exchange_token(
                __oauth_token__.get("access_token")
            )
        except httpx.HTTPStatusError as e:
            yield f"Token exchange with Databricks failed: {e.response.status_code} {e.response.text}"
            return
        except Exception as e:
            yield f"Token exchange error: {e}"
            return
 
        client = AISearchClient(
            workspace_url=self.valves.DATABRICKS_WORKSPACE_HOST,
            personal_access_token=databricks_token,
        )
 
        # Open WebUI prefixes the pipe id with the function id: "<function_id>.<endpoint_name>"
        endpoint_name = body.get("model", "").split(".", 1)[-1]
        if endpoint_name not in {
            endpoint["endpoint_name"]
            for endpoint in json.loads(self.valves.AI_SEARCH_ENDPOINTS)
        }:
            yield f"Unknown AI search endpoint: {endpoint_name!r}."
            return
 
        # 2. Build the agent
        try:
            agent = self._build_agent()
        except Exception as e:
            yield f"Could not initialise the RAG agent: {e}"
            return
 
        history, latest_user = self._build_message_history(body.get("messages", []))
        if not latest_user:
            yield "No user question found in the conversation."
            return
 
        deps = SearchDeps(
            client=client,
            endpoint_name=endpoint_name,
            num_results=self.valves.NUM_RESULTS,
            max_iterations=self.valves.MAX_SEARCH_ITERATIONS,
            emit=emit,
        )
 
        await self._emit_status(emit, "Analyzing question…", done=False)
 
        # 3. Run the agent
        try:
            async with agent.run_stream(
                latest_user, message_history=history, deps=deps
            ) as result:
                async for delta in result.stream_text(delta=True):
                    if delta:
                        yield delta
        except Exception as e:
            await self._emit_status(emit, "Search failed", done=True)
            yield f"\n\nThe RAG agent failed: {e}"
            return
 
        for source_data in deps.sources:
            await self._emit_source(emit, source_data)
 
        await self._emit_status(emit, "Done", done=True)