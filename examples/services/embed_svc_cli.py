# uv run python examples/services/embed_svc_cli.py --help
# uv run python examples/services/embed_svc_cli.py embed "How do I reset my billing password?" "Update payment method"
# uv run python examples/services/embed_svc_cli.py embed "Q3 churn-analysis findings" --model sentence-transformers/all-MiniLM-L6-v2
# uv run python examples/services/embed_svc_cli.py tokenize "Export the Q3 churn analysis report to CSV" "Customer cannot reset billing portal password"
# uv run python examples/services/embed_svc_cli.py models
# uv run python examples/services/embed_svc_cli.py --url http://localhost:8012 models
# Requires the embedding service running, e.g.: uv run python examples/services/start_services.py start vector
# A model other than the service's default is loaded on its first request, so that call can be slow.

from __future__ import annotations

import  httpx
import  typer
from    typing           import List, Optional
from    rich.console     import Console
from    rich.pretty      import pprint
from    rich.table       import Table
# package modules
from    velari_ai.services.client import EmbeddingServiceClient

app = typer.Typer(rich_markup_mode="rich", add_completion=False)


@app.callback()
def main(
    ctx:     typer.Context,
    url:     str    = typer.Option("http://localhost:8002", help="Embedding service root URL."),
    timeout: float  = typer.Option(60.0, help="Per-request timeout in seconds."),
) -> None:
    """Call the embedding service started by start_services.py."""
    ctx.obj = EmbeddingServiceClient(url, timeout=timeout)


def _fail(e: httpx.HTTPError) -> typer.Exit:
    """Print the service's error message (or the transport error) to stderr and return an exit code 1."""
    if isinstance(e, httpx.HTTPStatusError):
        typer.echo(f"service error {e.response.status_code}: {e.response.json().get('message', e.response.text)}", err=True)
    else:
        typer.echo(f"request failed: {e}", err=True)
    return typer.Exit(1)


@app.command()
def embed(
    ctx:   typer.Context,
    texts: List[str]       = typer.Argument(..., help="Texts to embed."),
    model: Optional[str]   = typer.Option(None, help="Hub id or local path; omit for the service's default model."),
) -> None:
    """Embed texts through the service and show one row per text, plus latency and token usage."""
    try:
        result = ctx.obj.embed(texts, model=model)
    except httpx.HTTPError as e:
        raise _fail(e)
    table = Table("#", "text", "dims", "first values")
    for i, (text, vector) in enumerate(zip(texts, result.result.embeddings)):
        table.add_row(str(i), text, str(len(vector)), ", ".join(f"{v:.4f}" for v in vector[:4]) + ", ...")
    console = Console()
    console.print(table)
    console.print(f"latency {result.metrics.perf.latency_sec}s, {result.metrics.usage.total_tokens} tokens")


@app.command()
def tokenize(
    ctx:   typer.Context,
    texts: List[str]       = typer.Argument(..., help="Texts to count tokens for."),
    model: Optional[str]   = typer.Option(None, help="Hub id or local path; omit for the service's default model."),
) -> None:
    """Show each text's token count and whether it exceeds the model's max sequence length (truncation)."""
    try:
        report = ctx.obj.tokenize(texts, model=model)
    except httpx.HTTPError as e:
        raise _fail(e)
    table = Table("#", "text", "tokens", "truncated")
    for i, (text, count) in enumerate(zip(texts, report.counts)):
        table.add_row(str(i), text[:60], str(count.n_tokens), "yes" if count.truncated else "no")
    console = Console()
    console.print(table)
    console.print(f"{report.model}: max_seq_length {report.max_seq_length}")


@app.command()
def models(ctx: typer.Context) -> None:
    """Show the service's default model and the models currently loaded in memory."""
    try:
        pprint(ctx.obj.get("/models").json())
    except httpx.HTTPError as e:
        raise _fail(e)


if __name__ == "__main__":
    app()
