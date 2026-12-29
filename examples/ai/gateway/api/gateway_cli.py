# uv run --extra gateway python examples/ai/gateway/api/gateway_cli.py --help
# uv run --extra gateway python examples/ai/gateway/api/gateway_cli.py embed "retrieval-augmented generation" "vector similarity search"
# uv run --extra gateway python examples/ai/gateway/api/gateway_cli.py chat "What is retrieval-augmented generation?"
# uv run --extra gateway python examples/ai/gateway/api/gateway_cli.py chat_policy "My SSN is 123-45-6789, summarize my account options."
# uv run --extra gateway python examples/ai/gateway/api/gateway_cli.py chat_policy "Can you guarantee a refund?" --usecase cs
# uv run --extra gateway python examples/ai/gateway/api/gateway_cli.py chat_policy "Any sources?" --policy-file config/usecases/research/policy.yaml
# chat_policy policy = gateway.yaml `policy:` (generic), then layered in order by policy.file, --usecase, --policy-file.
# Rule/ruleset `tags` and `enforcement` (block|modify|shadow|allow) are set in the policy files, not on the command line.
# Provider/model for all commands come from examples/_conf/gateway/gateway.yaml, not the CLI.
# chat and chat_policy require OPENAI_API_KEY to be set in the environment.

from __future__ import annotations

import  logging
import  os
import  typer
from    pathlib             import Path
from    typing              import List, Optional
from    omegaconf           import DictConfig, OmegaConf
from    rich.pretty         import pprint
from    transformers.utils  import logging as hf_logging
# package modules
from    velari_core.core.io.partition.hydra           import read_hydra_compose
from    velari_core.core                              import read_root_dir
from    velari_core.core.experiment                   import Experiment
from    velari_ai.ai.types                            import ModelConfig
from    velari_ai.infra.gateway.llm.gateway           import LLMGateway
from    velari_ai.infra.gateway.llm.middleware.base   import MiddlewareChain
from    velari_ai.infra.gateway.llm.middleware        import compliance
from    velari_ai.infra.gateway.llm.schemas.types     import GatewayMessage, Role
from    velari_ai.infra.gateway.llm.schemas.requests  import GatewayRequest
from    velari_ai.infra.gateway.llm.schemas.response  import GatewayEmbeddingResponse, GatewayResponse

logger  = logging.getLogger(__name__)
app     = typer.Typer(rich_markup_mode="rich", add_completion=False)


def _silence_local_model_logging() -> None:
    """Suppress huggingface/sentence-transformers logs, the HTTP request lines, and progress bars."""
    os.environ.update({"HF_HUB_DISABLE_PROGRESS_BARS": "1", "TQDM_DISABLE": "1"})
    hf_logging.disable_progress_bar()
    for name in ("httpx", "huggingface_hub", "sentence_transformers", "transformers"):
        logging.getLogger(name).setLevel(logging.ERROR)


def _read_gateway_config() -> DictConfig:
    """Load examples/_conf/gateway/gateway.yaml via Hydra."""
    config_dir = str(Path(read_root_dir()) / "examples" / "_conf" / "gateway")
    cfg, _     = read_hydra_compose(config_dir, "gateway.yaml")
    return cfg


def _read_policy(cfg: DictConfig, usecase: Optional[str], policy_file: Optional[Path]) -> compliance.PolicyConfig:
    """gateway.yaml's generic `policy:` with each policy file layered on top, in order: `policy.file`, `--usecase`, `--policy-file`."""
    root   = Path(read_root_dir())
    policy = compliance.PolicyConfig.from_section(cfg.policy)
    for path in filter(None, [policy.file and root / policy.file, usecase and root / "config" / "usecases" / usecase / "policy.yaml", policy_file]):
        policy = policy.merge(compliance.PolicyConfig.from_section(OmegaConf.load(path)))
    return policy


@app.command()
def embed(texts: List[str] = typer.Argument(..., help="Texts to embed.")) -> None:
    """Embed texts through the gateway's stf provider, configured via Hydra."""
    cfg          = _read_gateway_config()
    model_config = ModelConfig.from_section(cfg.embedding)
    gateway      = LLMGateway()
    result: GatewayEmbeddingResponse = gateway.embed(texts, model_config=model_config)
    pprint(result.model_dump(), max_length=3)  # max_length truncates each 768-float vector


@app.command()
def chat(message: str = typer.Argument(..., help="User message to send to the model.")) -> None:
    """Send a synchronous chat message through the gateway's OpenAI provider, configured via Hydra."""
    cfg          = _read_gateway_config()
    experiment   = Experiment(root_path=read_root_dir())
    model_config = ModelConfig.from_section(cfg.chat, parameters={"seed": experiment.seed})
    gateway      = LLMGateway()
    request      = GatewayRequest(messages=[GatewayMessage(role=Role.USER, content=message)], parameters=model_config.parameters)
    result: GatewayResponse = gateway.chat(request, model_config=model_config)
    pprint(result.model_dump(exclude={"response": {"raw"}}))  # raw is the verbose SDK payload


@app.command(name="chat_policy")
def chat_policy(
    message:      str                  = typer.Argument(..., help="User message to send to the model."),
    usecase:      Optional[str]        = typer.Option(None, "--usecase", "-u", help="Layer config/usecases/<usecase>/policy.yaml, e.g. cs, research."),
    policy_file:  Optional[Path]       = typer.Option(None, "--policy-file", "-p", help="Layer this policy YAML on top, after --usecase."),
) -> None:
    """Send a chat message through a `PolicyMiddleware` built from gateway.yaml and use-case policy files."""
    logging.getLogger(compliance.__name__).setLevel(logging.INFO)
    cfg          = _read_gateway_config()
    experiment   = Experiment(root_path=read_root_dir())
    model_config = ModelConfig.from_section(cfg.chat, parameters={"seed": experiment.seed})
    try:
        policy = compliance.PolicyMiddleware.from_config(_read_policy(cfg, usecase, policy_file))
    except (FileNotFoundError, TypeError, ValueError) as exc:
        raise typer.BadParameter(str(exc))
    typer.echo(f"Policy: tags={sorted(policy.tags)} rules={policy.constraints["label"].tolist()}")
    gateway      = LLMGateway(middleware=MiddlewareChain([policy]))
    request      = GatewayRequest(messages=[GatewayMessage(role=Role.USER, content=message)], parameters=model_config.parameters)
    try:
        result: GatewayResponse = gateway.chat(request, model_config=model_config)
        typer.echo(result.response.message.content)
    except compliance.PolicyViolationError as exc:
        typer.echo(f"Blocked: {exc}", err=True)
        raise typer.Exit(code=1)


if __name__ == "__main__":
    _silence_local_model_logging()
    app()
