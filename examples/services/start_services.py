# uv run python examples/services/start_services.py --help
# uv run python examples/services/start_services.py list
# uv run python examples/services/start_services.py start core
# uv run python examples/services/start_services.py start vector
# uv run python examples/services/start_services.py start vector --port 8012 --set embedding.default_model=sentence-transformers/all-MiniLM-L6-v2
# Each `start` runs one service in the foreground; run it again in another terminal (different --port) to start more.
# Settings come from config/services/<service>_services.yaml; --host/--port/--set override connection, embedding and template ones.

from __future__ import annotations

import  importlib
import  typer
import  uvicorn
from    enum         import StrEnum, auto
from    pathlib      import Path
from    typing       import Dict, List, Optional, Tuple
from    omegaconf    import OmegaConf
from    omegaconf.errors import OmegaConfBaseException
from    rich.console import Console
from    rich.table   import Table
# package modules
from    velari_core.core import read_root_dir

app = typer.Typer(rich_markup_mode="rich", add_completion=False)


class Service(StrEnum):
    CORE    = auto()
    VECTOR  = auto()


# service -> (module exposing the FastAPI `app`, yaml under config/services/)
_SERVICES: Dict[Service, Tuple[str, str]] = {
    Service.CORE:   ("velari_core.integrations.fastapi.services.core", "core_services.yaml"),
    Service.VECTOR: ("velari_ai.services.svc_embed",                   "vector_services.yaml"),
}


@app.command("list")
def list_services() -> None:
    """List the available services with the host:port each is configured for."""
    root  = Path(read_root_dir())
    table = Table("service", "title", "address")
    table.add_column("config", overflow="fold")
    for service, (_, yaml_name) in _SERVICES.items():
        path = root / "config" / "services" / yaml_name
        cfg  = OmegaConf.load(path)
        table.add_row(
            service,
            str(OmegaConf.select(cfg, "info.title")),
            f"{OmegaConf.select(cfg, 'connection.host')}:{OmegaConf.select(cfg, 'connection.port')}",
            str(path.relative_to(root)),
        )
    Console().print(table)


@app.command()
def start(
    service: Service        = typer.Argument(..., help="Service to start."),
    host:    Optional[str]  = typer.Option(None, help="Override connection.host."),
    port:    Optional[int]  = typer.Option(None, help="Override connection.port."),
    set_:    List[str]      = typer.Option([], "--set", help="Override a connection.*, embedding.* or templates.* setting as key=value."),
) -> None:
    """Start a service in the foreground from its config/services yaml, plus any overrides."""
    # the app, its CORS rules and docs routes are built at import, so overriding those here would have no effect
    if ignored := [item for item in set_ if not item.startswith(("connection.", "embedding.", "templates."))]:
        raise typer.BadParameter(f"--set only supports connection.*, embedding.* and templates.* keys, not {ignored}")
    module = importlib.import_module(_SERVICES[service][0])
    cfg    = module.app.state.settings.cfg
    overrides = [
        *([f"connection.host={host}"] if host else []),
        *([f"connection.port={port}"] if port else []),
        *set_,
    ]
    OmegaConf.set_struct(cfg, True)  # reject keys not already in the yaml, so a typo'd --set fails instead of being ignored
    try:
        cfg.merge_with(OmegaConf.from_dotlist(overrides))
        bind_host, bind_port = str(cfg.connection.host), int(cfg.connection.port)
    except (ValueError, OmegaConfBaseException) as e:
        raise typer.BadParameter(f"invalid override in {overrides}: {e}")
    typer.echo(f"Starting {service} on {bind_host}:{bind_port}")
    uvicorn.run(module.app, host=bind_host, port=bind_port)


if __name__ == "__main__":
    app()
