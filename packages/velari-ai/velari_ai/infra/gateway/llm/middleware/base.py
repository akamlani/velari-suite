from    dataclasses import dataclass, field
from    typing      import List
# package modules
from    ..schemas.requests import GatewayRequest
from    ..schemas.response import GatewayResponse


class GatewayMiddleware(object):
    """Base class for cross-cutting gateway behavior — retry, rate-limit, cache, tracing.

    Subclass it and override `before_model()` (runs before the provider call) and/or `after_model()`
    (runs after it); each defaults to a pass-through. `PolicyMiddleware` and `LoggingMiddleware` are
    the concrete subclasses so far; `MiddlewareChain` runs whatever is registered.

    Examples:
        >>> gateway = LLMGateway(middleware=MiddlewareChain([PolicyMiddleware(response_rules=[DisclaimerRule(disclaimer="Not financial advice.")])]))
        >>> result = gateway.chat(
        ...     GatewayRequest(messages=[GatewayMessage(role=Role.USER, content="Should I buy this stock?")]),
        ...     model_config=ModelConfig(model="openai:gpt-4o-mini"),
        ... )
    """
    def before_model(self, request: GatewayRequest) -> GatewayRequest:
        return request

    def after_model(self, response: GatewayResponse) -> GatewayResponse:
        return response


@dataclass
class MiddlewareChain(object):
    """Runs an ordered list of `GatewayMiddleware` around a `ProviderAdapter` call.

    Examples:
        >>> chain    = MiddlewareChain([PolicyMiddleware(response_rules=[DisclaimerRule(disclaimer="Not financial advice.")])])
        >>> request  = chain.run_before(request)
        >>> response = adapter.chat(request)
        >>> response = chain.run_after(response)
    """
    middleware: List[GatewayMiddleware] = field(default_factory=list)

    def run_before(self, request: GatewayRequest) -> GatewayRequest:
        for mw in self.middleware:
            request = mw.before_model(request)
        return request

    def run_after(self, response: GatewayResponse) -> GatewayResponse:
        for mw in self.middleware:
            response = mw.after_model(response)
        return response
