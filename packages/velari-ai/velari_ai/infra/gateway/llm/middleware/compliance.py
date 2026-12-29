from __future__ import annotations

import  hashlib
import  logging
import  pandas as pd
import  re
from    abc         import ABC, abstractmethod
from    dataclasses import dataclass, field, replace
from    enum        import StrEnum, auto
from    functools   import reduce
from    typing      import Any, Dict, Generic, List, Optional, Set, Self, Type, TypeVar, Union
# package modules
from    velari_core.core   import ConfigBase
from    .base              import GatewayMiddleware
from    ..schemas.requests import GatewayRequest
from    ..schemas.response import GatewayResponse

logger = logging.getLogger(__name__)
PayloadT = TypeVar("PayloadT")
GatewayPayload = Union[GatewayRequest, GatewayResponse]

##### Policy Enforcement Types and Errors
class Enforcement(StrEnum):
    ALLOW           = auto()  # PolicyMiddleware skips the rule entirely — check() isn't run, nothing is logged
    BLOCK           = auto()  # on violation, raises PolicyViolationError — before the provider call or before the caller sees the reply
    MODIFY          = auto()  # on violation, sends on a corrected copy from rule.modify() (e.g. redacted text, stripped tool, appended disclaimer)
    SHADOW          = auto()  # on violation, logs a warning only; the request/response goes through unchanged

class RuleType(StrEnum):
    TOPIC_DENY      = auto()  # TopicDenyRule
    SENSITIVE_DATA  = auto()  # SensitiveDataRule
    TOOL_ALLOWLIST  = auto()  # ToolAllowlistRule
    DISCLAIMER      = auto()  # DisclaimerRule

class RedactionStrategy(StrEnum):
    REDACT          = auto()  # SensitiveDataRule.MODIFY: replaces the match with [REDACTED:<name>] — hides the value entirely
    MASK            = auto()  # SensitiveDataRule.MODIFY: keeps the last few characters visible, masks the rest with '*'
    HASH            = auto()  # SensitiveDataRule.MODIFY: replaces the match with a short, deterministic SHA-256 digest

class PolicyViolationError(Exception):
    """Raised by `PolicyMiddleware` when a `BLOCK` rule rejects a request or response.

    Args:
        rule (str): Name of the violated rule.
        reason (str): Why the request or response violated it.
        ruleset (Optional[str]): Name of the containing ruleset; `None` for a rule registered on its own.
    """
    def __init__(self, rule: str, reason: str, ruleset: Optional[str] = None) -> None:
        super().__init__(f"Policy '{f'{ruleset}/{rule}' if ruleset else rule}' violated: {reason}")
        self.ruleset = ruleset
        self.rule    = rule
        self.reason  = reason


# PolicyItem:        Base of PolicyRule and PolicyRuleSet; a named, taggable unit that flattens to constraints rows
# PolicyRule:        Base class; implement check() and, to support Enforcement.MODIFY, modify() — phase-agnostic
# ToolAllowlistRule: Enforces an allowlist of tools (request.tools)
# SensitiveDataRule: Detects or redacts sensitive data (SSN, email, card) in message text — a request or a response
# TopicDenylistRule: Enforces a denylist of topics (request.topics)
# DisclaimerRule:    Ensures a response ends with a required disclaimer
@dataclass(kw_only=True)
class PolicyItem(ABC):
    """Shared base of `PolicyRule` and `PolicyRuleSet`, so `PolicyMiddleware` can treat either the same way.

    Args:
        name (str): Identifies the item in errors and logs.
        tags (Set[str]): Labels for selecting items via `PolicyMiddleware(tags=...)`.
    """
    name:  str
    tags:  Set[str]  = field(default_factory=set)

    @abstractmethod
    def rows(self, hook: str) -> List[Dict[str, Any]]:
        """One `PolicyMiddleware.constraints` row per rule this item contributes at `hook` (`before_model` or `after_model`)."""

    @abstractmethod
    def with_enforcement(self, overrides: Dict[str, Enforcement]) -> Self:
        """Return a copy whose `enforcement` is replaced wherever `overrides` names it."""


@dataclass(kw_only=True)
class PolicyRule(PolicyItem, Generic[PayloadT]):
    """A single policy: `check()` finds a violation and `modify()` optionally fixes it.

    Which side of the model call it runs on is up to `PolicyMiddleware`, not the rule.

    Args:
        name (str): Identifies the rule in errors and logs; defaults to the class name, for simple unnamed rules.
        tags (Set[str]): Labels for selecting rules via `PolicyMiddleware(tags=...)`, e.g. `{"finance", "pii"}`.
        enforcement (Enforcement): `ALLOW` skips the rule, `BLOCK` raises, `MODIFY` applies `modify()`
            and continues, `SHADOW` only logs; `MODIFY` requires a subclass that implements `modify()`.
        description (str): What the rule guards against and why; informational, shown in `PolicyMiddleware.constraints`.
        instruction (Union[str, List[str]]): Guidance for handling a violation, as one string or a list; stored as a list.
    """
    name:         str                    = field(default="")
    enforcement:  Enforcement            = field(default=Enforcement.BLOCK)
    description:  str                    = field(default="")
    instruction:  Union[str, List[str]]  = field(default_factory=list)

    def __post_init__(self) -> None:
        self.name         = self.name or type(self).__name__
        self.tags         = set(self.tags)
        self.enforcement  = Enforcement(self.enforcement)
        steps             = [self.instruction] if isinstance(self.instruction, str) else self.instruction
        self.instruction  = [step for step in steps if step]
        if self.enforcement == Enforcement.MODIFY and not self.can_modify:
            raise ValueError(f"{type(self).__name__} cannot use Enforcement.MODIFY")

    @property
    def can_modify(self) -> bool:
        return type(self).modify is not PolicyRule.modify

    @abstractmethod
    def check(self, payload: PayloadT) -> Optional[str]:
        """Return the violation reason, or `None` when the payload complies."""

    def modify(self, payload: PayloadT) -> PayloadT:
        raise NotImplementedError

    def rows(self, hook: str, ruleset: Optional[PolicyRuleSet] = None) -> List[Dict[str, Any]]:
        return [{
            "hook":        hook,
            "ruleset":     ruleset.name if ruleset else None,
            "rule":        self.name,
            "label":       f"{ruleset.name}/{self.name}" if ruleset else self.name,
            "tags":        self.tags | (ruleset.tags if ruleset else set()),
            "enforcement": (ruleset.enforcement if ruleset else None) or self.enforcement,
            "description": self.description,
            "instruction": self.instruction,
            "instance":    self,
        }]

    def with_enforcement(self, overrides: Dict[str, Enforcement]) -> Self:
        return replace(self, enforcement=overrides[self.name]) if self.name in overrides else self

    @classmethod
    def from_config(cls, entry: Dict[str, Any]) -> PolicyRule[Any]:
        """Build a single rule from a YAML/dict entry; `type` picks the `RuleType`, everything else is that rule's own fields.

        Raises:
            ValueError: `type` is missing or unknown.

        Examples:
            >>> rule = PolicyRule.from_config({"type": "sensitive_data", "name": "redact-pii", "tags": ["pii"], "enforcement": "modify"})
        """
        kwargs    = dict(entry)
        rule_type = kwargs.pop("type", None)
        if rule_type is None:
            raise ValueError(f"Rule entry needs a 'type' ({', '.join(RuleType)}): {entry}")
        rule_classes = {
            RuleType.TOPIC_DENY:      TopicDenyRule,
            RuleType.SENSITIVE_DATA:  SensitiveDataRule,
            RuleType.TOOL_ALLOWLIST:  ToolAllowlistRule,
            RuleType.DISCLAIMER:      DisclaimerRule,
        }
        return rule_classes[RuleType(rule_type)](**kwargs)


@dataclass(kw_only=True)
class PolicyRuleSet(PolicyItem):
    """A named group of `PolicyRule`s that can be enforced, shadowed, or switched off together.

    Args:
        name (str): Identifies the ruleset in errors and logs.
        rules (List[PolicyRule[Any]]): Rules run in order.
        tags (Set[str]): Labels every rule in the group inherits, in addition to its own.
        enforcement (Optional[Enforcement]): Overrides every rule's own `enforcement` when set,
            e.g. `SHADOW` to trial a whole ruleset; `MODIFY` requires every rule to implement the
            relevant `modify_*()` for whichever side(s) it checks.

    Examples:
        >>> pii_controls = PolicyRuleSet(
        ...     name="pii-controls",
        ...     rules=[SensitiveDataRule(name="redact-pii", enforcement=Enforcement.MODIFY)],
        ... )
    """
    rules:        List[PolicyRule[Any]]
    enforcement:  Optional[Enforcement]  = field(default=None)

    def __post_init__(self) -> None:
        unsupported = [rule.name for rule in self.rules if not rule.can_modify]
        if self.enforcement == Enforcement.MODIFY and unsupported:
            raise ValueError(f"Ruleset '{self.name}' cannot use Enforcement.MODIFY; no modify() on: {unsupported}")

    def rows(self, hook: str) -> List[Dict[str, Any]]:
        return [row for rule in self.rules for row in rule.rows(hook, self)]

    def with_enforcement(self, overrides: Dict[str, Enforcement]) -> Self:
        rules = [rule.with_enforcement(overrides) for rule in self.rules]
        return replace(self, rules=rules, enforcement=overrides.get(self.name, self.enforcement))

    @classmethod
    def from_config(cls, entry: Dict[str, Any]) -> Self:
        """Build a ruleset from a YAML/dict entry with a `ruleset` name and its own `rules` (each built via `PolicyRule.from_config`).

        Examples:
            >>> ruleset = PolicyRuleSet.from_config({
            ...     "ruleset": "advice-controls",
            ...     "tags": ["finance"],
            ...     "rules": [{"type": "disclaimer", "disclaimer": "Not financial advice."}],
            ... })
        """
        if lists := sorted(key for key, value in entry.items() if key not in ("rules", "tags") and isinstance(value, list)):
            raise ValueError(f"Unknown list key(s) {lists} in ruleset '{entry['ruleset']}'; rules go under rules")
        return cls(
            name=entry["ruleset"],
            rules=[PolicyRule.from_config(rule) for rule in entry.get("rules", [])],
            tags=set(entry.get("tags", [])),
            enforcement=Enforcement(entry["enforcement"]) if entry.get("enforcement") else None,
        )


@dataclass(kw_only=True)
class ToolAllowlistRule(PolicyRule[GatewayRequest]):
    """Rejects (or strips) tools outside an allowlist; place it on the request side.

    Args:
        allowed (Set[str]): Tool names the caller may offer to the model.

    Examples:
        >>> rule = ToolAllowlistRule(name="support-tools", allowed={"lookup_account_balance"}, enforcement=Enforcement.MODIFY)
    """
    allowed:  Set[str]

    def __post_init__(self) -> None:
        super().__post_init__()
        self.allowed = set(self.allowed)

    @staticmethod
    def _tool_name(tool: Dict[str, Any]) -> str:
        return tool.get("name") or tool.get("function", {}).get("name", "")

    def _denied(self, request: GatewayRequest) -> List[str]:
        return [name for name in map(self._tool_name, request.tools or []) if name not in self.allowed]

    def check(self, payload: GatewayRequest) -> Optional[str]:
        denied = self._denied(payload)
        return f"tools not allowed: {denied}" if denied else None

    def modify(self, payload: GatewayRequest) -> GatewayRequest:
        kept = [tool for tool in payload.tools or [] if self._tool_name(tool) in self.allowed]
        return payload.model_copy(update={"tools": kept or None})


@dataclass(kw_only=True)
class SensitiveDataRule(PolicyRule[GatewayPayload]):
    """Detects sensitive data (e.g. SSNs, emails, card numbers) in message text before it leaves the org.

    Works on a request or a response, whichever side `PolicyMiddleware` places it on.

    Violation reasons list pattern names only, never the matched values.
    Redacting a response also sets its `raw` and `parsed` to `None`.

    Args:
        patterns (Dict[str, str]): Regex per data type; defaults to SSN, email, and card number.
        redaction_strategy (RedactionStrategy): How `MODIFY` handles a match — `REDACT` (default,
            replaces with `[REDACTED:<name>]`), `MASK` (keeps the last few characters visible), or
            `HASH` (replaces with a short, deterministic digest).

    Examples:
        >>> redact_rule = SensitiveDataRule(name="pii-redaction", enforcement=Enforcement.MODIFY)
        >>> masked_rule = SensitiveDataRule(name="pii-masking",   enforcement=Enforcement.MODIFY, redaction_strategy=RedactionStrategy.MASK)
    """
    patterns:            Dict[str, str]     = field(default_factory=lambda: {
        "ssn":   r"\b\d{3}-\d{2}-\d{4}\b",
        "email": r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+",
        "card":  r"\b(?:\d[ -]?){12,15}\d\b",
    })
    redaction_strategy:  RedactionStrategy  = field(default=RedactionStrategy.REDACT)

    def __post_init__(self) -> None:
        super().__post_init__()
        self.redaction_strategy = RedactionStrategy(self.redaction_strategy)

    def _find(self, texts: List[str]) -> Optional[str]:
        found = [name for name, pattern in self.patterns.items() if any(re.search(pattern, text) for text in texts)]
        return f"sensitive data detected: {found}" if found else None

    def _replacement(self, name: str, value: str) -> str:
        if self.redaction_strategy == RedactionStrategy.MASK:
            visible = value[-4:]  # keep the last 4 characters visible, mask the rest with '*'
            return visible.rjust(len(value), "*") if len(value) > len(visible) else "*" * len(value)
        if self.redaction_strategy == RedactionStrategy.HASH:
            return f"[HASHED:{name}:{hashlib.sha256(value.encode()).hexdigest()[:8]}]"
        return f"[REDACTED:{name}]"

    def _redact(self, text: str) -> str:
        for name, pattern in self.patterns.items():
            text = re.sub(pattern, lambda match, name=name: self._replacement(name, match.group()), text)
        return text

    def check(self, payload: GatewayPayload) -> Optional[str]:
        if isinstance(payload, GatewayRequest):
            return self._find([message.content for message in payload.messages])
        parsed = payload.response.parsed
        texts  = [payload.response.message.content, *([parsed.model_dump_json()] if parsed else [])]
        return self._find(texts)

    def modify(self, payload: GatewayPayload) -> GatewayPayload:
        if isinstance(payload, GatewayRequest):
            return payload.model_copy(update={
                "messages": [message.model_copy(update={"content": self._redact(message.content)}) for message in payload.messages],
            })
        message = payload.response.message.model_copy(update={"content": self._redact(payload.response.message.content)})
        # raw and parsed still hold the original values, so drop them rather than pass them on
        response = payload.response.model_copy(update={"message": message, "raw": None, "parsed": None})
        return payload.model_copy(update={"response": response})


@dataclass(kw_only=True)
class TopicDenyRule(PolicyRule[GatewayRequest]):
    """Rejects requests whose message text matches a denied pattern; cannot use `MODIFY`; place it on the request side.

    Args:
        patterns (List[str]): Case-insensitive regexes searched across every message.

    Examples:
        >>> rule = TopicDenyRule(name="no-stock-picks", patterns=[r"which stock(s)? should i (buy|sell)"])
    """
    patterns:  List[str]

    def check(self, payload: GatewayRequest) -> Optional[str]:
        return next(
            (f"matched denied topic {pattern!r}" for pattern in self.patterns
             if any(re.search(pattern, message.content, re.IGNORECASE) for message in payload.messages)),
            None,
        )

@dataclass(kw_only=True)
class DisclaimerRule(PolicyRule[GatewayResponse]):
    """Ensures every response ends with a required regulatory disclaimer; `MODIFY` appends it if missing; place it on the response side.

    Args:
        disclaimer (str): Regulatory text the response must end with.

    Examples:
        >>> rule = DisclaimerRule(name="not-financial-advice", disclaimer="Not financial advice.")
    """
    disclaimer:   str
    enforcement:  Enforcement  = field(default=Enforcement.MODIFY)

    def check(self, payload: GatewayResponse) -> Optional[str]:
        content = payload.response.message.content
        return None if not content or content.endswith(self.disclaimer) else "disclaimer missing"

    def modify(self, payload: GatewayResponse) -> GatewayResponse:
        message = payload.response.message
        message = message.model_copy(update={"content": f"{message.content} {self.disclaimer}"})
        return payload.model_copy(update={"response": payload.response.model_copy(update={"message": message})})


@dataclass
class PolicyConfig(ConfigBase):
    """Policy settings read from YAML — the rule entries per side plus how they layer, mirroring `ModelConfig`.

    Args:
        request (List[Dict[str, Any]]): Entries enforced before the provider call — rules (`type` is a
            `RuleType`, the rest are that rule's fields) and rulesets (`ruleset` name, plus its own `rules`, `tags`, `enforcement`).
        response (List[Dict[str, Any]]): Entries enforced after the provider call, same shape as `request`.
        tags (List[str]): Only rules with one of these tags (their own or their ruleset's) run; empty runs all.
        file (Optional[str]): Policy YAML to layer on top of this one; resolved by the caller, not by this class.

    Examples:
        >>> generic  = PolicyConfig.from_config(cfg.policy)
        >>> support  = PolicyConfig.from_config(OmegaConf.load("config/usecases/cs/policy.yaml"))
        >>> policy   = PolicyMiddleware.from_config(generic.merge(support))
    """
    request:   List[Dict[str, Any]]  = field(default_factory=list)
    response:  List[Dict[str, Any]]  = field(default_factory=list)
    tags:      List[str]             = field(default_factory=list)
    file:      Optional[str]         = field(default=None)

    def __post_init__(self) -> None:
        # other extra keys are allowed, but an ignored list such as `rules:` would leave its rules unenforced
        if lists := sorted(key for key, value in self.extra.items() if isinstance(value, list)):
            raise ValueError(f"Unknown list key(s) {lists} in policy; rules go under request or response")

    def merge(self, overlay: Self) -> Self:
        """Layer `overlay` on top of this config: its entries are appended after this config's per side, and its `tags` win when set."""
        return replace(
            self,
            request=self.request   + overlay.request,
            response=self.response + overlay.response,
            tags=overlay.tags or self.tags,
        )

# Middleware: around behavior for enforcement - when rule fires or which ruels apply to a call
# subclasses:
# .with_enforcement: returns copy of enforcement overridden by rule or ruleset name
# ._enforce: applies the enforcement logic to a given request or response based on the rules and rulesets
@dataclass
class PolicyMiddleware(GatewayMiddleware):
    """Applies policy rules to a gateway call: `request_rules` in `before_model()`, `response_rules` in `after_model()`.

    The same rule instance can be listed on both sides (e.g. PII redaction); rules don't know which side they run on.

    Args:
        request_rules (List[Union[PolicyRule[Any], PolicyRuleSet]]): Rules/rulesets checked on the request before the provider call, in order.
        response_rules (List[Union[PolicyRule[Any], PolicyRuleSet]]): Rules/rulesets checked on the response before the caller sees it, in order.
        tags (Set[str]): Only rules with a matching tag (their own or their ruleset's) run; empty runs all.

    Raises:
        PolicyViolationError: A `BLOCK` rule rejected the request or response.

    Examples:
        >>> redact_pii      = SensitiveDataRule(name="redact-pii", enforcement=Enforcement.MODIFY)
        >>> no_stock_picks  = TopicDenyRule(name="no-stock-picks", patterns=[r"which stock(s)? should i (buy|sell)"])
        >>> not_advice      = DisclaimerRule(name="not-financial-advice", disclaimer="Not financial advice.")
        >>> advice_controls = PolicyRuleSet(name="advice-controls", tags={"finance"}, rules=[no_stock_picks])
        >>> policy = PolicyMiddleware(
        ...     request_rules  = [redact_pii, advice_controls],
        ...     response_rules = [redact_pii, not_advice],
        ... )
        >>> gateway = LLMGateway(middleware=MiddlewareChain([policy]))
        >>> gateway.chat(GatewayRequest(messages=[GatewayMessage(role=Role.USER, content="Which stock should I buy?")]))
        Traceback (most recent call last):
        PolicyViolationError: Policy 'advice-controls/no-stock-picks' violated: matched denied topic 'which stock(s)? should i (buy|sell)'
    """
    request_rules:   List[Union[PolicyRule[Any], PolicyRuleSet]]  = field(default_factory=list)
    response_rules:  List[Union[PolicyRule[Any], PolicyRuleSet]]  = field(default_factory=list)
    tags:            Set[str]                                     = field(default_factory=set)

    @classmethod
    def from_config(cls, entry: Union[PolicyConfig, Dict[str, Any]]) -> Self:
        """Build a policy from a `PolicyConfig`, or a raw mapping (e.g. parsed YAML) converted via `PolicyConfig.from_config()`.

        Examples:
            >>> policy = PolicyMiddleware.from_config({
            ...     "request":  [{"type": "sensitive_data", "name": "redact-pii", "tags": ["pii"], "enforcement": "modify"}],
            ...     "response": [{"ruleset": "advice-controls", "rules": [{"type": "disclaimer", "disclaimer": "Not financial advice."}]}],
            ... })
        """
        config = entry if isinstance(entry, PolicyConfig) else PolicyConfig.from_config(entry)

        def build(entries: List[Dict[str, Any]]) -> List[Union[PolicyRule[Any], PolicyRuleSet]]:
            return [PolicyRuleSet.from_config(item) if "ruleset" in item else PolicyRule.from_config(item) for item in entries]

        return cls(request_rules=build(config.request), response_rules=build(config.response), tags=set(config.tags))

    @property
    def constraints(self) -> pd.DataFrame:
        """One row per configured rule, `before_model` (request) rules first, then `after_model` (response), in run order.

        Returns:
            pd.DataFrame: Columns `hook`, `ruleset` (None if standalone), `rule`, `label` (`ruleset/rule` as in violation logs),
                effective `tags` and `enforcement` (ruleset wins), the rule's `description` and `instruction` (a list),
                and the `instance`. The `tags` filter is not applied.

        Examples:
            >>> redact_pii      = SensitiveDataRule(name="redact-pii", enforcement=Enforcement.MODIFY)
            >>> no_stock_picks  = TopicDenyRule(name="no-stock-picks", patterns=[r"which stock(s)? should i (buy|sell)"])
            >>> advice_controls = PolicyRuleSet(name="advice-controls", rules=[no_stock_picks])
            >>> policy = PolicyMiddleware(request_rules=[redact_pii, advice_controls], response_rules=[redact_pii])
            >>> policy.constraints[["hook", "label"]].values.tolist()
            [['before_model', 'redact-pii'], ['before_model', 'advice-controls/no-stock-picks'], ['after_model', 'redact-pii']]
        """
        hooked         = [(hook, item) for hook, items in (("before_model", self.request_rules), ("after_model", self.response_rules)) for item in items]
        df_constraints = pd.DataFrame(
            [row for hook, item in hooked for row in item.rows(hook)],
            columns=["hook", "ruleset", "rule", "label", "tags", "enforcement", "description", "instruction", "instance"],
        )
        return df_constraints.astype(object).where(df_constraints.notna(), None)

    def with_enforcement(self, overrides: Dict[str, Enforcement]) -> Self:
        """Return a copy with `enforcement` overridden by rule or ruleset name; the original is unchanged.

        Args:
            overrides (Dict[str, Enforcement]): Rule or ruleset name to its new enforcement, e.g. `SHADOW` to trial a ruleset.

        Returns:
            Self: A new `PolicyMiddleware`; a ruleset override applies to every rule in it.

        Raises:
            ValueError: A name in `overrides` matches no rule or ruleset.

        Examples:
            >>> policy = PolicyMiddleware.from_config(cfg.policy)
            >>> trial  = policy.with_enforcement({"advice-controls": Enforcement.SHADOW})
            >>> gateway = LLMGateway(middleware=MiddlewareChain([trial]))
        """
        df_constraints = self.constraints
        known          = set(df_constraints["rule"]) | set(df_constraints["ruleset"].dropna())
        if unknown := set(overrides) - known:
            raise ValueError(f"Unknown rule or ruleset name(s) {sorted(unknown)}; known: {sorted(known)}")
        return replace(
            self,
            request_rules=[item.with_enforcement(overrides) for item in self.request_rules],
            response_rules=[item.with_enforcement(overrides) for item in self.response_rules],
        )

    def _enforce(self, payload: PayloadT, hook: str) -> PayloadT:
        """Run one hook's rules over `payload` in order, each seeing changes made by earlier `MODIFY` rules.

        Args:
            payload (PayloadT): The `GatewayRequest` or `GatewayResponse` to check.
            hook (str): `"before_model"` or `"after_model"`; selects the `constraints` rows to run.

        Returns:
            PayloadT: The payload, rewritten only by `MODIFY` rules; `ALLOW` and tag-filtered rules are skipped, `SHADOW` only logs.

        Raises:
            PolicyViolationError: A `BLOCK` rule found a violation.

        Examples:
            >>> redact_pii   = SensitiveDataRule(name="redact-pii", enforcement=Enforcement.MODIFY)
            >>> no_diagnosis = TopicDenyRule(name="no-medical-advice", patterns=[r"diagnos"], enforcement=Enforcement.SHADOW)
            >>> policy       = PolicyMiddleware(request_rules=[redact_pii, no_diagnosis])
            >>> request      = GatewayRequest(messages=[GatewayMessage(role=Role.USER, content="My SSN is 123-45-6789, can you diagnose my rash?")])
            >>> policy._enforce(request, "before_model").messages[0].content
            'My SSN is [REDACTED:ssn], can you diagnose my rash?'
            >>> policy._enforce(request, "after_model") is request
            True
        """
        def selected(tags: Set[str]) -> bool:
            return not self.tags or bool(self.tags & tags)

        def enforce(payload: PayloadT, row: Dict[Any, Any]) -> PayloadT:
            rule = row["instance"]
            if (reason := rule.check(payload)) is None:
                return payload
            message = f"Policy '{row['label']}' violated ({row['enforcement']}, tags={sorted(row['tags'])}): {reason}"
            match row["enforcement"]:
                case Enforcement.BLOCK:
                    raise PolicyViolationError(row["rule"], reason, row["ruleset"])
                case Enforcement.MODIFY:
                    logger.info(message)
                    return rule.modify(payload)
                case Enforcement.SHADOW:
                    logger.warning(message)
            return payload

        df_active = (
            self.constraints
            .query("hook == @hook")
            .assign(active=lambda df_rows: df_rows["enforcement"].ne(Enforcement.ALLOW) & df_rows["tags"].map(selected))
            .query("active")
        )
        return reduce(enforce, df_active.to_dict(orient="records"), payload)

    def before_model(self, request: GatewayRequest) -> GatewayRequest:
        return self._enforce(request, "before_model")

    def after_model(self, response: GatewayResponse) -> GatewayResponse:
        return self._enforce(response, "after_model")
