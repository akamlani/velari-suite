# Intent Spec Template
The first step of a change, before any planning: what must be true when it is done, what must not break, and how anyone can tell. Works for any repository, language or agent harness.

## Rules until approved
- Reading, read-only checks and questions are fine; edit nothing but this file.
- No design, architecture, file lists, task breakdowns, estimates or code.
- Write what is already known; don't investigate just to lengthen it. Record gaps as Assumptions or Open Questions.
- A solution the requester insists on goes under Constraints, with its reason.
- A human approves. An agent may draft and question, not approve.
- If the intent changes later, stop and get it approved again.

**Use:** save one copy per change (e.g. `docs/intent/YYYY-MM-DD-slug.md`) and keep it to a page; split bigger work. Replace every `<placeholder>` and delete unused optional sections. No secrets or personal data.

**Small change** (the diff fits in one sentence): keep only Metadata, Outcome, Must Not Break, Done When and Approval.

---
## Metadata
| Field | Value |
|---|---|
| Date | `<YYYY-MM-DD>` |
| Owner (accountable) | `<who answers for the result>` |
| Type | `<feature / fix / refactor / migration / docs / investigation / new project>` |
| Cost of a mistake | `<low / medium / high: what would go wrong>` |
| Links | `<issue, thread, policy>` |

## Outcome
`<what will be true, and for whom, that is not true today; no solution named>`

## Problem
`<current behavior or gap, its evidence, who it affects and why it matters now>`

## Must Not Break
- `<behavior, interface, data or guarantee that stays as it is, or None>`

## Done When
Each item is observable by someone other than the author. Include cases that must be rejected and how Must Not Break is confirmed.

| ID | Given / when | Expected result | Checked by (and on what data) |
|---|---|---|---|
| D1 | `<situation and action>` | `<result>` | `<what a person runs or looks at>` |

## Out of Scope (optional)
- `<excluded or deferred item>`

## Constraints (optional)
- `<required technology, compatibility, security, privacy, cost or deadline, and why>`

## Known Pointers (optional)
- `<file, failing test, reproduction command or governing document>`

## Assumptions (optional)
- `<taken as true without proof>`

## Open Questions
Ask one decision at a time. For a new project, cover users and roles, first-version scope, deferrals, scale, and money or personal data.

| Question | Blocking? | Answer |
|---|---|---|
| `<question>` | `<yes / no>` | `<answer or open>` |

## Approval
Planning starts only after this is signed.

- [ ] Every Done When item can be checked
- [ ] No blocking question is open
- **Approved by:** `<name, date>`

---
## Sources
- Towards AI, [Claude Code Playbook](https://www.linkedin.com/pulse/we-trained-10000-ai-engineers-heres-our-ujayc/): the brief (outcome, what must not break, how it is tested), checkable done criteria, new-project questions, human accountability.
