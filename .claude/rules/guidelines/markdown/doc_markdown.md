# Markdown Guides
Preferences for Markdown documents in this project: docs, specs, templates and READMEs. AI agents and contributors should follow these.

## Spacing
- No blank line after a heading or after a `---` divider.
- Exactly one blank line between sections; never two in a row.
- Keep the blank line before a `---`: without it, the line above renders as a heading.
- Leave code blocks as they are.

```markdown
<!-- correct -->
## Outcome
What will be true.

## Problem
What is true today.

<!-- wrong: blank line after each heading -->
## Outcome

What will be true.
```

## Sources
- Put sources in their own `## Sources` section at the end of the document.
- One bullet per source: publisher if known, a linked title, then what was taken from it.
- Never a single run-on `Sources:` line.

```markdown
<!-- correct -->
## Sources
- Anthropic, [How Claude remembers your project](https://code.claude.com/docs/en/memory): memory types, index limit.
- [STALE](https://arxiv.org/pdf/2605.06527): resolve outdated facts when writing.

<!-- wrong -->
Sources: Anthropic, [memory docs](https://code.claude.com/docs/en/memory); [STALE](https://arxiv.org/pdf/2605.06527).
```

## Tables
- When a cell holds several values (dependencies, integrations), list them as items: `<ul><li>...</li></ul>`.
- In a glossary, put the `Examples` column before `Description`, and split unrelated terms into separate tables.

## Feature Documentation
- Location: `docs/packages/{package}/features/{group}/{feature}/`; omit `{group}` when a package has no grouping.
- `README.md` describes the feature and its modules; `plan.md` holds the work; `architecture.md` shows components, relationships and user flow.
- In a README, a Glossary Terms section comes before Modules.
- Describe what is merged as built and label everything else as planned.

## Concision
- Say each thing once; link to it from elsewhere.
- Keep templates short: mark optional sections so they can be deleted.
