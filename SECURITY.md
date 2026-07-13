# Security Policy

## Supported versions

The project is pre-1.0. Security fixes are applied to the `main` branch and the latest published
release only.

## Reporting a vulnerability

Please report suspected vulnerabilities privately using GitHub's
[private vulnerability reporting](https://github.com/jman4162/llm-token-router/security/advisories/new)
rather than opening a public issue. Include a description, reproduction steps, and the affected
version or commit. You can expect an acknowledgment within a few business days.

## Scope notes

This project makes routing decisions and, through optional adapters, forwards requests to model
providers. When integrating it, treat model outputs as untrusted, enforce tool authorization
outside the language model, and apply your own data-classification and redaction policy before
logging prompts or responses (see `SPEC.md` §27–§28).
