#!/usr/bin/env python3
"""Phase 0 data-feasibility gate (PROJECT_PLAN.md sections 7 and 21).

Probes every source registered in configs/data_sources.yaml - HTTP
reachability plus credential presence and, where possible, a tiny
credentialed request - and writes an explicit report to
reports/data_feasibility.md.

Honesty contract (project engineering rules): this script never fabricates
results. Every probe outcome is recorded exactly as observed (HTTP status,
exception text, or "skipped - credential not set"). It downloads no datasets:
probes read at most a few kilobytes.

Run manually from the repo root (network access required - never run in
tests or CI):

    python scripts/data_feasibility_check.py
"""

from __future__ import annotations

import datetime as dt
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, quote_plus

import requests
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))  # allow running without an editable install

from src.utils.logging import get_logger, setup_logging  # noqa: E402
from src.utils.validation import require, require_file_exists  # noqa: E402

try:  # pick up credentials from a local .env (gitignored) if python-dotenv exists
    from dotenv import load_dotenv

    load_dotenv(REPO_ROOT / ".env")
except ImportError:
    pass

CONFIG_PATH = REPO_ROOT / "configs" / "data_sources.yaml"
REPORT_PATH = REPO_ROOT / "reports" / "data_feasibility.md"
TIMEOUT = (5, 20)  # (connect, read) seconds
MAX_BODY_BYTES = 4096  # never download datasets; read at most one small chunk
# A browser-like UA: several official sites answer 403 to the default
# python-requests UA, which would misreport a working source as unreachable.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    )
}

log = get_logger("scripts.data_feasibility_check")


@dataclass
class Check:
    """Outcome of one probe. ok is None when the probe was skipped."""

    name: str
    target: str
    outcome: str
    ok: bool | None


@dataclass
class SourceReport:
    name: str
    config: dict[str, Any]
    url_checks: list[Check] = field(default_factory=list)
    cred_checks: list[Check] = field(default_factory=list)
    env_state: dict[str, bool] = field(default_factory=dict)
    providers: list[SourceReport] = field(default_factory=list)
    verdict: str = ""


def _bounded_request(
    session: requests.Session, method: str, url: str, **kwargs: Any
) -> tuple[int, str]:
    """Issue a request reading at most MAX_BODY_BYTES of the body.

    Returns ``(status_code, body_snippet)``. Every probe goes through this so
    the no-large-download guarantee is enforced mechanically, not just by
    choosing small endpoints.
    """
    response = session.request(method, url, timeout=TIMEOUT, stream=True, **kwargs)
    try:
        body = next(response.iter_content(chunk_size=MAX_BODY_BYTES), b"")
    finally:
        response.close()
    return response.status_code, body.decode("utf-8", errors="replace")


def probe_url(
    session: requests.Session, name: str, url: str, ok_statuses: tuple[int, ...] = (200,)
) -> Check:
    """GET ``url`` reading at most MAX_BODY_BYTES; record the observed status."""
    try:
        status, _ = _bounded_request(session, "GET", url)
        ok = status in ok_statuses
        expected = "" if ok else f" (expected {list(ok_statuses)})"
        return Check(name, url, f"HTTP {status}{expected}", ok)
    except requests.RequestException as error:
        return Check(name, url, f"{type(error).__name__}: {error}", False)


def _mask(text: str, secrets: list[str]) -> str:
    """Replace secret substrings - and their URL-encoded variants - so
    credentials never reach the report, logs, or stdout."""
    for secret in secrets:
        if not secret:
            continue
        for variant in {secret, quote(secret, safe=""), quote_plus(secret)}:
            text = text.replace(variant, "***")
    return text


def _required_url(source: dict[str, Any], key: str, context: str) -> str:
    """Fetch ``source['urls'][key]`` with a clear error instead of a KeyError."""
    url = (source.get("urls") or {}).get(key)
    require(bool(url), f"{context}: configs/data_sources.yaml needs urls.{key}")
    return str(url)


def probe_fred(session: requests.Session, source: dict[str, Any]) -> list[Check]:
    """Validate FRED_API_KEY with a 1-row series lookup and a 1-row vintage request."""
    key = os.environ.get("FRED_API_KEY", "")
    if not key:
        return [Check("fred_key_probe", "FRED_API_KEY", "skipped - FRED_API_KEY not set", None)]
    api_base = _required_url(source, "api_base", "alfred credential probe")
    requests_to_run = [
        ("fred_key_probe", f"{api_base}/series?series_id=UNRATE&file_type=json&api_key={key}"),
        (
            "alfred_vintage_probe",
            f"{api_base}/series/observations?series_id=UNRATE&file_type=json"
            f"&vintage_dates=2015-01-01&observation_start=2014-06-01"
            f"&observation_end=2014-06-01&api_key={key}",
        ),
    ]
    results: list[Check] = []
    for name, url in requests_to_run:
        shown = _mask(url, [key])
        try:
            status, body = _bounded_request(session, "GET", url)
            if status == 200:
                results.append(Check(name, shown, "HTTP 200 - key accepted", True))
            else:
                detail = _mask(body[:120], [key])
                results.append(Check(name, shown, f"HTTP {status}: {detail}", False))
        except requests.RequestException as error:
            outcome = _mask(f"{type(error).__name__}: {error}", [key])
            results.append(Check(name, shown, outcome, False))
    return results


def probe_cme_oauth(session: requests.Session, source: dict[str, Any]) -> list[Check]:
    """Attempt an OAuth client-credentials token request against the CME auth server."""
    client_id = os.environ.get("CME_API_CLIENT_ID", "")
    client_secret = os.environ.get("CME_API_CLIENT_SECRET", "")
    if not (client_id and client_secret):
        return [
            Check(
                "cme_oauth_probe",
                "CME_API_CLIENT_ID / CME_API_CLIENT_SECRET",
                "skipped - credentials not set (paid subscription; plan section 7.2)",
                None,
            )
        ]
    token_url = _required_url(source, "oauth_token_url", "fedwatch credential probe")
    secrets = [client_id, client_secret]
    try:
        status, body = _bounded_request(
            session,
            "POST",
            token_url,
            data={"grant_type": "client_credentials"},
            auth=(client_id, client_secret),
        )
        if status == 200 and "access_token" in body:
            return [Check("cme_oauth_probe", token_url, "HTTP 200 - token issued", True)]
        detail = _mask(body[:120], secrets)
        return [
            Check(
                "cme_oauth_probe",
                token_url,
                f"HTTP {status} - no token issued: {detail}",
                False,
            )
        ]
    except requests.RequestException as error:
        return [
            Check(
                "cme_oauth_probe",
                token_url,
                _mask(f"{type(error).__name__}: {error}", secrets),
                False,
            )
        ]


def probe_databento(session: requests.Session, source: dict[str, Any]) -> list[Check]:
    """Validate DATABENTO_API_KEY against the metadata endpoint (no data download)."""
    key = os.environ.get("DATABENTO_API_KEY", "")
    if not key:
        return [
            Check(
                "databento_key_probe",
                "DATABENTO_API_KEY",
                "skipped - DATABENTO_API_KEY not set (usage-based subscription)",
                None,
            )
        ]
    api_base = _required_url(source, "api_base", "databento credential probe")
    url = f"{api_base}/v0/metadata.list_datasets"
    try:
        status, body = _bounded_request(session, "GET", url, auth=(key, ""))
        if status == 200:
            return [Check("databento_key_probe", url, "HTTP 200 - key accepted", True)]
        detail = _mask(body[:120], [key])
        return [Check("databento_key_probe", url, f"HTTP {status}: {detail}", False)]
    except requests.RequestException as error:
        outcome = _mask(f"{type(error).__name__}: {error}", [key])
        return [Check("databento_key_probe", url, outcome, False)]


CREDENTIAL_PROBES = {
    "fred": probe_fred,
    "cme_oauth": probe_cme_oauth,
    "databento": probe_databento,
}


def derive_verdict(report: SourceReport) -> str:
    """Mechanical verdict from observed probe results - no optimism, no guessing."""
    auth = report.config.get("auth", {})
    url_ok = [check.ok for check in report.url_checks]
    if auth.get("required", False):
        env_vars = auth.get("env_vars", [])
        if env_vars and not all(report.env_state.get(var, False) for var in env_vars):
            kind = "PAID SUBSCRIPTION" if auth.get("paid", False) else "FREE API KEY"
            return f"NEEDS {kind} - credentials not set"
        if not env_vars:
            kind = "PAID SUBSCRIPTION" if auth.get("paid", False) else "REGISTRATION"
            return f"NEEDS {kind} - no machine credentials defined; manual sign-up"
        attempted = [check for check in report.cred_checks if check.ok is not None]
        if attempted and all(check.ok for check in attempted):
            return "AVAILABLE NOW - credentials verified by live probe"
        if attempted:
            return "CREDENTIALS SET BUT FAILING - see checks"
        if report.cred_checks:
            return "CREDENTIALS SET - probe skipped; see checks"
        return "CREDENTIALS SET - no live probe defined; verify manually"
    if report.url_checks and all(url_ok):
        return "AVAILABLE NOW - free, no credentials required"
    if any(url_ok):
        return "PARTIALLY REACHABLE - some checks failed; see details"
    if report.url_checks:
        return "UNREACHABLE from this machine - see details"
    return "NO AUTOMATED CHECKS - covered elsewhere or verify manually"


def assess_source(session: requests.Session, name: str, config: dict[str, Any]) -> SourceReport:
    """Run every configured probe for one source (and its providers, if any)."""
    require(
        isinstance(config, dict),
        f"source {name!r} must be a mapping (got {type(config).__name__})",
    )
    report = SourceReport(name=name, config=config)
    for check_config in config.get("checks", []) or []:
        require(
            isinstance(check_config, dict) and {"name", "url"} <= set(check_config),
            f"source {name!r}: each 'checks' entry needs 'name' and 'url' keys",
        )
        ok_statuses = tuple(check_config.get("ok_statuses", [200]))
        log.info("checking %s / %s", name, check_config["name"])
        report.url_checks.append(
            probe_url(session, check_config["name"], check_config["url"], ok_statuses)
        )
    auth = config.get("auth", {})
    for var in auth.get("env_vars", []) or []:
        report.env_state[var] = bool(os.environ.get(var))
    probe_name = auth.get("credential_probe")
    if probe_name:
        require(probe_name in CREDENTIAL_PROBES, f"unknown credential_probe {probe_name!r}")
        report.cred_checks.extend(CREDENTIAL_PROBES[probe_name](session, config))
    for provider_name, provider_config in (config.get("providers") or {}).items():
        report.providers.append(assess_source(session, f"{name}.{provider_name}", provider_config))
    if report.providers:
        report.verdict = "PROVIDER DECISION PENDING (Phase 0 gate) - see per-provider verdicts"
    else:
        report.verdict = derive_verdict(report)
    return report


def _check_rows(checks: list[Check]) -> list[str]:
    rows = []
    for check in checks:
        status = {True: "OK", False: "FAIL", None: "SKIPPED"}[check.ok]
        rows.append(f"| {check.name} | `{check.target}` | {status} | {check.outcome} |")
    return rows


def _source_section(report: SourceReport, heading_level: str = "##") -> list[str]:
    config = report.config
    lines = [f"{heading_level} `{report.name}`", ""]
    lines.append(f"**Verdict: {report.verdict}**")
    lines.append("")
    if config.get("description"):
        lines.append(" ".join(str(config["description"]).split()))
        lines.append("")
    for label, key in [("Cost", "cost"), ("Coverage", "coverage"), ("Notes", "notes")]:
        if config.get(key):
            lines.append(
                f"- **{label}** (from config, plan section 7): "
                + " ".join(str(config[key]).split())
            )
    auth = config.get("auth", {})
    if auth.get("required"):
        registration = auth.get("registration_url")
        suffix = f" — register at {registration}" if registration else ""
        lines.append(f"- **Auth**: {auth.get('type', 'required')}{suffix}")
    if report.env_state:
        env_text = ", ".join(
            f"`{var}` {'set' if present else 'NOT SET'}"
            for var, present in report.env_state.items()
        )
        lines.append(f"- **Credentials in environment**: {env_text}")
    lines.append("")
    checks = report.url_checks + report.cred_checks
    if checks:
        lines.append("| Check | Target | Status | Observed |")
        lines.append("|---|---|---|---|")
        lines.extend(_check_rows(checks))
        lines.append("")
    for provider in report.providers:
        lines.extend(_source_section(provider, heading_level + "#"))
    return lines


def write_report(reports: list[SourceReport]) -> None:
    """Render reports/data_feasibility.md from observed results only."""
    now_utc = dt.datetime.now(dt.UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
    flat: list[SourceReport] = []
    for report in reports:
        flat.append(report)
        flat.extend(report.providers)

    def names(subset: list[SourceReport]) -> str:
        return ", ".join(f"`{r.name}`" for r in subset) or "(none)"

    available = [r for r in flat if r.verdict.startswith("AVAILABLE NOW")]
    needs_free = [r for r in flat if r.verdict.startswith("NEEDS FREE")]
    needs_paid = [r for r in flat if r.verdict.startswith(("NEEDS PAID", "NEEDS REGISTRATION"))]
    # Keyed off OBSERVED check failures, not verdict text, so a failing check
    # is never hidden by a credentials-centric verdict (a source may appear in
    # two buckets - that is intentional).
    failing = [r for r in flat if any(c.ok is False for c in r.url_checks + r.cred_checks)]
    bucketed = {id(r) for r in available + needs_free + needs_paid + failing}
    manual = [r for r in flat if id(r) not in bucketed]

    lines = [
        "# Data feasibility report (Phase 0)",
        "",
        f"Generated {now_utc} by `scripts/data_feasibility_check.py`.",
        "Machine-generated from live probes - do not edit; re-run the script to refresh.",
        "",
        "Probes are HTTP reachability checks and tiny credentialed requests (a few KB at",
        "most) - they demonstrate access, not data quality. Dataset-level validation",
        "happens in Phases 1-3 (PROJECT_PLAN.md section 21).",
        "",
        "## Bottom line",
        "",
        f"- **Available now**: {names(available)}",
        f"- **Needs a free API key**: {names(needs_free)}",
        f"- **Needs a paid subscription / account**: {names(needs_paid)}",
        f"- **Has failing checks right now** (see details): {names(failing)}",
        f"- **Manual verification / decision pending**: {names(manual)}",
        "",
        "## Summary",
        "",
        "| Source | Verdict |",
        "|---|---|",
    ]
    for report in flat:
        lines.append(f"| `{report.name}` | {report.verdict} |")
    lines.append("")
    lines.append("---")
    lines.append("")
    for report in reports:
        lines.extend(_source_section(report))
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    setup_logging()
    require_file_exists(CONFIG_PATH, "configs/data_sources.yaml")
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    require(
        isinstance(config, dict) and "sources" in config,
        "configs/data_sources.yaml must define a top-level 'sources' mapping",
    )
    session = requests.Session()
    session.headers.update(HEADERS)
    reports = [
        assess_source(session, name, source_config)
        for name, source_config in config["sources"].items()
    ]
    write_report(reports)
    log.info("wrote %s", REPORT_PATH)
    print(f"\nFeasibility report written to {REPORT_PATH.relative_to(REPO_ROOT)}\n")
    for report in reports:
        print(f"  {report.name}: {report.verdict}")
        for provider in report.providers:
            print(f"    {provider.name}: {provider.verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
