"""Logging setup shared by the CLI and the web UI."""

import logging


def configure_logging(level: str) -> None:
    """Show this app's logs at `level`, and only warnings from libraries."""
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("app").setLevel(level.upper())
