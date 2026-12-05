"""Command-line interface: interactive chat, single message, or scripted replay."""

import argparse
import dataclasses
import sqlite3
import sys
from pathlib import Path
from typing import Optional, TextIO

from . import db
from .config import ConfigError, Settings, load_settings
from .dialogue import DialogueSession
from .llm_fallback import LLMFallback
from .logging_setup import configure_logging, get_logger
from .nlu import NLU
from .tools import CustodyTools, make_notifier

BANNER = (
    "Archaeological sample chain-of-custody assistant (Group 39, Phase I)\n"
    "Demo data is synthetic. Receiver notifications are SIMULATED. Type 'help' for examples, 'quit' to exit."
)
_QUIT_WORDS = {"quit", "exit"}


def build_nlu(settings: Settings) -> NLU:
    """Create the NLU, attaching the optional LLM fallback only if it is configured and allowed."""
    llm: Optional[LLMFallback] = None
    if settings.llm_enabled:
        try:
            llm = LLMFallback(settings)
        except ConfigError as exc:
            print(f"warning: LLM fallback disabled: {exc}", file=sys.stderr)
    try:
        return NLU.from_examples(llm, mode=settings.intent_mode)
    except (OSError, ValueError) as exc:  # missing or malformed training data is not a database problem
        raise ConfigError(f"cannot load the intent training data ({type(exc).__name__}: {exc})") from exc


def build_session(settings: Settings, conn: sqlite3.Connection) -> DialogueSession:
    tools = CustodyTools(conn, make_notifier(settings.notify_mode))
    return DialogueSession(tools, build_nlu(settings))


def _format_exchange(user_text: str, bot_text: str) -> str:
    indented = bot_text.replace("\n", "\n     ")
    return f"you> {user_text}\nbot> {indented}"


def run_script(session: DialogueSession, lines: list[str], transcript: Optional[TextIO]) -> None:
    for line in lines:
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        exchange = _format_exchange(text, session.handle(text).text)
        print(exchange)
        if transcript:
            transcript.write(exchange + "\n")


def run_interactive(session: DialogueSession) -> None:
    print(BANNER)
    print(f"Intent understanding mode: {session.intent_mode}"
          + (" (no language model configured; built-in classifier only)" if session.intent_mode == "builtin" else ""))
    while True:
        try:
            text = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text.strip().lower() in _QUIT_WORDS:
            print("bot> Goodbye.")
            return
        if not text.strip():
            continue
        print("bot> " + session.handle(text).text.replace("\n", "\n     "))


def parse_args(argv: Optional[list[str]]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="custody_assistant", description=__doc__)
    p.add_argument("--db", type=Path, help="SQLite file (default: data/custody.db or CUSTODY_DB_PATH)")
    p.add_argument("--init-db", action="store_true", help="create the schema if missing")
    p.add_argument("--seed", action="store_true", help="load the synthetic demo data (implies --init-db)")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--once", metavar="TEXT", help="send one message and print the reply")
    group.add_argument("--script", type=Path, metavar="FILE", help="replay one user message per line")
    p.add_argument("--transcript", type=Path, help="with --script, also write the transcript to this file")
    return p.parse_args(argv)


def _open_session(args: argparse.Namespace) -> tuple[sqlite3.Connection, DialogueSession]:
    """Connect (and optionally initialise) the database; close the connection if setup fails."""
    settings = load_settings()
    if args.db:
        settings = dataclasses.replace(settings, db_path=args.db)
    configure_logging(settings.log_path)
    conn = db.connect(settings.db_path)
    try:
        if args.init_db or args.seed:
            db.init_schema(conn)
        if args.seed:
            db.seed_demo_data(conn)
        if not db.is_initialised(conn):
            raise MissingSchema
        return conn, build_session(settings, conn)
    except BaseException:
        conn.close()
        raise


class MissingSchema(Exception):
    """The database file exists but has not been initialised."""


def _run(args: argparse.Namespace, session: DialogueSession) -> int:
    if args.once is not None:
        print(session.handle(args.once).text)
        return 0
    if args.script is None:
        run_interactive(session)
        return 0
    try:
        lines = args.script.read_text(encoding="utf-8").splitlines()
        transcript = args.transcript.open("w", encoding="utf-8") if args.transcript else None
    except OSError as exc:
        print(f"cannot read script file or write transcript ({exc.strerror}): {args.script}", file=sys.stderr)
        return 2
    try:
        run_script(session, lines, transcript)
    finally:
        if transcript:
            transcript.close()
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    try:
        conn, session = _open_session(args)
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except MissingSchema:
        print("the custody database has no tables yet; run once with --seed to create it with demo data.",
              file=sys.stderr)
        return 2
    except (sqlite3.Error, OSError) as exc:
        get_logger().exception("startup failed", extra={"code": "STARTUP_FAILED"})
        print(f"could not open the custody database at the configured path: {type(exc).__name__}. "
              "Run with --seed to create it.", file=sys.stderr)
        return 2
    try:
        return _run(args, session)
    finally:
        conn.close()
