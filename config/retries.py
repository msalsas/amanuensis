from __future__ import annotations

# Default retry backoff schedule for long-running service calls
# (LMStudio, SwarmUI) — designed for "server is down/restarting"
# scenarios, not transient network blips. Total max wait ≈ 9 min before giving up.
DEFAULT_RETRY_BACKOFF_SECONDS: tuple[int, ...] = (60, 180, 300)

# Short retry backoff for Telegram API calls — Telegram outages are usually brief,
# and the dispatcher/listener loops shouldn't stall for minutes.
TELEGRAM_RETRY_BACKOFF_SECONDS: tuple[int, ...] = (5, 15, 30)
