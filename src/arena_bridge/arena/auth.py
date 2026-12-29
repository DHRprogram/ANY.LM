"""Browser-based login flow for LM Arena.

Opens a real browser (Playwright Chromium), navigates to arena.ai,
waits for the user to complete login, then extracts and returns
cookies + deployment ID.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from .session import ArenaSession

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

ARENA_URL = "https://arena.ai"
LOGIN_WAIT_TIMEOUT = 300  # 5 minutes for user to log in


async def _extract_session_from_browser(browser) -> ArenaSession:
    """Extract cookies and deployment ID from an open Playwright page."""
    page = await browser.new_page()
    try:
        await page.goto(ARENA_URL, wait_until="domcontentloaded", timeout=60_000)

        # Extract deployment ID from data-dpl-id attribute
        deployment_id = ""
        try:
            html_element = await page.query_selector("html[data-dpl-id]")
            if html_element:
                deployment_id = await html_element.get_attribute("data-dpl-id") or ""
        except Exception:
            logger.debug("Could not extract deployment ID", exc_info=True)

        # Wait for user to log in — poll for auth cookie
        session = ArenaSession()
        session.deployment_id = deployment_id

        # Give user time to complete login
        deadline = asyncio.get_event_loop().time() + LOGIN_WAIT_TIMEOUT
        while asyncio.get_event_loop().time() < deadline:
            cookies = await page.context.cookies(ARENA_URL)
            cookie_dict = {c["name"]: c["value"] for c in cookies}

            # Check if we have the auth cookie
            if "arena-auth-prod-v1.0" in cookie_dict:
                session = ArenaSession.from_cookie_dict(cookie_dict)
                session.deployment_id = deployment_id
                logger.info("Login detected — auth cookie present")
                return session

            await asyncio.sleep(2)

        # Timeout — return whatever we have
        logger.warning("Login timeout — returning partial session")
        return session

    finally:
        await page.close()


async def login_interactive(
    *,
    headless: bool = False,
    session_path: Path | None = None,
) -> ArenaSession:
    """Open a browser and wait for the user to log in to Arena.

    Args:
        headless: Run browser without visible UI (for CI/testing).
        session_path: Where to persist the session (default: ~/.config/...).

    Returns:
        An ``ArenaSession`` with cookies extracted from the browser.

    Raises:
        RuntimeError: if Playwright browsers are not installed.
    """
    try:
        from playwright.async_api import async_playwright
    except ImportError:
        raise RuntimeError(
            "Playwright is required for login. "
            "Install with: pip install playwright && playwright install chromium"
        )

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=headless)
        context = await browser.new_context()

        logger.info("Opening browser for Arena login...")
        logger.info("Please log in at the browser window. Timeout: %ds", LOGIN_WAIT_TIMEOUT)

        session = await _extract_session_from_browser(context)

        await context.close()
        await browser.close()

    # Persist if we got a valid session
    if session.is_valid:
        from .session import save_session
        save_session(session, session_path)

    return session


async def login_from_cookie(cookie_value: str) -> ArenaSession:
    """Create a session from a pasted cookie value.

    Useful when the user copies the cookie from their browser devtools.

    Args:
        cookie_value: The full ``arena-auth-prod-v1`` cookie value
            (may include both .0 and .1 chunks concatenated).

    Returns:
        An ``ArenaSession`` with the auth token set.
    """
    session = ArenaSession()
    session.auth_token = cookie_value
    return session
