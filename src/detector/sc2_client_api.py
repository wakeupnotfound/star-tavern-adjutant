"""Official read-only StarCraft II local client HTTP API reader (localhost:6119)."""

from __future__ import annotations

import json
import time
import urllib.request
from typing import Callable, List, Optional

from pydantic import BaseModel, Field


class SC2ApiPlayer(BaseModel):
    id: int
    name: str
    type: str = "user"
    race: str = ""
    result: str = "Undecided"

    @property
    def alive(self) -> bool:
        return self.result.strip().lower() != "defeat"


class SC2ClientStatus(BaseModel):
    reachable: bool = False
    in_game: bool = False
    in_menu: bool = False
    is_replay: bool = False
    display_time: float = 0.0
    players: List[SC2ApiPlayer] = Field(default_factory=list)
    active_screens: List[str] = Field(default_factory=list)


def _default_json_fetcher(url: str, timeout: float) -> Optional[dict]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            return None
        raw = resp.read().decode("utf-8", errors="replace")
        data = json.loads(raw)
        return data if isinstance(data, dict) else None


class SC2LocalApiClient:
    """Throttled read-only client for SC2's official http://127.0.0.1:6119/{ui,game} endpoints."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:6119",
        timeout: float = 0.15,
        min_poll_interval: float = 1.5,
        fetcher: Optional[Callable[[str, float], Optional[dict]]] = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.min_poll_interval = min_poll_interval
        self._fetcher = fetcher or _default_json_fetcher

        self._last_poll_ts: float = 0.0
        self._cached_status = SC2ClientStatus()
        self._prev_in_game: bool = False
        self._prev_display_time: float = 0.0

    def reset_tracking(self) -> None:
        self._prev_in_game = False
        self._prev_display_time = 0.0

    def poll(self, force: bool = False) -> SC2ClientStatus:
        now = time.monotonic()
        if not force and self._last_poll_ts > 0.0 and (now - self._last_poll_ts) < self.min_poll_interval:
            return self._cached_status
        self._last_poll_ts = now

        try:
            ui_data = self._fetcher(f"{self.base_url}/ui", self.timeout)
            game_data = self._fetcher(f"{self.base_url}/game", self.timeout)
        except Exception:
            self._cached_status = SC2ClientStatus(reachable=False)
            return self._cached_status

        if ui_data is None and game_data is None:
            self._cached_status = SC2ClientStatus(reachable=False)
            return self._cached_status

        screens: List[str] = []
        if isinstance(ui_data, dict):
            raw_screens = ui_data.get("activeScreens") or []
            screens = [str(s) for s in raw_screens if s is not None]

        players: List[SC2ApiPlayer] = []
        is_replay = False
        display_time = 0.0
        if isinstance(game_data, dict):
            is_replay = bool(game_data.get("isReplay", False))
            try:
                display_time = max(0.0, float(game_data.get("displayTime", 0.0) or 0.0))
            except (TypeError, ValueError):
                display_time = 0.0
            for raw_p in game_data.get("players") or []:
                if not isinstance(raw_p, dict):
                    continue
                try:
                    players.append(
                        SC2ApiPlayer(
                            id=int(raw_p.get("id", len(players) + 1)),
                            name=str(raw_p.get("name", f"Player {len(players) + 1}")),
                            type=str(raw_p.get("type", "user")),
                            race=str(raw_p.get("race", "")),
                            result=str(raw_p.get("result", "Undecided")),
                        )
                    )
                except Exception:
                    continue

        in_menu = len(screens) > 0
        in_game = (not in_menu) and (not is_replay) and len(players) > 0

        self._cached_status = SC2ClientStatus(
            reachable=True,
            in_game=in_game,
            in_menu=in_menu,
            is_replay=is_replay,
            display_time=display_time,
            players=players,
            active_screens=screens,
        )
        return self._cached_status

    def detect_new_match_transition(self, status: SC2ClientStatus) -> bool:
        """Return True on menu->match entry or a sharp displayTime reset while in-game."""
        if not status.reachable:
            return False

        entered_match = status.in_game and not self._prev_in_game
        time_reset = (
            status.in_game
            and self._prev_in_game
            and self._prev_display_time > 30.0
            and status.display_time < (self._prev_display_time - 15.0)
        )
        self._prev_in_game = status.in_game
        if status.in_game:
            self._prev_display_time = status.display_time
        else:
            self._prev_display_time = 0.0
        return entered_match or time_reset
