"""
Filesystem Watcher for Cortex Vault.
Listens for changes to Markdown files and updates the disposable SQLite cache in real time.
"""

import asyncio
import logging
from pathlib import Path
from typing import Optional

from cortex.search import SearchEngine
from cortex.vault import VaultManager

logger = logging.getLogger("cortex.watcher")


class VaultWatcher:
    def __init__(self, vault: VaultManager, search: SearchEngine):
        self.vault = vault
        self.search = search
        self._running = False
        self._task: Optional[asyncio.Task] = None

    async def start(self):
        self._running = True
        self._task = asyncio.create_task(self._watch_loop())
        logger.info(f"Started vault watcher on {self.vault.vault_path}")

    async def stop(self):
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        logger.info("Stopped vault watcher")

    async def _watch_loop(self):
        try:
            from watchfiles import Change, awatch

            async for changes in awatch(self.vault.vault_path):
                if not self._running:
                    break
                for change, path_str in changes:
                    path = Path(path_str)
                    if not path.name.endswith(".md") or path.name.startswith("."):
                        continue
                    rel_path = str(path.relative_to(self.vault.vault_path))

                    if change == Change.deleted:
                        logger.info(f"File deleted: {rel_path}")
                        self.search.remove_note(rel_path)
                    elif change in (Change.added, Change.modified):
                        logger.info(f"File updated/added: {rel_path}")
                        note = self.vault.load_note_file(path)
                        if note:
                            self.search.index_note(note)
        except ImportError:
            logger.warning("watchfiles not installed; falling back to periodic sync polling (every 30s)")
            while self._running:
                await asyncio.sleep(30)
                try:
                    res = self.search.sync_vault(self.vault)
                    if res.get("added", 0) > 0 or res.get("updated", 0) > 0 or res.get("removed", 0) > 0:
                        logger.info(f"Periodic sync updated: {res}")
                except Exception as e:
                    logger.error(f"Sync error: {e}")
        except Exception as e:
            logger.error(f"Watcher loop encountered error: {e}")
