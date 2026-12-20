from pathlib import Path
from uuid import uuid4

import pytest

from telegram_ai_agent.bot.polling_owner import PollingAlreadyRunning, acquire_polling_owner


def test_duplicate_polling_owner_is_rejected_and_lock_can_be_reacquired():
    token = "test-bot-token-that-must-not-be-logged"
    directory = Path(".tmp") / f"polling-lock-test-{uuid4().hex}"
    owner = acquire_polling_owner(token, lock_directory=directory)
    try:
        with pytest.raises(PollingAlreadyRunning):
            acquire_polling_owner(token, lock_directory=directory)
    finally:
        owner.release()

    with acquire_polling_owner(token, lock_directory=directory):
        pass
    for lockfile in directory.iterdir():
        lockfile.unlink()
    directory.rmdir()
