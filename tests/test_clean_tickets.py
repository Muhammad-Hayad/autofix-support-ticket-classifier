
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from clean_tickets import clean_text


def test_clean_text_converts_text_to_lowercase():
    result = clean_text("ENGINE Warning Light Is ON")
    assert result == "engine warning light is on"


def test_clean_text_removes_extra_spaces():
    result = clean_text("  Car   is   making noise  ")
    assert result == "car is making noise"


def test_clean_text_rejects_empty_input():
    with pytest.raises(ValueError, match="Ticket text is empty"):
        clean_text("")


def test_clean_text_rejects_whitespace_only_input():
    with pytest.raises(ValueError, match="Ticket text is empty"):
        clean_text("     ")
