"""Tests run offline: SEC responses they need are saved under tests/fixtures/sec_cache (same cache format as data/cache)."""
import os
from pathlib import Path

os.environ.setdefault("FILING_AGENT_CACHE", str(Path(__file__).parent / "fixtures" / "sec_cache"))
