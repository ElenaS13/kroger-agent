"""Shared test setup.

Fake credentials are set before any test module imports the client. The
client calls load_dotenv() on import, and load_dotenv() never overrides
variables that are already set, so the real .env values are never used in tests.
"""

import os

os.environ["KROGER_CLIENT_ID"] = "test-id"
os.environ["KROGER_CLIENT_SECRET"] = "test-secret"
