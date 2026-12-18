import os

# Unit tests intentionally run without an observability backend.
os.environ.setdefault("LOGFIRE_IGNORE_NO_CONFIG", "1")
# Never send test spans, even when local Logfire credentials exist in .logfire/.
os.environ["LOGFIRE_SEND_TO_LOGFIRE"] = "false"
