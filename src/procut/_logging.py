"""Use the application's logging handlers without changing the root logger."""

import logging

logger = logging.getLogger("procut")
logger.addHandler(logging.NullHandler())
