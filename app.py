"""Start with: uv run streamlit run app.py"""

import streamlit as st
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from streamlit import config

from streamlit_mcp_playground.app import main
from streamlit_mcp_playground.web import SameOrigin

# Streamlit checks the host name for WebSockets only. This also refuses other names for normal requests.
hosts = [host.strip("[]") for host in config.get_option("server.allowedHosts") or ["*"]]
hosts += ["["] if any(":" in host for host in hosts) else []  # what the check sees of an address like [::1]:8501
checks = [Middleware(TrustedHostMiddleware, allowed_hosts=hosts), Middleware(SameOrigin)]
app = st.App(main, middleware=checks)
