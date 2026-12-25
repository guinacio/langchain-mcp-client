"""Start with: uv run streamlit run app.py"""

import streamlit as st
from starlette.middleware import Middleware
from starlette.middleware.trustedhost import TrustedHostMiddleware
from streamlit import config

from streamlit_mcp_playground.app import main

# Streamlit checks the host name for WebSockets only. This also refuses other names for normal requests.
hosts = [host.strip("[]") for host in config.get_option("server.allowedHosts") or ["*"]]
app = st.App(main, middleware=[Middleware(TrustedHostMiddleware, allowed_hosts=hosts)])
