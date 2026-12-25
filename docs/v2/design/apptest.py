"""Run streamlit.testing.AppTest on one direction. Usage: python apptest.py <direction>

If the script is still running after 10 seconds, the stack of every thread is printed. That shows where it hangs.
"""

import faulthandler
import platform
import sys
import time
from pathlib import Path

import streamlit
from streamlit.testing.v1 import AppTest

faulthandler.dump_traceback_later(10)
began = time.perf_counter()
print(platform.platform(), "Python", platform.python_version(), "Streamlit", streamlit.__version__, flush=True)
app = AppTest.from_file(str(Path(__file__).parent.resolve() / sys.argv[1] / "app.py"), default_timeout=40)
print("prepared after", round(time.perf_counter() - began, 2), "s", flush=True)
app.run()
faulthandler.cancel_dump_traceback_later()
print("finished after", round(time.perf_counter() - began, 2), "s, exceptions:", [e.value for e in app.exception])
