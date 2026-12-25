"""Look C, "Log": chat and manual tool calls share one numbered log. Run: streamlit run c.py"""

from contextlib import contextmanager

import streamlit as st

import fake

st.set_page_config("Look C", ":material/hub:", layout="wide", initial_sidebar_state="collapsed")
fake.tighten("1.25rem")


@contextmanager
def entry(number: int, time: str, icon: str, title: str, detail: str = ""):
    """One row of the log: number and time on the left, content on the right."""
    gutter, body = st.columns([1, 11], gap="small")
    gutter.markdown(f"**{number}**  \n:small[:gray[{time}]]")
    with body:
        st.markdown(f":material/{icon}: **{title}** :gray[{detail}]")
        yield
    st.divider(gap="small")


def header() -> None:
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        with st.container(horizontal=True, vertical_alignment="center", width="content"):
            st.markdown("**:material/hub: MCP Playground**", width="content")
            for server in fake.SERVERS:
                st.badge(server["name"], icon=":material/dns:", color=fake.STATE_COLOR[server["state"]])
            st.button("Add server", icon=":material/add:", type="tertiary")
        with st.container(horizontal=True, vertical_alignment="center", width="content"):
            st.popover("your-model", icon=":material/smart_toy:").selectbox("Model", fake.MODELS)
            st.button("Export log", icon=":material/download:")


def log(manual: bool) -> None:
    if manual:
        st.button("Show 3 earlier entries", icon=":material/expand_less:", type="tertiary")
    else:
        with entry(1, "14:02:10", "person", "You asked"):
            st.write(fake.QUESTION)
    for number, call in enumerate([] if manual else fake.CALLS, 2):
        with entry(number, f"14:02:1{number}", "build", call["name"], f"called by the model · {call['ms']} ms"):
            args, result = st.columns([2, 3])
            args.json(call["args"])
            with result:
                fake.show_result(call["result"])
    with entry(4, "14:02:15", "smart_toy", "Model answered", "3.1 s · 1,204 tokens"):
        st.write(fake.ANSWER)
    if manual:
        with entry(5, "14:05:41", "build", "search_books", "called by you · 38 ms"):
            args, result = st.columns([2, 3])
            args.json(fake.SEARCH_ARGS)
            result.dataframe(fake.BOOKS, hide_index=True)
            with st.container(horizontal=True):
                st.button("Use in chat", icon=":material/chat:", size="small")
                st.button("Run again", icon=":material/replay:", size="small")


def tool_form() -> None:
    with st.form("call"):
        name, query, subject, limit, only = st.columns([3, 4, 2, 2, 2])
        name.selectbox("Tool", [t["name"] for t in fake.TOOLS])
        query.text_input("query (required)", fake.SEARCH_ARGS["query"])
        subject.selectbox("subject", fake.SUBJECTS)
        limit.number_input("limit", 1, 50, 5)
        only.selectbox("available_only", [True, False], index=None, placeholder="Not sent")
        with st.container(horizontal=True, vertical_alignment="center"):
            st.form_submit_button("Run tool", type="primary", icon=":material/play_arrow:")
            st.caption("Read only. Search the catalogue by title, author or subject.", width="content")


header()
st.space("small")
with st.container(horizontal_alignment="center"), st.container(width=1080):
    feed = st.container()
with st.bottom, st.container(horizontal_alignment="center"), st.container(width=1080):
    mode = st.segmented_control(
        "Next entry", ["Ask the model", "Call a tool"], default="Ask the model", required=True,
        label_visibility="collapsed",
    )
    if mode == "Call a tool":
        tool_form()
    else:
        st.chat_input("Ask something that needs a tool", submit_mode="stop")
with feed:
    log(manual=mode == "Call a tool")
