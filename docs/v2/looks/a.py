"""Look A, "Pages": servers in the sidebar, one page per job. Run: streamlit run a.py"""

import streamlit as st

import fake

st.set_page_config("Look A", ":material/hub:", layout="wide", initial_sidebar_state="expanded")
fake.tighten("5rem")


def sidebar() -> None:
    with st.sidebar:
        st.subheader("MCP Playground", icon=":material/hub:", anchor=False)
        st.caption("Servers")
        for server in fake.SERVERS:
            with st.container(border=True, gap="xsmall"):
                with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                    st.markdown(f"**{server['name']}**", width="content")
                    st.badge(server["state"], color=fake.STATE_COLOR[server["state"]])
                st.caption(f"{server['transport']} · {server['tools']} tools" if server["tools"] else server["transport"])
        st.button("Add server", icon=":material/add:", width="stretch")
        st.space("small")
        st.caption("Model")
        st.selectbox("Model", fake.MODELS, label_visibility="collapsed")
        st.caption(":material/computer: Runs on this computer, no key")
        st.selectbox("Ask before a tool runs", ["Unless it is read only", "Always", "Never"])


def chat() -> None:
    with st.container(horizontal_alignment="center"), st.container(width=860):
        with st.chat_message("user", avatar=":material/person:"):
            st.write(fake.QUESTION)
        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            for i, call in enumerate(fake.CALLS):
                label = f"**{call['name']}** on {call['server']} · {call['ms']} ms"
                with st.expander(label, expanded=i == 0, type="step", icon=":material/check_circle:"):
                    st.caption(call["note"])
                    left, right = st.columns([2, 3])
                    with left:
                        st.caption("Arguments")
                        st.json(call["args"])
                    with right:
                        st.caption("Result")
                        fake.show_result(call["result"])
            st.write(fake.ANSWER)
            st.caption("2 tool calls · 3.1 s · 1,204 tokens")
    with st.bottom, st.container(horizontal_alignment="center"), st.container(width=860):
        st.chat_input("Ask something that needs a tool", submit_mode="stop")


def tools() -> None:
    listing, detail = st.columns([1, 2], gap="large")
    with listing:
        st.text_input("Find a tool", placeholder="Find a tool", icon=":material/search:", label_visibility="collapsed")
        for tool in fake.TOOLS:
            chosen = tool["name"] == "search_books"
            with st.container(border=True, gap="xsmall"):
                with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
                    st.button(f":primary[**{tool['name']}**]" if chosen else tool["name"], type="tertiary")
                    st.badge(tool["kind"], color=fake.KIND_COLOR[tool["kind"]])
                st.caption(tool["about"])
    with detail:
        st.subheader("search_books", anchor=False)
        st.caption("library · Search the catalogue by title, author or subject.")
        with st.form("call"):
            st.text_input("query (required)", fake.SEARCH_ARGS["query"])
            one, two, three = st.columns(3)
            one.selectbox("subject", fake.SUBJECTS, index=0, placeholder="Not sent")
            two.number_input("limit", 1, 50, 5)
            three.selectbox("available_only", [True, False], index=None, placeholder="Not sent")
            st.form_submit_button("Run tool", type="primary", icon=":material/play_arrow:")
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge("Success", icon=":material/check:", color="green")
            st.caption("38 ms · matches the output schema", width="content")
        table, content, raw, schema = st.tabs(["Structured", "Content", "Raw", "Input schema"])
        table.dataframe(fake.BOOKS, hide_index=True)
        content.code("Found 3 books.", language=None)
        raw.json({"structuredContent": {"books": fake.BOOKS}, "isError": False})
        schema.json(fake.SEARCH_SCHEMA)


def cards(items: dict[str, str], action: str) -> None:
    for name, about in items.items():
        with st.container(border=True, horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"):
            st.markdown(f"**{name}**  \n:small[:gray[{about}]]", width="content")
            st.button(action, key=name)


def resources() -> None:
    cards(fake.RESOURCES, "Read")


def prompts() -> None:
    cards(fake.PROMPTS, "Preview")


page = st.navigation(
    [
        st.Page(chat, title="Chat", icon=":material/chat:", default=True),
        st.Page(tools, title="Tools", icon=":material/build:"),
        st.Page(resources, title="Resources", icon=":material/description:"),
        st.Page(prompts, title="Prompts", icon=":material/edit_note:"),
    ],
    position="top",
)
sidebar()
page.run()
