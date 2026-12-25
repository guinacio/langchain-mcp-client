"""Look B, "Bench": catalogue, work area and inspector side by side. Run: streamlit run b.py"""

import streamlit as st

import fake

st.set_page_config("Look B", ":material/hub:", layout="wide", initial_sidebar_state="collapsed")
PANE = 775
fake.tighten("1.25rem")
state = st.session_state
state.setdefault("tool", None)
state.setdefault("call", 0)


def pick_tool(name: str | None) -> None:
    state.tool = name


def pick_call(index: int) -> None:
    state.call = index


def toolbar() -> None:
    with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
        with st.container(horizontal=True, vertical_alignment="center", width="content"):
            st.markdown("**:material/hub: MCP Playground**", width="content")
            with st.popover("library", icon=":material/dns:"):
                for server in fake.SERVERS:
                    st.markdown(f"**{server['name']}** :{fake.STATE_COLOR[server['state']]}-badge[{server['state']}]")
                    st.caption(f"{server['transport']} · {server['target']}")
                st.button("Add server", icon=":material/add:")
            st.badge("Connected", color="green", icon=":material/check:")
        with st.container(horizontal=True, vertical_alignment="center", width="content"):
            st.popover("your-model", icon=":material/smart_toy:").selectbox("Model", fake.MODELS)
            st.popover("Ask unless read only", icon=":material/shield:").radio(
                "Ask before a tool runs", ["Unless it is read only", "Always", "Never"]
            )


def catalogue() -> None:
    st.button(
        "Chat", icon=":material/chat:", on_click=pick_tool, args=(None,),
        type="tertiary" if state.tool else "primary",
    )
    st.caption(f"Tools ({len(fake.TOOLS)})")
    for tool in fake.TOOLS:
        icon = {"Read only": "visibility", "Changes data": "edit", "Destructive": "warning"}[tool["kind"]]
        st.button(
            tool["name"], icon=f":material/{icon}:", type="primary" if state.tool == tool["name"] else "tertiary",
            on_click=pick_tool, args=(tool["name"],), help=f"{tool['about']} {tool['kind']}.",
        )
    st.caption(f"Resources ({len(fake.RESOURCES)})")
    for uri in fake.RESOURCES:
        st.button(uri.removeprefix("library://"), icon=":material/description:", type="tertiary")
    st.caption(f"Prompts ({len(fake.PROMPTS)})")
    for name in fake.PROMPTS:
        st.button(name, icon=":material/edit_note:", type="tertiary")


def chat() -> None:
    with st.container(height=PANE - 70, border=False):
        with st.chat_message("user", avatar=":material/person:"):
            st.write(fake.QUESTION)
        with st.chat_message("assistant", avatar=":material/smart_toy:"):
            for i, call in enumerate(fake.CALLS):
                with st.container(
                    border=True, horizontal=True, horizontal_alignment="distribute", vertical_alignment="center"
                ):
                    title = f":green[:material/check_circle:] **{call['name']}** :gray[{call['ms']} ms]"
                    st.markdown(title, width="content")
                    shown = state.call == i
                    st.button(
                        "Shown" if shown else "Inspect", key=f"call{i}", size="small", disabled=shown,
                        icon=":material/right_panel_open:", on_click=pick_call, args=(i,),
                    )
            st.write(fake.ANSWER)
            st.caption("2 tool calls · 3.1 s · 1,204 tokens")
    st.chat_input("Ask something that needs a tool", submit_mode="stop")


def tool_form() -> None:
    st.subheader(state.tool, anchor=False)
    st.caption(next(t["about"] for t in fake.TOOLS if t["name"] == state.tool))
    with st.form("call", border=False):
        st.text_input("query (required)", fake.SEARCH_ARGS["query"], help="Words to look for")
        st.selectbox("subject", fake.SUBJECTS, placeholder="Not sent")
        st.number_input("limit", 1, 50, 5)
        st.selectbox("available_only", [True, False], index=None, placeholder="Not sent")
        with st.container(horizontal=True):
            st.form_submit_button("Run tool", type="primary", icon=":material/play_arrow:")
            st.form_submit_button("Edit as JSON", icon=":material/data_object:")


def inspector(name: str, ms: int, note: str, args: dict, result: dict) -> None:
    st.markdown(f"**{name}**")
    with st.container(horizontal=True, vertical_alignment="center"):
        st.badge("Success", icon=":material/check:", color="green")
        st.caption(f"{ms} ms · {note}", width="content")
    result_tab, json_tab, args_tab, messages_tab = st.tabs(["Result", "JSON", "Arguments", "Messages"])
    with result_tab:
        fake.show_result(result)
    json_tab.json(result)
    args_tab.json(args)
    messages_tab.json({"method": "tools/call", "params": {"name": name, "arguments": args}})


toolbar()
left, middle, right = st.columns([2, 5, 4], divider=True, gap="medium")
with left.container(height=PANE, border=False, gap="xsmall"):
    catalogue()
with middle.container(height=PANE, border=False):
    if state.tool:
        tool_form()
    else:
        chat()
with right.container(height=PANE, border=False):
    if state.tool:
        inspector("search_books", 38, "matches the output schema", fake.SEARCH_ARGS, {"books": fake.BOOKS})
    else:
        call = fake.CALLS[state.call]
        inspector(call["name"], call["ms"], call["note"], call["args"], call["result"])
