# Review of the three directions

I took the screenshots with Playwright, looked at each one, wrote down what looked unfinished, fixed it, and took them again. There were four rounds.

To repeat the screenshots, start a direction and then run the script:

```
cd docs/v2/design/1
streamlit run app.py --server.port 8611
cd ..
python shoot.py 1 8611
```

`shoot.py` needs Playwright and its Chromium (`playwright install chromium`). To use another Chromium, set `CHROMIUM` to its path. It also prints page errors, cut-off text, sideways scrolling and requests to other sites.

## Round 1

| Direction | Found | Changed |
|---|---|---|
| 1 | The transport column in the sidebar was not aligned. | Fixed columns. |
| 1 | An arrow before each question looked like a control but did nothing. | Removed. |
| 1 | Two primary buttons on the tools page. | Only "Run tool" is primary. |
| 1 | JSON on one long line. | Indented. |
| 1 | The line under the tabs stopped short. | Full width. |
| 1 | Half of the first-run page was empty. | Heading and choices side by side. |
| 2 | The panel table cut off the last column. | New column widths. |
| 2 | Question bubbles in dark mode competed with the approval. | Darker bubbles. |
| 2 | The page switcher was not centered over the chat. | It follows the chat column. |
| 2 | The same icon on every tool row. | Tools are grouped by server, with one icon for each. |
| 3 | Icons in the list were off-center. | Aligned. |
| 3 | Too many solid buttons and dark blocks in the dialog. | One dark block and one primary button. |
| 3 | The content was too narrow for the window. | Wider column. |
| All | At 1024x768 the approval was cut off. | The page scrolls to it. |
| All | The two selects floated in the middle of the sidebar. | They stay at the bottom. |

## Round 2

| Direction | Found | Changed |
|---|---|---|
| All | The two selects were 10px narrower than the server list. | Same width. |
| 1 | The approval was still cut off at 1024x768. | Less space above it. |
| 1, 2 | The page links scrolled away. | They stay at the top. |
| 3 | `renew_loan` broke in the middle of the word. | Wider column. |
| 3 | Labels in the dark approval block had a contrast of 4.24. | Darker labels, above 4.5. |

## Round 3

| Direction | Found | Changed |
|---|---|---|
| 2 | Cards showed at the edges of the page switcher while scrolling. | The strip behind it is wider. |
| All | On the tools page, the panel covered the form with no visible reason. | The page behind it is dimmed. The same happens in narrow windows. |
| All | The panel cut off the `on_shelf` column. | Long text wraps. |
| 3 | JSON lines wrapped in the panel. | The panel is 16px wider. |

## Round 4

| Direction | Found | Changed |
|---|---|---|
| 2, 3 | The page scrolled further than needed and hid the first question. | It scrolls only as far as the approval needs. |
| 2 | A line of text showed through below the page switcher. | Solid background. |
| 2 | The chat box area cut the shadow of the approval card. | Smaller shadow. |
| 2 | One word stood alone on a line in the dialog. | Balanced lines. |

## Checks after the last round

Run in all three directions, in Chromium only:

- No page errors, no cut-off text, no sideways scrolling and no requests to other sites in the 18 screenshots.
- Text contrast of at least 4.5 in light and dark, on chat, tools, resources, first run, the dialog and the panel. Placeholder text and the text inside select boxes were not measured.
- Allow, "Use in chat", closing the dialog and "Start" on the example all work.

## Not solved or not checked

- The title and the close icon of the dialog are drawn by Streamlit. In direction 3 the title is in the sans font, not the serif.
- Windows narrower than 1024px, other browsers, keyboard use and screen readers were not checked.
- Very long names, many servers and very large results were not tried.
