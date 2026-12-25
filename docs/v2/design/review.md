# Review of the directions

I took the screenshots with Playwright, looked at each one, wrote down what looked unfinished, fixed it, and took them again. There were four rounds for directions 1, 2 and 3, and three for direction 4.

To repeat the screenshots, start a direction and then run the script:

```
cd docs/v2/design/1
streamlit run app.py --server.port 8611
cd ..
python shoot.py 1 8611
```

`shoot.py` needs Playwright and its Chromium (`playwright install chromium`). To use another Chromium, set `CHROMIUM` to its path. It also prints page errors, cut-off text, sideways scrolling and requests to other sites.

# Directions 1, 2 and 3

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
- Very long names, many servers and very large results were not tried in 1, 2 and 3.

# Direction 4

I compared each screen side by side with 1 and 2 in rounds 2 and 3.

## Round 1

| Found | Changed |
|---|---|
| The label "3 s" on the time axis broke into two lines. | It stays on one line. |
| Numbers in the first table column did not start at the left edge. | Left-aligned. |
| The "Sign in" button in the sidebar stuck out of its column. | Wider column. |
| The count on the active page link had a contrast of 4.44 in dark mode. | It uses the main text color. |
| The first-run cards were narrower than the chat box. | Same width. |
| The chat box had smaller corners than the cards. | Larger corners in the theme. |
| The two arguments in the approval sat in wide empty boxes. | The boxes fit their text. |
| "Edit as JSON" looked as strong as "Decline" on another page. | It is a text button, as in 2. |

## Round 2

| Found | Changed |
|---|---|
| Balanced lines left the right half of a question bubble empty. | Normal line breaks and a narrower bubble. |
| Answers ran over the whole width when the panel was closed. | At most 760px wide. |
| A waiting call lost its gold color when it was open in the panel. | It stays gold. |
| The chat was blank after "Start example". | A card says what is connected and links to the tools. |

## Round 3

I also ran it with 15 servers, long names and five arguments, one of them long.

| Found | Changed |
|---|---|
| The new card and the status dot shared a class name, so the dots became large green shapes. | The card has its own name. |
| Long tool names ran under the time bars. | They are cut, with the full name in a tooltip. |
| A long tool name in the panel touched the close button. | It breaks into two lines. |

## Checks after the last round

The checks listed above for 1, 2 and 3 pass for 4 as well: six screenshots without errors, cut-off text, sideways scrolling or requests to other sites, contrast of at least 4.5, and working clicks. AppTest runs without an exception on Linux.

Still open: the server name column is short, so similar long names look the same without the tooltip. Results with many rows were not tried.
