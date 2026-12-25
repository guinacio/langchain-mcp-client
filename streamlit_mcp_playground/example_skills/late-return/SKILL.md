---
name: late-return
description: Work out the fee for a book that comes back late. Use it when a member asks what a late return costs.
license: MIT
---

# Late return

Use this when a member asks what it costs to bring a book back late.

1. Find the loan with the tool `list_loans`. You need the number on the library card.
2. Read `references/fees.md`. It has the fee for each day and the limit.
3. The fee is the number of late days times the fee for a day. It is never more than the limit.
4. When other members wait for the book (`holds` is above 0), use the row for a book with holds.
5. Tell the member the fee and how you worked it out.
6. Say that a renewal before the due date costs nothing, when nobody waits for the book.

Do not change a loan for this. Only read.
