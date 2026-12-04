# CoverMaster (Python port)

A Python/Tk port of `CoverMaster.exe` 0.55.2.0, a tool for building and testing
lottery wheels (covering designs). It was written from the decompiled source in
`decompiled.c`, with call arguments and form layouts recovered from the executable.

## Running

    pip install -r requirements.txt     # numpy; Tk ships with Python
    python -m covermaster

Tests: `python -m pytest tests`

## The model

| Parameter | Range | Meaning |
|-----------|-------|---------|
| Pool  | pick+1 .. 99 | numbers the tickets are drawn from |
| Pick  | 3 .. 15 | numbers on each ticket |
| Match | 2 .. 14 | numbers a ticket must share with the draw to win |
| Hits  | 2 .. 15 | how many drawn numbers are assumed to fall in the pool |

The original stopped at Pick 7, Match 6 and Hits 7; the wider ranges are an
extension of this port.

A hit combination (a Hits-sized subset of the pool) is *covered* when some ticket
shares at least Match numbers with it. **Test** counts covered and uncovered
combinations out of C(Pool, Hits).

## What is ported

- Main window: cover parameters and their validation rules, ticket grid, Test,
  Test Selected, Generate, Copy All to Clipboard, Randomize.
- Generate Cover dialog:
  - *CoverMaster QScan* / *Best Play - Full Search* (the first method is titled
    QScan when Hits <= Pick and Hits != Match, as in the original): each round adds
    the first ticket, in numerical order, that covers the most uncovered combinations.
  - *Timed Random Search*: adds the best of the random tickets scored in the given
    number of seconds.
  - Stop modes *Up to req %*, *Up to max tickets*, *Either*; Auto Optimize;
    Start/STOP, Reset, Finished (keep) and Cancel (restore).
- Wheel Optimizer (Tools menu): cycles through unlocked tickets, trying every
  single-number change, until a full cycle brings no improvement.
- File menu (New, Open, Merge, Save, Save As) using the original text format: one
  ticket per line, `;` comments, ` <<` marks a locked ticket.
- Edit menu (cut, copy, paste as new / into existing, delete, select all, invert,
  lock) and Tools > Sort (numerical, on last number).

## Not ported

Printing, grid/file configuration, own numbers, memory monitor, dependency sort,
Best Play search window, quick/detailed/reduced-pool reports, charts, Transpose,
Find, and the optimizer's advanced ("heating") options.

## Differences worth knowing

- Full search gives the same tickets as the original's algorithm (same scoring,
  same first-best tie-break). The port remembers every candidate ticket's score
  and adjusts only the ones a new ticket affects, which makes high-Match problems
  fast (20/10/9/10: 4,416 tickets in about 5 seconds). When Match is low relative
  to Pick and the pool is large, a new ticket affects nearly every candidate.
  The old scores are then kept as upper limits (adding tickets never raises a
  score), and only candidates whose limit reaches the best score found so far are
  scored again, on several processor cores. 30/6/3/6 takes a few seconds, and a
  full 49/6/3/6 cover (322 tickets) about two minutes.
- The engine keeps one entry per hit combination, so generation is refused when
  that would need more than about 1.5 GB (for example Pool 99 with Hits 6). Test
  still works there, by streaming through the combinations.
- Random search and the optimizer use numpy's random generator, so their results
  differ run to run, as they do in the original.
- Tickets are edited through a dialog (double-click, Enter or Insert) rather than
  by typing in the grid; the Passes field is shown but disabled, as in the original.
