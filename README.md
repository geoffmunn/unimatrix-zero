# Unimatrix Zero 1.1.0

A Python/Tk tool for building and testing lottery wheels (covering designs). 

Originally it was entirely hand-written scripts in Python, based off a much older VB6 program I wrote.

Then I ported `CoverMaster.exe` 0.55.2.0 and it has since been changed so heavily that it is a product of  
its own: the wording follows the wheel terms below, large wheels are much faster, wheels can be built from the command line, and the symmetric, joined and reference builds are new.

AI has been extensively used to make rapid changes that I would have been unable to do by hand. In particular, Fable 5.2 has been the main LLM behind these changes.

You are welcome to take this project and extend or improve it - AI contributions are welcome as long as it doesn't degrade the existing results.

## Running

```
python -m pip install -r requirements.txt
python -m unimatrix_zero               # opens the window
```

The window needs Tk. To check for it on a desktop, run `python -m tkinter`.
If the demo window opens, Tk is working. If Python cannot find `tkinter` or
`_tkinter`, install the Tk support package for your Python distribution.

To run the tests, install pytest in the same environment:

```
python -m pip install pytest
python -m pytest tests
```

### Command line

```
python -m unimatrix_zero RANGE LINE_LENGTH GUARANTEE PICKED [--symmetric] [--optimise]
```

For example `python -m unimatrix_zero 10 6 4 4 --optimise`. The wheel is built with
full search and saved in `results`, in the same layout as the earlier Unimatrix
Zero results: a header, one numbered line per wheel line with the cover reached
so far, the line count and the time taken (in hours, minutes and seconds).

Where lines with no number in common make a complete wheel that no wheel can
be smaller than, a new build is those lines and nothing is searched for,
whatever options are given. 30/10/2/20 is two lines, 1 to 10 and 11 to 20: at
most ten of the twenty numbers picked are on neither, so one line has five.
This also builds wheels that are too large for full search, as that one is;
its coverage report takes about six minutes (`--no-report` leaves it out).

A wheel with lines of two numbers (Line length 2, so Guarantee 2) is built the
same way, at once and with nothing searched for: the numbers are put in
Picked - 1 groups, as near to equal as can be, and the lines are every two
numbers within a group. 9/2/2/4 is the nine pairs within 1 to 3, 4 to 6 and 7
to 9: of four numbers picked, two are in the same group. No wheel has fewer
lines (Turán's theorem), and that count is the one the coverage report gives as
the fewest possible.

The file is named after the wheel and its line count, two digits a number, in
the order Range, Line length, Guarantee, Picked - `results/10,06,04,04=20.txt`
for the example, and `20,10,09,10=3080.txt` for 20 10 9 10 with 3080 lines. A
smaller wheel found later is saved under its own count beside the earlier one,
which is kept, and the smallest wheel saved is the one `--optimise`,
`--symmetric` and `--report` work on. A file of nothing but lines of numbers
can be put there under such a name and is read too, as is a
`Wheel 10 6 4 4.txt` saved by an earlier version when nothing else is saved for
those numbers.

The wheels to keep can be sorted into folders by range inside the results
directory: `results/v=10` for every wheel on 10 numbers, `results/v=9`, and so
on. Such a folder holds the one wheel kept for each set of numbers, the best
this program has made; `results` itself is for everything else - wheels not
moved into a folder yet, trials, and wheels saved for comparison.

- **Reading.** The wheels in these folders are found as those in `results`
  itself are, by every command that reads a saved wheel: the one for the
  numbers asked for, and the smaller wheels a wheel is put together from
  (`--parts`, `--auto`, `--join`, the planner). A smaller wheel that is kept
  in such a folder is drawn on and not built again. Of all the wheels saved
  for the same numbers the smallest is the one used, and of two as small the
  one kept. `results/reference` can be sorted the same way.
- **Saving.** A wheel with fewer lines than the one kept takes its place: it
  is saved in that folder and the file it replaces is removed, so the folder
  still holds one wheel for those numbers. Any other wheel is saved in
  `results` itself and the wheel kept is left as it is: a wheel no smaller
  (one built again with `--overwrite`, say), and a wheel with none kept for
  its numbers - move that one into its folder yourself to keep it.
- A wheel that came from a reference wheel (`--reference`, or a wheel put
  together from smaller wheels in `results/reference`) is not this program's
  own work and never takes the place of a wheel kept; it is saved in `results`.
- A run that finds nothing smaller than the wheel kept is noted in its file,
  as for any saved wheel.

One other folder is looked in: `results/scouted`, where `--parts` saves the small
wheels it builds quickly to plan with (see From smaller wheels). They are wheels to
plan and build with, not the wheels saved for their numbers.

| Option | Effect |
|--------|--------|
| `--auto` | Choose the steps from what is saved and run them in turn, keeping the smallest wheel (see Which command to use). |
| `--optimise` (or `--optimize`) | After building the wheel, try to make it smaller (see below). Slower, usually fewer lines. If the wheel is already saved, that wheel is made smaller instead of being built again. |
| `--optimise-attempts COUNT` | How many attempts in a row must fail before `--optimise` stops (default 10). More gives smaller, more even results; 1 is quickest. |
| `--optimise-seconds SECONDS` | How long each attempt of `--optimise` to do without more lines may take (default 30). |
| `--swap` | After building the wheel (and after `--optimise`, if both are given), try to make it smaller by swapping whole lines (see Swapping whole lines). If the wheel is already saved, that wheel is made smaller. |
| `--swap-effort AMOUNT` | How much work each search of `--swap` does (default 1, about 20 minutes on eight free cores whatever the wheel). The work is counted, not timed. |
| `--swap-heat HEAT` | Run every search of `--swap` at this heat, with different seeds, instead of at the heats worked out from the wheel. |
| `--weighted` | After building the wheel (after `--optimise` and before `--swap`, if those are given), try to make it smaller with the weighted searches (see Weighted searches). If the wheel is already saved, that wheel is made smaller. |
| `--weighted-effort AMOUNT` | How much work each search of `--weighted` may do (default 1). The work is counted, not timed; a search that stops finding anything stops early. |
| `--symmetric` | Build the wheel twice and keep the smaller: by way of a symmetric wheel (see below), and with full search as usual. Much smaller wheels where a layout suits the numbers. If the wheel is already saved and Range is twice Line length and twice Picked, that wheel is polished instead (see below). |
| `--symmetric-seconds SECONDS` | How long each stage of `--symmetric`, and each round of polishing, may take (default 300); every layout is tried for a tenth of this first. |
| `--coded` | Build the wheel in blocks of four from coded pairs (see Coded builds): for wheels where a line has to be among the numbers drawn (Guarantee equal to Line length), Range is a whole number of blocks of four and a line takes two numbers from every block but one, such as 24/10/10/16. |
| `--coded-tries COUNT` | With `--coded`: build this many wheels, from the seeds `--seed`, `--seed` + 1 and so on, side by side, and keep the smallest (default 1). |
| `--lonely` | Build the wheel by full search with the lonely draws weighted up (see Lonely draws first): for wheels where Line length equals Picked and Guarantee is smaller, such as 22/10/8/10. A few lines in a hundred fewer than full search; several times as long. |
| `--families` | Build the wheel a family of lines at a time (see Families of lines): for wheels where a line has to be among the numbers drawn (Guarantee equal to Line length) and Range is 31 at most, however many draws there are, such as 30/10/10/15. `--auto` does this as well where it applies. |
| `--parts` | Build the wheel from smaller wheels on separate groups of its numbers (see From smaller wheels): the best split is planned, the smaller wheels that carry most of the lines are built with `--symmetric` and `--weighted` and saved, and the wheel is put together from them. `--auto` does this as well as its direct build. |
| `--layers` | Build the wheel a layer at a time (see A layer at a time): for wheels where a line has to be among the numbers drawn (Guarantee equal to Line length) and most of the numbers are drawn, such as 19/10/10/14. It starts from a wheel on fewer numbers - built the same way and saved, or one already saved - and adds lines that cover only what that wheel leaves. |
| `--plane` | Build the wheel a layer at a time from the wheel on 25 numbers (see Lines from a plane): for wheels with lines of ten that have to be among the numbers drawn (Guarantee equal to Line length) and a Range of 30 or more, such as 30/10/10/18. The lines with two of the added numbers are chosen from the eights of the projective plane of 21 points, and a search adds the few lines still needed. |
| `--lonely-power POWER` | With `--lonely`: how steeply a draw's weight rises as the uncovered draws around it get fewer (default 1.5; 0 is plain full search). |
| `--seed NUMBER` | The seed of the random choices of `--symmetric`, `--coded`, `--weighted` and `--swap` (default 2). The same seed gives the same wheel every time; another seed gives another wheel. |
| `--overwrite` | Build the wheel again even if one is already saved (otherwise nothing is built). A wheel saved with the same line count is replaced; others are kept. |
| `--restart` | Start again from nothing even if an unfinished build of this wheel was saved (see below). |
| `--report` | Build nothing: add a coverage report to the wheel already saved for these numbers, replacing any report it has. |
| `--no-report` | Save a new wheel without a coverage report. |
| `--results DIRECTORY` | Save somewhere other than `results`. Saved wheels are read from the directory and from the folders in it named for a range (`v=10`); a wheel smaller than the one kept in such a folder takes its place there. |

### Which command to use

If you do not want to choose, use `--auto`:

```
python -m unimatrix_zero 20 10 8 11 --auto
```

It looks at what is there and says what it chose:

| What is there | What `--auto` does |
|---------------|--------------------|
| A reference wheel in `results/reference`, and no saved wheel as small | Starts from the reference (`--reference`) |
| A saved wheel (and no smaller reference) | Starts from that wheel |
| An unfinished build | Continues it |
| Nothing, and the wheel has the shape for `--coded` (24/10/10/16) | Builds with `--coded` |
| Nothing | Builds with `--symmetric` (which builds with full search too and keeps the smaller) |

In every case it then puts the wheel together from smaller wheels as well
(`--parts`), and where `--lonely` applies (Line length equal to Picked, and a
smaller Guarantee) builds it that way too, and where `--families` applies
(Guarantee equal to Line length, Range 31 at most) that way as well, and where
`--layers` applies (Guarantee equal to Line length, and the wheels below go
down to a single line) a layer at a time too, keeps the
smallest, and goes on to `--optimise`, then `--weighted`, then `--swap`. The
lonely-draws-first build and the build from families of lines give the same
wheel every time, so each is noted on the wheel's record and not run again for
a wheel that has it there; the first can take hours for a large wheel (about
ten for 30/10/8/10), the second most of an hour (30/10/10/15). The build a
layer at a time is noted with the wheel below it started from, and run again
only when a smaller wheel below has been saved since; it takes seconds for a
small wheel and over an hour for 30/10/10/19. A wheel with
more draws than the machine can keep track of (40/10/10/20) is put together
from smaller wheels and nothing else is tried (see Wheels too large to
search). A wheel with as few lines as any wheel can
have (the "fewest possible" of the coverage report) is finished there: the
steps that could only look for a smaller one are left out.

Every step keeps the smallest wheel so far, so a step that finds nothing costs
time and never lines. Run again, it carries on from the wheel it saved. The
options for how long each step may take (`--optimise-seconds`,
`--symmetric-seconds`, `--swap-effort` and the rest) still apply, and
`--symmetric`, `--reference` or `--join` given with `--auto` choose the start
yourself. `--symmetric-pairs` is left at its default: raise it only when a run
says a stage was passed over as too large.

The rest of this section is for choosing the steps by hand.

For 20/10/9/10, and any wheel where Range is twice Line length and twice
Picked, `--symmetric` on its own is the command to use:

```
python -m unimatrix_zero 20 10 9 10 --symmetric
```

It gives 3076 lines, the same 3076 every time. `--optimise` is not needed with
it: it works a line at a time and has found nothing smaller on a wheel built
this way (tried on one of 3104 lines), so it only adds time. If a wheel for
these numbers is already saved in `results`, add `--overwrite` to build from
nothing; without it the smallest saved wheel is polished instead of a new one
being built.

The same command gives the smallest wheels known for 20/10/8/10 and 20/10/7/10,
192 and 30 lines, the same wheel every time:

```
python -m unimatrix_zero 20 10 8 10 --symmetric
python -m unimatrix_zero 20 10 7 10 --symmetric
```

These two are not found by symmetry but by the two constructions that
`--symmetric` tries first where a line and what is picked are both half of the
numbers (see Wheels that are constructed, below).

It is also the command for 20/10/10/11, where every 11 numbers picked have to
have a whole line among them:

```
python -m unimatrix_zero 20 10 10 11 --symmetric
```

It gives 21470 lines, the same every time, 524 fewer than the 21994 that was
the smallest known (full search gives 26212). The wheel is found by
symmetry alone: a ring of 19 numbers with one number outside (see Symmetric
builds, step 1).

For other wheels use `--optimise`, and add `--symmetric` to see whether a
layout suits the numbers - it keeps the smaller of the symmetric wheel and the
full-search one, so it costs time and never lines:

```
python -m unimatrix_zero 22 7 5 7 --optimise
python -m unimatrix_zero 22 7 5 7 --symmetric --optimise
```

What `--symmetric` does, in short (the details are under Symmetric builds):

1. It lays the numbers out in grids, blocks or rings, tries each layout

   briefly, and builds the smallest wheel that stays the same under the best
    layout's shifts (20/10/9/10: 3276 lines).
2. It gives up the shifts a few at a time, so that lines only the symmetry was

   asking for can go. The part of the wheel that never changes is frozen and
    the rest is worked on alone (3140, 3112, then 3090 lines).
3. It polishes what is left twice over, from the same wheel with two different

   seeds, and keeps the smaller result (3080 and 3076 lines).
4. It builds the wheel with full search as well (4416 lines) and saves the

   smaller of the two, as `results/20,10,09,10=3076.txt`.

Every random choice comes from a seed and the work is counted, not timed, so
the same command gives the same wheel on any machine. The line count does
depend on the seed: the default was chosen because it finds the smaller wheel
in step 2, and other seeds usually end some lines higher. The smallest wheel
known here, 3074 lines, came from an experiment by hand and is saved in
`results`; no build from nothing has reached it.

### Making a wheel smaller

Full search adds the best line it can find each time, which rarely gives the
smallest wheel. `--optimise` then works on the finished wheel:

1. lines the wheel is just as complete without are dropped;
2. lines are taken out, and the numbers on the remaining lines are

   rearranged by simulated annealing until everything is covered again.
    Annealing sometimes accepts a change for the worse, which lets it get out of
    dead ends. Half of the changes it tries are
    aimed: it takes a combination that is still uncovered, finds a line that
    already has several of its numbers, and swaps in one more. The rest are
    random. Without the aimed changes a large wheel hardly ever gets repaired,
    because a random change rarely touches the few combinations left;
3. step 2 repeats, starting with one line and taking out twice as many after

   every success (1, 2, 4, ...), so a wheel with a lot to lose loses it quickly.
    After a failure within `--optimise-seconds` it tries half as many and stops
    increasing; it ends when `--optimise-attempts` attempts in a row (10 unless
    you say otherwise) have failed to do without a single line, or the wheel
    reaches the fewest lines any wheel could have.

The search is random, so two runs rarely end with the same wheel. Stopping at the
first failure makes the size largely a matter of luck: runs of 20/6/5/6 ended
anywhere from 1005 to 1018 lines. With ten failures allowed, four runs ended at
1007, 1010, 1010 and 1010 - at the cost of taking about three times as long, the
last five minutes of which are the ten attempts that fail. `--optimise-attempts 1`
gives the quick, uneven behaviour.

If the wheel is already saved in `results`, `--optimise` does not build it again:
it starts from the smallest saved wheel and, if it finds a smaller one, saves
that as a new file, so a wheel can be given more time whenever you like (`--overwrite` builds it
again from nothing). Ctrl+C while optimising stops and saves the smallest wheel
found so far.

Every optimise run is recorded at the end of the wheel in its results file - what
it started from and reached, how long it took and its settings - including runs
that found nothing smaller, so you can see what has already been tried:

```
Optimisation runs:
  1: 1041 to 1010 lines in 11 minutes, 58 seconds (30 seconds per attempt, stop after 10 failed attempts)
  2: 1010 to 1010 lines in 10 minutes, 2 seconds (60 seconds per attempt, stop after 10 failed attempts)
```

Below that the file records the commands that made the wheel, each exactly as
it was typed and with the version it ran under, in the order they ran - so the
wheel can be built again from the file alone:

```
Commands (the version each ran under in brackets):
  1: [1.0.0] python -m unimatrix_zero 24 10 10 16 --coded --coded-tries 16 --seed 1 --weighted
  2: [1.1.0] python -m unimatrix_zero 24 10 10 16 --report
```

A later run on the saved wheel (`--optimise`, `--weighted`, `--swap`,
`--report`) adds its command to the list. `--results` is left out of the
record: it says where on one machine, not how. A wheel made by `compose` lists
the commands recorded in the saved wheels it draws on, then its own, which
together are the whole recipe; a saved wheel with no record (one built before
this was added, or a file of bare lines) is named in the list instead.

 The annealing runs in compiled loops when numba is installed.

For example 10/6/4/4 comes out of full search with 23 lines and is reduced to 20,
the true minimum, and 22/7/5/7 goes from 276 lines to about 270. The result is always a complete wheel, but it differs from run
to run, and more seconds per attempt can find smaller wheels.

### Swapping whole lines

`--swap` is a second way of making a complete wheel smaller, and reaches
wheels `--optimise` does not: 20/10/8/11 comes out of `--optimise` with 83
lines, which neither more time nor `--symmetric` improves, and `--swap` takes
it to 68.

```
python -m unimatrix_zero 20 10 8 11 --swap
```

It differs from `--optimise` in three ways:

1. A change swaps a whole line, not one number. A combination that is still
   uncovered is picked and a new line is drawn from all the lines that would
   cover it; the line that goes is the least needed of three picked at random.
2. The heat stays the same from start to finish. At the right heat a wheel
   wanders for a long while with one or two lines fewer, and then falls into a
   regular arrangement that many lines come out of within seconds (20/10/8/11
   goes from 80 lines to 68 that way). A search that cools has usually set
   before that happens.
3. The right heat depends on the wheel, and a little too cool or too hot finds
   nothing. So eight searches run side by side, at 0.5 to 2 times a heat worked
   out from the wheel (the average number of combinations that only one line
   covers, divided by 50), and the smallest wheel any of them finds is kept.
   The run prints the heats and what each search reached.

Whenever everything is covered the least needed line is taken out and the
search goes on from where it is. Every random choice comes from `--seed` and
the work is counted, not timed (`--swap-effort`), so the same command gives the
same wheel on any machine. Where one heat is seen to be the one that works,
`--swap-heat` runs all eight searches at it with different seeds. It needs
numba.

A wheel that is already regular gains nothing: the reference wheels of
20/10/9/11 (789 lines), 20/10/10/15 (96) and 30/10/8/10 (15516) lose no line to
it.

### Weighted searches

`--weighted` is a third way of making a complete wheel smaller. Where `--swap`
looks at three lines to find one to take out and needs a heat that suits the
wheel, these searches know for every line exactly how much it is needed (the
combinations only that line covers) and always take out the least needed one.
In place of heat they weigh combinations: one that stays uncovered weighs more
with every step, and the line put in is the one that covers the most weight
among the lines through an uncovered combination.

```
python -m unimatrix_zero 16 10 9 11 --symmetric --weighted
```

Eight searches run side by side, of two kinds and with different seeds. One
kind always makes the step, which suits wheels where every line is needed for
a good share of what it covers; the other makes it only when nothing is lost,
which suits large, loosely packed wheels. The smallest wheel any of them finds
is kept. The work is counted, not timed (`--weighted-effort`), and every random
choice comes from `--seed`, so the same command gives the same wheel on any
machine. It needs numba.

It is quick where it works at all: 20/10/8/11 goes from 83 lines to 68 in
seconds, 14/10/9/10 from the symmetric build comes to 42 lines and 16/10/9/11
to 52. Those two, on separate numbers, make 30/10/9/20 in 94 lines:

```
python -m unimatrix_zero 14 10 9 10 --symmetric --symmetric-seconds 20 --weighted
python -m unimatrix_zero 16 10 9 11 --symmetric --weighted
python -m unimatrix_zero.compose 30 10 9 20 --no-reference
```

### Symmetric builds

Full search and `--optimise` work a line at a time and never find the regular
structure that the smallest known wheels have: on 20/10/9/10 they stop at about
4240 lines, where a wheel of 3114 was known. `--symmetric` looks for that
structure directly:

1. The numbers are laid out in a pattern - square grids (3 x 3, 2 x 2, 4 x 4,

   5 x 5, as many as fit), blocks of four, or rings - and the wheel is required
    to stay the same when a grid is shifted along its rows or columns, the
    numbers of a block are swapped in pairs (in every block at once, in one
    block separately from the others, or in each block separately), the blocks
    of four change places with each other (in any order, with or without the
    pairs being swapped as well; or, with five blocks or more, in fewer ways:
    every block moving on one, or each going to twice its place), or a ring is
    turned. Where one less than Range is a prime number there is one layout
    more: a ring of all the numbers but one, with that one outside. The ring is
    turned, every place goes to so many times itself, and the whole is turned
    inside out (place x goes to -1/x, counting round the ring, with the number
    outside standing in for the place that has none). Twenty numbers change
    places in 3420 ways like this, and 20/10/10/11 is left with 74 groups of
    lines to choose from, for 52 groups of combinations; the smallest wheel
    they allow has 21470 lines, and the build finds it in the first seconds.
    Relaxing the symmetry afterwards, and `--optimise`, find nothing smaller.
    Two layouts more come last. Where Range divides by four: one ring of all
    the numbers, in which opposite numbers also change places, along a quarter
    of the ring at a time (sixteen numbers change places in 256 ways;
    16/6/6/8 comes to 448 lines, the smallest known). And with twelve numbers
    or more: two sixes that move together. Six numbers can be split into
    three pairs in fifteen ways, and those splits fall into six sets of five
    that use every pair once; rearranging the six numbers rearranges the six
    sets differently, and the second six stand for the sets (360 ways;
    14/6/6/7 comes to 471 lines, the smallest known).
    Lines
    then come in whole groups (a line and everything the shifts turn it into),
    which makes the problem hundreds of times smaller: 20/10/9/10 has 184756
    combinations to cover, but only 1354 groups of them with its numbers in two
    3 x 3 grids. When Range is twice Line length and twice Picked, swapping every
    line for the numbers not on it is used as a symmetry as well.
2. Each layout is tried for a tenth of `--symmetric-seconds`, by annealing over

   whole groups of lines (a group is put in or taken out, at a cost of its lines
    against the combinations it covers). The layout with the smallest wheel is
    kept and given the full time. It is then built again from nothing thirty
    times, briefly, at temperatures from the usual one down to a tenth of it,
    and the smallest wheel of all is taken: how hot is best depends on the
    wheel, and some layouts give a much smaller wheel when annealed cooler.
    It is also built from its smaller groups of lines alone, with the largest
    size of group left out and then the two largest. The lines of a small
    group have a symmetry of their own, and some wheels are made of nothing
    else; the search rarely finds those while the large groups, which far
    outnumber the small, are there to be tried. (The layouts added most
    recently, the blocks that change places, are tried this way too.)
3. The symmetry is then relaxed in stages: half of the shifts are given up each

   time, and the search carries on from the wheel it has, which lets it drop
    lines that only the symmetry was asking for.
4. Where the complement is a symmetry (see 1), step 3 is done more carefully,

   by ten searches at once, each on a processor core of its own, in rounds of
    `--symmetric-seconds`. After a round that found a smaller wheel every search
    moves on to it; otherwise each carries on from where it was.
   - Half of the shifts are given up, as in step 3. Most of the wheel comes
   through this unchanged - on 20/10/9/10, 2376 of the 3276 lines, the same
   ones in every search. The lines that no search has changed are then
   *frozen*, and the symmetric wheel is relaxed again with
   only the rest to work on: a far smaller problem, which gets further.
   - With two shifts left, each is tried on its own by half of the searches and
   the one that gives the smaller wheel is kept.
   - Finally the wheel is polished in complement pairs, twice over at once:
   two polishes, each with ten searches and a seed of its own, start from
   the same wheel, and the smaller of the two wheels is kept, because where
   one polish ends is partly luck. In a polish a line and its
   complement are taken out and the rest are rearranged, a number at a time,
   until everything is covered again. The frozen lines stay frozen, which
   lets this be done at a temperature that would shake a whole wheel apart
   and is what gets the last lines out. When three rounds in a row have
   found nothing, the frozen lines are let go of for a last round or so.

The symmetric build is seeded, and its work is counted, not timed: the same
command gives the same wheel every time, on a faster or slower machine too
(`--symmetric-seconds` is how long a stage takes on the machine it was measured
on). `--seed NUMBER` gives another wheel, which can be some lines smaller or
larger - see the figures below.

If the wheel is already saved, and Range is twice Line length and twice Picked,
`--symmetric` does not build it again: the saved wheel is polished in complement
pairs, with its symmetric lines frozen at first as in a build (the lines that
are there together with everything a layout makes of them, under the layout
that gives the most), and a smaller wheel, if one is found, is saved as a new
file; if none is, the run is added to the record in the file. Ctrl+C keeps the smallest wheel found so
far, and the same command carries on from it. A wheel that was not built in
complement pairs (one from full search or `--optimise`) first has the complement
of every line added, so it starts out larger and polishing may not win that
back.

Whether this helps depends on a layout suiting the numbers; where none does,
the result can be larger than full search gives. So `--symmetric` builds the
wheel with full search as well, after the symmetric build, prints the line
count of each and keeps the smaller wheel (the symmetric one if they are the
same size). `--optimise` then works on the wheel that was kept.

The layouts tried and their line counts are printed as it goes. On 20/10/9/10
the symmetric build with the default settings gives 3076 lines, and gives the
same 3076 lines every time it is run: the stages go 3276, 3140, 3112 and 3090,
and the two polishes then end at 3080 and 3076. That is with the default seed.
Another seed gives another wheel, which is also the same every time but is
usually larger (before there were two polishes, seed 1 gave 3098 lines and
seed 3 about 3120), because only some builds find the smaller wheel when
relaxing. The polish wants twenty processor cores; with fewer it takes longer
and gives the same wheel. Full search then takes about 30 minutes and gives
4416. Two of these builds run side by side on a 22-core machine took 3 hours
40 minutes each, full search included; one alone has not been timed.
`--optimise`, in the same command or later, works on whichever wheel was kept.

Where fewer numbers have to be right the blocks that change places are what
helps. On 20/10/8/10 full search gives 327 lines (318 after `--optimise`) and
the grids 344. With 5 blocks of 4 in any order and the pairs swapped in all at
once the smallest wheel there can be is 232 lines (checked with an integer
programming solver), and the build finds it. The symmetric part of
`--symmetric` keeps 5 blocks of 4 turned and stepped, with the pairs swapped in
all at once, and gives 212 lines, the same every time - again the fewest that
symmetry allows. All 212 are in groups of 40 lines or fewer, where most groups
have 160, so it is found when the wheel is built from the smaller groups alone.
The later stages do nothing for this wheel: relaxing finds nothing smaller, and
with only the complement left it is too large to polish, which the build says
when it gets there. The wheel the command gives is smaller still, 192 lines,
because the one that is constructed (below) is kept in its place.

#### Wheels that are constructed

Before the layouts are tried, `--symmetric` makes the wheel in two other ways
where it can, and at the end keeps the smallest wheel of all (the symmetric one
if it is as small as any). Both are for wheels in which a line and what is
picked are half of the numbers, and both are how the smallest wheels known for
20/10/7/10 and 20/10/8/10 turn out to be made up.

*Halves of a grid.* Take 16 points, one for every way of answering four yes/no
questions. A half is the points that give an even number of yeses (or an odd
number) to some of the questions: there are 30 halves, 8 points each, every
half has its other half, and any two points are together in 7 of them. To get
20 numbers, two of the points are made into three numbers each: a line that has
the point gets the first two of them, a line that has not gets the third. That
is 30 lines of 10. On 20/10/6/10 they cover everything as they are (a smaller
grid does it in 14). On 20/10/7/10 they leave 2352 of the 184756 combinations
uncovered, and the wheel is *mended*: one number of a line is swapped for
another, its complement following, with the temperature falling, until nothing
is uncovered. Ten seeded searches do this from the same start and the first of
them to finish gives the wheel: 30 lines, in about five minutes. It is tried
for grids of 4, 8, 16... points, smallest first, and mending is only tried
where at most 3% is uncovered.

*Blocks of four.* The numbers are put in an odd number of blocks of four, each
block two pairs. Some lines are always in the wheel: every line made of whole
blocks and one pair of another block (60 of them for 20 numbers), and every
line made of one pair from each block with the second pair taken an even number
of times (16). The rest are chosen from the lines that have one number of each
pair of every block, 1024 instead of 184756, and only 25984 different
combinations are left for them to cover - small enough to search without any
symmetry. Ten seeded searches each hold a number of these lines, picked at
random to begin with (118 to 128 of them), and swap one for another while the
temperature falls; when everything is covered the lines that are not needed are
taken out, then one more, and the search goes on. On 20/10/8/10 the sets that
cover everything turn out to need exactly 116 of their lines, which with the 76
makes 192. Neither 115, nor leaving the 16 to the search as well, has given
anything smaller. Where the lines to choose from cannot cover what is left, as
on 20/10/9/10, this is found out in a few seconds and the build goes on without
it.

Both are seeded and counted like the rest, so the same command gives the same
wheel. The symmetric build and full search still follow (212 and 327 lines on
20/10/8/10), which is most of the time the command takes.

The symmetric search needs every possible line and every picked combination to
be listed, so it refuses wheels with more than 40 million of either; the
wheel is then built with full search only. 30/10/9/10, with 30 million, is
within that: working out the groups takes a minute or two for each layout and
a few gigabytes of memory, and a layout whose symmetry is too small to bring
such a wheel down to size is passed over without being named. The two
constructions keep to wheels of three million combinations or fewer.

How far a symmetry has to bring a wheel down is a second limit: a group of
lines covers so many groups of combinations, and a layout, or a stage of
relaxing, that leaves more than 60 million such pairs is passed over (a search
that runs out of memory is passed over in the same way). On a machine with
plenty of memory `--symmetric-pairs` raises it, in millions, at 8 bytes a pair:

```
python -m unimatrix_zero 30 10 9 10 --symmetric --symmetric-pairs 250
```

With 60 the symmetric build of 30/10/9/10 keeps a ring of 29 with a number
outside, comes to 454314 lines, and is not relaxed; 250 is enough for the stage
that relaxes it to the ring being turned only. Another limit can change which
layouts are tried, and so which wheel a seed gives. A
symmetric build is not continued
after being stopped, but the smallest complete wheel it had found is kept (also
if it is the full search that is stopped), and running the command again
finishes with that wheel.

### Coded builds

Some wheels where a line has to be among the numbers drawn (Guarantee equal to
Line length) are far smaller than any search here finds: 24/10/10/16 comes out
of full search with about 1000 lines and out of `--symmetric` with 912, and a
wheel of 590 is known. Those wheels are put together, not found. `--coded`
puts one together the same way:

```
python -m unimatrix_zero 24 10 10 16 --coded --coded-tries 16 --seed 1 --weighted
```

The numbers are taken in blocks of four. A block can be split into two pairs
in three ways, and most lines of the wheel leave one block out and take one
pair from each of the others. Such a line is a word (which split, block by
block) and a side for each block (which pair of the split), and the lines come
sixteen at a time: one word, with every choice of sides that has an even (or an
odd) number of second pairs. This works because of what a draw leaves of a
block: with one number missing, one pair of each split is still whole, so the
side is forced and the split is free; with a pair missing, both are forced;
with nothing missing, both are free, which lets the count of second pairs come
out right. Three words that differ in every block, for each block left out,
meet every forced split.

1. The coded lines are chosen block by block to leave the fewest draws
   uncovered, round and round until no choice changes (24/10/10/16: 288 lines
   cover 81% of the draws).
2. The rest is finished off greedily, the line that covers the most each time,
   counted exactly over every line there is. A draw that holds a block whole
   counts five times: those are covered first, by lines that hold whole blocks,
   and the lines chosen for them cover many of the others on the way. Of lines
   that cover as much the first in order is taken. Counted evenly, or with
   equals taken at random, the wheel is a tenth larger.
3. Lines that nothing depends on any more are dropped.
4. Where a line can be whole blocks and two numbers more (24/10/10/16: two
   blocks and a pair), those lines are chosen again, one set of whole blocks at
   a time: they are taken out, and the draws left uncovered, all of which hold
   those blocks whole, are covered by as few pairs of the other numbers as 300
   greedy tries find. Stage 2 does not solve that small problem well: about 154
   such lines come down to about 144. Then stage 3 again.

The size depends on where stage 1 starts (24/10/10/16: 587 to 800 lines over
sixteen seeds), so `--coded-tries` builds several wheels from consecutive
seeds, side by side, and keeps the smallest. It needs numba, and applies only
where the wheel has this shape (Range a whole number of blocks of four, three
at least, and Line length two for every block but one); otherwise the wheel is
built with full search.

The command above gives 587 lines from the build, and the weighted searches
take it to 576. With four small wheels it makes 30/10/10/20 in 855 lines (869
is the smallest known to us), put together by `compose` (see Wheels too large
to search):

```
python -m unimatrix_zero 24 10 10 16 --coded --coded-tries 16 --seed 1 --weighted
python -m unimatrix_zero 7 4 4 5 --weighted
python -m unimatrix_zero 9 4 4 6 --weighted
python -m unimatrix_zero 12 6 6 8 --weighted
python -m unimatrix_zero 8 4 4 5 --symmetric --symmetric-seconds 10 --weighted
python -m unimatrix_zero.compose 30 10 10 20 --no-reference --report
```

`--report` on the last command adds the coverage report to the saved wheel,
as a built wheel has (all 30,045,015 draws are checked; a few minutes).

### Lonely draws first

Full search takes, every time, the line that covers the most draws not yet
covered. The end of such a build is poor: once nineteen draws in twenty are
covered the rest lie scattered, and each costs nearly a line of its own. In
30/10/8/10 the last hundredth of the draws takes a third of the lines.

`--lonely` is the same search with one change. A draw not yet covered counts
for more the fewer uncovered draws there are around it (the draws that share
at least Guarantee numbers with it): those are the draws that will be dear
later. The line taken is the first that covers the most weight, so lines that
mop up the edges of what is covered are preferred, and what is left stays in
clumps a line can still cover many of.

```
python -m unimatrix_zero 22 10 8 10 --lonely
```

| Wheel | Full search | `--lonely` |
| --- | --- | --- |
| 22/10/8/10 | 838 | 811 |
| 24/10/8/10 | 1966 | 1923 |
| 26/10/8/10 | 4261 | 4211 (power 1) |
| 30/10/8/10 | 16553 | 16286 |

The gain depends on the power: 30/10/8/10 comes to 16286 lines at the default
1.5 and to 16501 at 2. The 30-number build takes some hours, and `--weighted`
afterwards takes it to 16284 (`results/30,10,08,10=16284.txt`).

It applies where Line length equals Picked and Guarantee is smaller, needs
numba, keeps 46 bytes for every draw there is (30/10/8/10: 1.4 GB), and takes
several times as long as full search. Nothing in it is random. The wheel can
be made smaller afterwards with `--weighted` like any other.

### Families of lines

30/10/10/15 has 155 million draws and 30 million possible lines: too many for
the symmetric build to tabulate, and full search leaves it at 55,668 lines.
`--families` builds such a wheel out of whole families of lines.

The numbers are laid out as a ring of the largest prime the Range holds (29
for a Range of 30), with the numbers left over standing still. The ring can be
turned, every number moved on by one, and multiplied, every number x moved to
a times x counted round the ring: 29 x 28 = 812 ways in all. Lines that turn
and multiply into one another are a family, and so are draws, and a wheel made
of whole families covers whole families of draws. So the search is among 37,110
families of lines and 191,280 families of draws, not among millions.

Families are taken one at a time, each the one that covers the most for every
line in it. As in `--lonely`, a family of draws not yet covered counts for more
the less there is still uncovered around it, so the draws that would be left
scattered at the end are covered on the way. How steeply is a power; the size
of the wheel jumps about by a family or two from one power to the next, so the
wheel is built once for each of eight powers and the smallest is kept. Families
that turn out not to be needed are dropped at the end.

Then it is all done again with half the ways: the ring multiplied only by every
second of its multipliers (406 ways for a ring of 29). That gives twice as many
families, each half the size, so a finer choice, and the smallest wheel of both
is the one kept.

```
python -m unimatrix_zero 30 10 10 15 --families
```

| 30/10/10/15, power | 0 | 2 | 3 | 3.5 | 4.5 | 5 | 5.5 | 6.5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 812 ways | 56637 | 55825 | 55622 | 55419 | 55216 | 55216 | 55216 | 55013 |
| 406 ways | 56434 | 55622 | 55622 | 54810 | 55216 | 55622 | 55013 | 56028 |

It applies where Guarantee equals Line length, fewer numbers are in a line
than are picked, and Range is from 5 to 31; it needs numba and a few gigabytes
for the 30-number wheel (about 7; the second pass is left out where its tables
would not fit), and is refused where the tables of the first would not fit. Nothing in it is random. On small wheels the families are too coarse to
do well (16/6/6/8: 611 lines) and the other builds are better; `--auto` tries
it and keeps whichever wheel is smallest.

### From smaller wheels

Some wheels are best not built whole. Take 30/6/6/14: fourteen numbers drawn
from thirty put at least seven among the numbers 1 to 14 or at least eight
among 15 to 30, so a 14/6/6/7 wheel on the first group beside a 16/6/6/8 wheel
on the second is a complete wheel. A direct build comes to about 1500 lines;
the two smaller wheels come to 471 and 448, and 919 together, the smallest
known.

```
python -m unimatrix_zero 30 6 6 14 --parts
```

`--parts` plans the split that gives the fewest lines (the same plan as
`python -m unimatrix_zero.compose ... --plan`, see Wheels too large to search;
only wheels this program built are drawn on), builds the smaller wheels that
carry most of the lines - each with `--symmetric` and `--weighted`, with a
tenth of `--symmetric-seconds` for a stage - saves them in the results
directory, plans again, and puts the wheel together. The wheel is complete by
the way it is put together, and `--optimise`, `--weighted` and `--swap` can
follow as after any build. A smaller wheel is built only if at least 15% of
the lines pass through it and it has no more than three million draws; one
that is already saved is used as it is, so building a part better by hand and
running `--parts --overwrite` again gives a smaller wheel.

`--auto` does this for a new wheel as well as its direct build, and keeps the
smaller of the two.

The plan can only count on wheels that are saved, and for a wheel that is not
it guesses high, so a split nobody has built the parts of is never chosen.
For a wheel with more than 100,000 draws `--parts` therefore scouts first: it
plans as if every wheel not yet saved had the fewest lines it could have,
builds the wheels that plan leans on quickly (`--weighted --weighted-effort
0.001`, a few seconds each), saves them in `results/scouted`, and plans again
until the plan leans on nothing unbuilt. The wheels the final plan uses are
then built properly, as above. 30/10/8/20 comes to 13 lines this way: the
numbers 1 to 14 with a 14/10/8/10 wheel of 5 lines and 15 to 30 with a
16/10/8/11 wheel of 8, a split that is only found once those two have been
built.

### A layer at a time

Where a line has to be among the numbers drawn (Guarantee equal to Line
length) and most of the numbers are drawn, a wheel on fewer numbers is most
of the wheel already. Take 23/10/10/15 and a 19/10/10/14 wheel on the numbers
1 to 19. A draw of fifteen with none or one of the numbers 20 to 23 has
fourteen among 1 to 19, and so a line. A draw with two of them has thirteen
among 1 to 19; for each pair, lines with the pair and eight numbers from 1 to
19 are searched that cover the thirteens holding no line yet. Then lines with
three of the four and seven more, for what the lines so far leave, and lines
with all four and six more.

```
python -m unimatrix_zero 19 10 10 14 --layers
```

`--layers` builds the wheel below first, the same way, down to a single line
(11/10/10/11: all eleven numbers are drawn), and saves each wheel as it is
made: 13/10/10/12 (5 lines), 16/10/10/13 (42), 19/10/10/14 (174), 23/10/10/15
(1391), and 30/10/10/19 from 23/10/10/15 with seven numbers added. A wheel already
saved for the numbers below - one kept in a folder for its range first - is
built on as it is, so a better wheel put in the results directory gives a
better wheel above it. Only wheels this program built are drawn on.

Each search covers the draws left for one set of the new numbers: full
search, then lines taken out for as long as the others can be rearranged to
cover everything again (30 seconds a try, four failures in a row to end on), and is run three times,
the fewest lines kept. The searches of a layer run side by side, on up to eight processes, and each
runs on the numbers in an order of its own, so that the sets of lines differ
and leave less for the next layer. With many new numbers the lines need not
hold all the new numbers of a draw: for draws with five of seven new numbers
there are seven fours with one in every five, and seven sets of lines do for
twenty-one fives. A search with 200,000 draws or more also starts from a
whole wheel for its numbers (built with `--parts` and saved), from which the
lines not needed are taken out, and the smaller of the two is used.

The searches do well while they are small. 19/10/10/14 comes to 174 lines in
a quarter of an hour, where the wheel of that size inside the best known
30/10/10/19 wheel (1853 lines) has 194. 23/10/10/15, whose searches are for
thirteens from nineteen numbers, comes to 1391 lines - a little under a direct
build, well over the 850 of the wheel inside the best known - and 30/10/10/19
on top of it to more than the 2202 lines the other builds come to. The top
layers themselves are small: on a 23/10/10/15 wheel of 850 lines, 30/10/10/19
comes to 1765, under the 1853 of the best known. So the wheel to improve, or
to put in the results directory if you have a better one, is 23/10/10/15.

`--auto` makes a wheel a layer at a time as well, and keeps the smaller,
where the wheels below go down to a single line and none has more than
sixty sets of new numbers to search for (30/10/10/19 does; 30/10/10/18, with
sixty-four, does not, and is made this way only with `--layers`). A search
with fewer than 1,500 draws gets less than its thirty seconds a try, in
proportion, so small wheels take seconds.

The wheel below is the one that leaves the next fewer numbers out of a draw
in the row 0, 1, 3, 5, 8, 11, 15 - as long as that wheel can itself be made
from a single line up. For 30/10/10/18, which leaves twelve out, the wheel
leaving eleven out would be 22/10/10/11, which cannot; so it is made from
23/10/10/15 (eight out) with seven numbers added. 25/10/10/16 (nine out) is
made from 23/10/10/15 too, with two numbers added: 1240 lines on the wheel
of 850.

### Lines from a plane

The best known 30/10/10/18 wheel (4001 lines) is made of 25 numbers and five
more, and its lines with two of the five are not found one at a time: they
are eights taken from the projective plane of 21 points. `--plane` builds a
wheel the same way, from the plane itself:

```
python -m unimatrix_zero 30 10 10 18 --plane
```

It is `--layers` with two differences. The wheel below is the one on 25
numbers with two fewer picked (25/10/10/16 for 30/10/10/18: built with
`--layers` if it is not saved, or taken as saved), so that the first new
lines are for the draws with three of the new numbers, and those lines hold
two of them: four pairs of the five new numbers, with one in every three,
each pair with eights of the 25.

And the eights are chosen before any search. 21 of the 25 numbers are taken
as the points of the plane over the field of four elements - 21 lines of five
points, any two lines meeting in one point - and the eights to choose from are

- two lines without the point they share: 210 eights;
- a hyperoval (six points, no three of them on a line: there are 168) with two
  of the four numbers that are not points: 1008 eights.

For each pair of new numbers the plane is put on the 25 numbers in a new
order, and the eights are chosen that cover the most of the draws of fifteen
the wheel below leaves - about a million of 3.3 million for 25/10/10/16 -
each one kept only if it covers forty draws no other does (a line worth less
is better left to the search). The choice is then changed a line at a time,
five million changes, for as long as it gets better. About 435 eights are
left, and they cover all but some 1,800 of the million draws; a search of the
usual kind finds the forty or so lines for those.

Because each pair has the plane on the numbers in another order, the sets of
lines differ, and the draws with four of the new numbers - which two or three
of the pairs' lines reach - are mostly covered already. The lines for those,
and for the draws with all five, are searched as with `--layers`.

On the 25/10/10/16 wheel of 1240 lines, 30/10/10/18 comes to 3854 lines,
under the 4001 of the best known and the 4285 `--layers` reaches from
23/10/10/15:

| Lines | Count |
| --- | --- |
| 25/10/10/16, none of the new numbers | 1240 |
| Two of them, four pairs (about 434 eights of the plane and 41 to 51 searched lines each) | 476, 478, 486, 475 |
| Four of them, five sets | 94, 94, 164, 164, 158 |
| All five | 25 |

The pairs were 26 and 27, 26 and 28, 27 and 28, and 29 and 30. The two fours
that hold 26, 27 and 28 are reached by three of the pairs' sets of lines and
have under 10,000 draws left; the other three, reached by two, have about
70,000. The build takes some hours: most of it is the
searches for the fours, each of which also tries a whole 25/6/6/14 wheel with
the lines not needed taken out (see A layer at a time), which here never came
out smaller. The wheel below matters as it does for `--layers`: 25/10/10/16
is made from 23/10/10/15 with two numbers added, and the 1240 lines stand on
a 23/10/10/15 wheel of 850.

`--plane` applies where a line has ten numbers, all of which have to be among
those drawn, and the range is 30 or more; only 30/10/10/18 has been built
with it. The plane is made in the program from the arithmetic of the field,
and nothing is read from the best known wheel. Without numba the first
choice of eights is kept as it is, which leaves the search more to do.

### Joining two saved wheels

A wheel can be built from two wheels already saved, both of one number fewer:

```
python -m unimatrix_zero 21 10 9 10 --join --optimise
```

Every draw without the highest number (21 here) is a draw of the 20/10/9/10
wheel, and every draw with it is a draw of the 20/9/8/9 wheel and the number 21.
So the lines of the first, and the lines of the second with 21 added to each,
make a complete 21/10/9/10 wheel: the saved wheels of 3074 and 2903 lines give
5977. Nothing is searched for in the join itself, and the smallest wheel saved
for each part is the one used. If a part is not saved, the command says which
to build and stops.

The two parts overlap, so `--optimise` usually finds a good deal to take out
of a joined wheel: from 5977 lines it reaches about 5905 with the default
settings, where the symmetric build and full search give 6709.
`--join` builds a new wheel only (use `--overwrite` if one is saved), and cannot
be given with `--symmetric` or `--reference`.

### Starting from a reference wheel

Where a smaller wheel is known than the tool builds, it can be used as the
starting point. Put its lines, one to a row, in a file named like a saved wheel
in the `reference` directory inside the results directory, for example
`results/reference/21,10,09,10=5925.txt`, and run:

```
python -m unimatrix_zero 21 10 9 10 --reference --optimise
```

The reference wheel stands in for a build. It is first rebuilt by way of its
near symmetries, if it has any (below), and `--optimise` then looks for a
smaller wheel as it does from any saved wheel. A smaller wheel is saved in the
results directory under its line count, with a note of the reference it
started from; if none is found, the reference wheel itself is saved there as
the result, in the usual form with its coverage report and a note of what was
tried (20/10/9/11: the rebuild and `--optimise` reach 792 lines, so the 789 of
the reference are saved as `results/20,10,09,11=789.txt`). The reference file
is never changed. If a wheel at least as small as the reference is already saved for
these numbers, that wheel is the better start and `--reference` says so: run
`--optimise` on its own. `--reference` cannot be given with `--join` or
`--symmetric`.

**Rebuilding.** A wheel found elsewhere is often nearly symmetric: some change
of places of the numbers sends most of its lines to lines of the wheel. The
tool looks for such changes (those that miss at most 15% of the lines), keeps
up to three that go together, and rebuilds the wheel with them:

1. the wheel is made wholly symmetric, which adds lines (at most 30% more);
2. it is annealed, cool, among the wheels with all of those symmetries;
3. the symmetries are relaxed: the same again with all but one of them, and so

   on down to one, each stage starting from the smallest wheel of the last.

Each stage takes `--symmetric-seconds` (four seeded searches at once), and
`--seed` and `--symmetric-pairs` apply as they do to `--symmetric`; a stage that
needs more pairs than allowed is passed over and says so. The 217-line
reference for 20/9/7/9 has three near symmetries (they miss 7, 13 and 19 of its
lines) and is 258 lines when made symmetric; rebuilt with the default seed and
`--symmetric-pairs 400` it goes 224, 222 and 218 lines by stage, and `--optimise`
then takes it to 217: a different wheel of the same size as the reference.

The rebuilt wheel is a different wheel and can be larger than the reference.
That is the point of it: `--optimise` can often take lines out of a rebuilt
wheel where it finds nothing to take out of the reference. Whatever is reached
is saved only if it is smaller than the reference. A reference with no near
symmetry (21/10/9/10 and 30/10/8/10 have none) is left as it is, and
`--no-rebuild` leaves any reference as it is.

### Long builds

While a wheel is being built, the lines found so far are saved about once a
minute in a `.partial.txt` file in `results` (`10,06,04,04.partial.txt`), and again if the build is stopped with
Ctrl+C. Running the same command again continues from those lines (the first
line after continuing takes longer, because the scores have to be worked out
again). The file is removed when the wheel is finished. With full search the
finished wheel is the same as one built without stopping; with `--optimise` it
can differ, because the optimizer is random.

### Coverage report

A new wheel gets a coverage report below its lines, and `--report` adds one to a
wheel saved earlier (including files from the old generator), for example
`python -m unimatrix_zero 10 6 4 4 --report`. The report re-checks the wheel from
its saved lines, independently of the generator:

- whether the guarantee is met, and if not how many combinations miss it;
- an "A if B" table: for every combination of B picked numbers (B from 2 to
Picked), the lines with at least A right (A from 2 to Guarantee) - how many
combinations have such a line, and how many such lines the best, worst and
average combination has;
- how many combinations have their best line at each number right;
- how many lines there are, how many are repeated, and how many lines each
number is on;
- the fewest lines any wheel for these numbers could have. This is a floor from
counting (one line can only cover so many combinations; for wheels where
Guarantee equals Picked the stronger Schoenheim bound is used), so the true
minimum is often higher. For lines of two numbers it is the true minimum.

The report is built a size at a time: the counts for every combination of B
numbers come from those of B - 1 numbers, so the work goes with the number of
combinations and not with combinations times lines. For 30/10/10/15 (155
million draws, 55,000 lines) that is two minutes where counting every line
against every combination took hours. It needs numba and room for the counts
of two sizes at once (about 5 GB for that wheel); without either, the lines
are counted one by one as before, with the same result. After a build the same
report is what says whether the wheel is complete, so a large wheel that is
complete as built is not gone through a second time.

### Exporting the lines

To get the lines of a saved wheel on their own - no header, no cover after each
line, no footer or report - export them:

```
python -m unimatrix_zero.export "results/20,10,07,10=30.txt"
```

This writes `results/20,10,07,10=30.export.txt` beside the results file: one line a
row, two digits a number (`01 02 03 ...`). The name is the same with `.export.txt`
in place of `.txt`, the results file is not changed, and several files can be
given at once.

### Wheels too large to search

Every build above keeps track of every draw, and that stops being possible a
little past two thousand million draws (80/10/9/20 has 3.5 million million
million). The usual command sees this for itself: a wheel with more draws than this
machine can keep track of is put together from smaller wheels and saved, with
or without `--auto` or `--parts`, and without a search for a smaller wheel or
a coverage report afterwards (unless another way to come by the wheel is asked
for by name, such as `--symmetric`, which is then tried as asked). The smaller
wheels worth building, and small enough to build, are built first; the rest of
what follows applies to it as it does to the separate command, which never
looks at a draw:

```
python -m unimatrix_zero.compose 80 10 9 20 --plan
python -m unimatrix_zero.compose 80 10 9 20
```

With `--report` the command adds a coverage report to the wheel it saves.
That does look at every draw, so it is for wheels small enough to check
(30/10/10/20, with 30 million draws, takes minutes); a wheel made earlier
gets its report from `python -m unimatrix_zero 30 10 10 20 --report`.

It makes the wheel out of smaller wheels. The numbers are split into two
groups; a draw puts some of its numbers in the first group and the rest in the
second. For each way that can fall, a wheel on the first group is paired with a
wheel on the second, and every line of the one is joined to every line of the
other. If the first wheel is sure of 4 numbers whenever 10 or more of the draw
are in its group, and the second of 5 whenever 10 or more are in its group,
the joined lines are sure of 9 for every draw that falls 10 and 10. A few such
pairs, one for each stretch of how the draw can fall, make a complete wheel,
and it is complete by that argument: nothing has to be checked draw by draw.

The smaller wheels are made the same way, down to wheels of one line, lines
with no number in common, and **the wheels saved in the results directory**
(with its folders for a range, such as `results/v=10`, and its `reference`
directory). Those are what decide the size: the wheel is a
sum of products of its parts, so every line saved in a part is saved many times
over in the whole.

- `--plan` writes nothing. It says how many lines the wheel would have, the
  pairs it would be made from, and which smaller wheels are worth building and
  saving first, as commands to run, with the share of the final lines that pass
  through each. Build those (on any machine: copy the results files across),
  and plan again; the list changes as the parts improve.
  It then asks what the wheel would come to if every part that can be built
  directly were built, taking each at four times the fewest lines it could
  have. That figure is a guess, not a promise, but the list under it shows
  where building time is best spent: wheels that are not in the plan yet and
  would change it most.
  A wheel in either list that is saved already is marked `(already saved with
  N lines)`. It is listed all the same because a smaller one would help: in the
  first list the saved wheel has more lines than the plan makes that wheel with
  by joining, and is not used; in the second it has more lines than the guess.
- Without `--plan` the wheel is written to the results directory under the
  usual name. The rows carry no cover after each line, since that cannot be
  counted for a wheel this size, and the pairs the wheel was made from are
  listed at the foot. The file is read by the rest of the program like any
  other.
- `--results DIRECTORY` reads the smaller wheels from, and saves to, another
  directory.
- `--no-reference` leaves out the wheels in the reference directory, so that
  the wheel is made only from wheels this program built. The wheel asked for
  is never one of its own parts, with or without this.

A wheel made this way is far larger than the counting floor (the plan for
80/10/9/20 from the wheels saved at the time of writing is 22 million lines
against a floor of 160,440), and will not be the smallest there is. It is a
wheel that is known to be complete, for numbers where no search can run.

## The model

A wheel is described as range / line length / guarantee / picked:

| Term | Allowed | Meaning | Original name |
|------|---------|---------|---------------|
| Range | line length+1 .. 99 | the wheel uses the numbers 1 to Range | Pool |
| Line length | 2 .. 15 | how many numbers are on each line | Pick |
| Guarantee | 2 .. 14 | how many picked numbers at least one line is sure to have | Match |
| Picked | 2 .. 20 | how many numbers are picked (drawn) from the range | Hits |

Guarantee cannot be more than Line length or Picked. The original stopped at
Pick 7, Match 6 and Hits 7; the wider limits are an extension. The code keeps the
original names (`pool`, `pick`, `match`, `hits`), and "ticket" there means a line.

A picked combination (a Picked-sized set of numbers from the range) is *covered*
when some line shares at least Guarantee numbers with it. **Test** counts covered
and uncovered combinations out of C(Range, Picked).

## What is ported

- Main window: wheel parameters and their validation rules, line grid, Test,
Test Selected, Generate, Copy All to Clipboard, Randomize.
- Generate Wheel dialog:
  - *Full Search* (the original's QScan / Best Play): each round adds the first
  line, in numerical order, that covers the most uncovered combinations.
  - *Timed Random Search*: adds the best of the random lines scored in the given
  number of seconds.
  - Stop at required cover, at a maximum number of lines, or whichever comes
  first; Auto Optimize; Start/STOP, Reset, Finished (keep) and Cancel (restore).
- Wheel Optimizer (Tools menu): the same annealing as `--optimise` on the command
line, on the lines that are not locked. A wheel that is not complete is
rearranged to cover more; a complete wheel is made smaller, a line or more at a
time, until an attempt fails within *Seconds per attempt*. STOP keeps the best
wheel found so far. (The original's optimizer, which tries every single-number
change of each line in turn, is still what *Auto Optimize* uses while a wheel
is being generated.)
- File menu (New, Open, Merge, Save, Save As) using the original text format: one
wheel line per text line, `;` comments,  `<<` marks a locked line.
- Edit menu (cut, copy, paste as new / into existing, delete, select all, invert,
lock) and Tools > Sort (numerical, on last number).

## Not ported

Printing, grid/file configuration, own numbers, memory monitor, dependency sort,
Best Play search window, quick/detailed/reduced-pool reports, charts, Transpose,
Find, and the optimizer's advanced ("heating") options.

## Differences worth knowing

- Full search gives the same lines as the original's algorithm (same scoring,
same first-best tie-break). A score is remembered for every candidate line and
only the ones a new line affects are adjusted, which makes high-Guarantee wheels
fast (20/10/9/10: 4,416 lines in about 5 seconds). When Guarantee is low relative
to Line length and the range is large, a new line affects nearly every candidate.
The old scores are then kept as upper limits (adding lines never raises a
score), and only candidates whose limit reaches the best score found so far are
scored again, on several processor cores. 30/6/3/6 takes a couple of seconds,
and a full 49/6/3/6 wheel (322 lines) about a minute.
- Scoring is compiled with numba (`unimatrix_zero/kernel.py`), which is several
times faster than numpy for it: about 20 million candidate lines a second for
40/10/5/6 on 16 cores. The first run after installing or updating takes some
seconds longer while numba compiles; the result is cached. If numba is not
installed the program still works, with the slower numpy scoring, and gives
the same wheels.
- Very large wheels: the remembered scores need two bytes per candidate line
(four when one line can cover more than 32,767 combinations), and up to 30% of
the machine's memory is used for them (3 GB on a machine with less than 10 GB).
40/10/5/6 has 848 million candidate lines and needs about 1.7 GB. Beyond that
the search scores every candidate each round instead, which is far slower. The scores are kept in blocks with the highest score of each block
noted, so a round only reads the blocks that could hold the next line. A wheel
this size still needs that memory to be really free: if the machine starts
swapping, the build slows to a crawl.
- The engine keeps one entry per picked combination, so generation is refused when
that would need more than 45% of the machine's memory (1.5 GB on a machine with
less than 3.3 GB), or when there are 2,147,483,648 picked combinations or more,
whatever the memory (Range 99 with Picked 6 has 1.1 billion and needs 3.4 GB;
Range 40 with Picked 20 has 138 billion and is refused). Test still works
there, by streaming through the combinations.
- Random search and the optimizer use numpy's random generator, so their results
differ run to run, as they do in the original.
- Lines are edited through a dialog (double-click, Enter or Insert) rather than
by typing in the grid; the Passes field is shown but disabled, as in the original.
