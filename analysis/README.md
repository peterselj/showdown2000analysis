# Showdown card analysis

Which MLB Showdown cards give the most for their points? This folder holds the math to answer
that, separate from the tabletop app in the rest of the repo.

The main result is for **showdown2000.fun**, valued from real games played there:
**https://peterselj.github.io/showdown2000analysis/** (public; the site's repo is
[peterselj/showdown2000analysis](https://github.com/peterselj/showdown2000analysis)).
The same engine also values the original 2000 set and Showdown Bot's 2004/05 cards from their charts.

## What's here

| Path | What it does |
|---|---|
| `showdown/engine.py` | The game engine. Treats a half-inning as a Markov chain over the base/out states and solves it exactly, so there's no dice noise. Steals, extra bases and double plays use runner Speed vs catcher arm / outfield / infield, with the best choice made for the offense. One "tagged" runner can have his own Speed, so a batter's Speed counts for as long as he's on base. |
| `showdown/sd2000.py` | showdown2000.fun: loads its cards with their pooled game stats, builds a league from those games, and turns results into runs (batting, running, pitching), plus a modeled glove and a catcher-arm curve. |
| `scripts/build_sd2000.py` | Values every showdown2000.fun card and builds the explorer page (`explorer/sd2000.html` -> `results/showdown2000-explorer.html`). Prints the headline findings and the checks (double plays and steals by Speed). |
| `scripts/publish_site.py` | Copies the built page (without other players' team names) to `index.html` at the repo root and pushes it to GitHub Pages. |
| `scripts/refresh.py` | After a fresh pull of the data: saves a dated copy in `data/raw/snapshots/`, runs the tests, rebuilds, and with `--publish` updates the live page. |
| `scripts/check_card_images.py` | Confirms which card pictures exist on img.showdown2000.fun, so the page never links a missing one. |
| `showdown/cards.py` | Loads the original 2000 Wizards of the Coast set (612 cards) from two fan datasets and cross-checks them card by card. |
| `showdown/sbcards.py` | Loads Showdown Bot's 2004/2005 cards (what the tabletop app builds) for one MLB season into the same format. |
| `showdown/value.py` | Chart-based valuation (2000 set, Showdown Bot): runs added per game vs an average hitter, runs saved per 9, and "surplus" vs a typical card at the same points. |
| `scripts/value_report.py`, `scripts/build_explorer.py` | Chart-based report and card grid for the 2000 set and Showdown Bot cards. |
| `tests/` | Includes independent dice simulators (with and without steals) that must agree with the exact engine. |

## Run it

```bash
cd analysis
pip install -r requirements.txt
python -m pytest -q
python scripts/build_sd2000.py       # showdown2000.fun results + page (~2 minutes); needs the data below
python scripts/check_card_images.py  # which card pictures exist (~10 minutes; run before the build)
python scripts/publish_site.py       # push the page to GitHub Pages (after the build)
python scripts/refresh.py --publish  # or all at once after a new data pull: snapshot, tests, build, publish
python scripts/fetch_data.py         # 2000 set (pinned versions)
python scripts/fetch_showdownbot.py  # Showdown Bot 2004/2005 cards, 2025 + 2026 seasons
python scripts/value_report.py       # chart-based values (~2.5 minutes)
python scripts/build_explorer.py     # chart-based card grid -> results/card-explorer.html
```

## showdown2000.fun: what the games say

Read on 2026-11-07: 1,093 hitter cards and 811 pitcher cards with real playing time (after
merging versions of the same card), from 1,261 teams (48 farm/test teams left out). A card's line
is pooled from every team that used it for at least 80 at-bats or 23 innings, and only cards with
150+ plate appearances (or batters faced) are kept. Each card's results are trusted only as
far as they can be (see "How much a card's own results count").

- **Prices are mostly fair.** For hitter cards used by 10+ teams, price and real runs per
  plate appearance correlate at 0.93. Pitcher prices are looser.
- **One team's results can't be trusted alone.** Who a team plays and how it plays moves a
  card's numbers about twice as much as real differences between cards (team situation spread
  0.035 runs per PA vs 0.017 for the cards themselves). The 2012 A-Rod's .489 OBP came from one
  team, 7 sampling standard deviations above what On-Base 8 cards do; it now counts 15%.
- **Very fast runners are the clearest hitter bargain.** Speed 24+ cards beat their price by
  about +0.08 runs a game and steal about 0.8 bases a game. A steal of 2nd is worth +0.17 runs
  and caught stealing -0.49, so stealing 2nd pays only at about 75% success or better.
- **Catcher arm: below +8 hurts; +12 and up is worth having.** Compared with the league's real
  mix of catchers: +3 costs 0.29 runs a game, +5 0.14, +8 0.05; +12 gains 0.05 and +14 0.07.
  Catchers carry no price premium (about +6 points vs a non-catcher with the same bat), but
  the price ignores the arm: a +5 costs about what a +12 does for the same bat. So weak-armed
  catchers are the worst bargains (Langeliers C+2, Diaz C+5) and +12s are hidden bonuses.
- **The most-used cards are cheap filler.** Austin Hedges 2025 (C+12, 80 pts) is on 81 teams;
  Patrick Bailey and Luis Torrens (+12 catchers) and 40-point Josh Rojas follow, and 40-point
  starter Jordan Montgomery is on 85 teams. Their bats are well below average; teams use them
  to free points for stars while still stopping the running game.
- **Gloves matter, a bit.** A +0 shortstop costs 0.15 runs a game vs an average one, a +5 gains
  0.06; in center field +0 costs 0.17 and +4 gains 0.16 (throws on the bases). Double plays
  happen on 2.3% of plate appearances and cost 0.56 runs beyond the out.
- **Control 5-6 relievers are bargains** (+0.31 runs per 9 vs price; Control 4 or less -0.58).

`python scripts/build_sd2000.py` recomputes these lines from the data and puts them on the page.

### How much a card's own results count

A card's observed runs per plate appearance = what its price predicts + its real edge + its
teams' situation + dice noise. Measured across all cards at once: dice noise is 0.254 (runs per
PA)^2 divided by plate appearances; one team's situation adds 0.035 runs per PA of spread,
divided down by the square root of the number of teams; real edges between cards at the same
price are about 0.017. Each card keeps

    weight = edge^2 / (edge^2 + team^2 / teams + noise / PA)

of its difference from the price line, and the page shows that weight as "own results count".
A one-team card with 650 PA keeps about 15%; a card with 2,000+ PA across 8+ teams about half;
Bonds 1989 (7,531 PA, 22 teams) 76%. Pitchers work the same way (by batters faced), with
separate price lines for starters and relievers. The page also has a minimum-teams filter, and
a "Sample adjustment" switch that turns this off to show each card's raw results as played
(bargains then measured against a price line fit to the raw results).

### How fielding is valued

The Leaders tables have no fielding stats (no caught stealing by catcher, no outfield assists),
so gloves are valued from the game's dice rules and league averages, not from each player's
games. None of it is a fixed amount per point.

- **Catcher arm.** The catcher rolls d20 + arm and the runner is out if that beats his Speed;
  stealing 3rd is 5 harder (assumed to be 15% of attempts, since the tables don't split them).
  Starting from every real steal attempt (each runner's Speed and how often he ran), each arm
  is priced two ways, in runs per team-game against the league's real mix of catcher arms:
  - *Fixed attempts*: every real attempt still happens; only the success rate changes. This is
    nearly a straight line (about 0.05 runs a game per point) because each point of arm turns
    5% of attempts from safe to out.
  - *Runners adjust* (used for card values): runners only go when the steal pays, i.e. when
    they are at least 77% to make it (the break-even rate), at most 4x as often as they really
    did. This is the deterrence effect: a +14 arm mostly stops runners rather than throwing them
    out, so it gains less, and weak arms get run on more, so they cost more.

  Real runners succeed 75-85% of the time, a little bolder than break-even, so the truth sits
  between the two. The page shows the "runners adjust" number; the build prints both.

  | Arm | +3 | +5 | +8 | +10 | +12 | +14 |
  |---|---|---|---|---|---|---|
  | Runners adjust (runs/game) | -0.29 | -0.14 | -0.05 | +0.01 | +0.05 | +0.07 |
  | Fixed attempts | -0.33 | -0.24 | -0.11 | -0.01 | +0.09 | +0.18 |

- **Infield.** A double play is rolled as d20 + the four infielders' total against the batter's
  Speed. So an infielder is worth what his glove does to that total, the other three being
  average for their spots. Each total is priced by solving the whole league (every Speed,
  weighted by how much it plays). The model's double-play rate matches the real one in every
  Speed band once 37% of non-strikeout outs are grounders (the tables don't split grounders and
  fly balls, so that share is fitted to the real double plays).
- **Outfield.** Throws on sends and tag-ups are rolled as d20 + the three outfielders' total
  against the runner's Speed (+5 going home, +5 with two outs). Same method as the infield; the
  offense only sends a runner when it pays, so deterred sends are built in.

### Card versions

Many player-seasons come in several versions (base, career, lumber, refractor, All-Star,
postseason...). Versions that print the same On-Base/Control, Speed or IP, and positions are
treated as one card and their stats are added up (the 1982 Rickey Henderson's career, lumber,
gold refractor and refractor versions become one card with 36 teams). Versions with different
printed numbers, like a faster All-Star card, stay separate. Each card links to its picture on
img.showdown2000.fun; `python scripts/check_card_images.py` confirms which links exist.

### Self-play

Self-play means games a player plays against his own team. There's a lot of it: in the 2026-12-01
read, about two-thirds of plate appearances (0.33M of 0.94M remain without it) came from self-play,
and many teams play nothing else. The Leaders tables can't leave it out, but each team's page in the
app can (`getTeamRoster` with `excludeSelfPlay`), so the 2026-12-01 pull reads every team's
per-card season stats twice, with and without self-play (the site owner asked for this view).
`scripts/convert_sd2000_rosters.py` turns that read into two pulls, `data/raw/` (all games) and
`data/raw/no_self_play/`, with the same cutoffs; farm/test teams are flagged from their all-games
totals and left out of both. `build_sd2000.py` values both and the page's **Include self-play** box
switches between them (`#self=0` in a link opens it unticked). Without self-play fewer cards reach
the cutoffs (1,331 vs 2,242), and steals pay more against other players, so weak catcher arms cost
more (+5: -0.17 vs -0.10 runs a game).

### Stats credited by card id

The game keeps one stats row per player per team and labels it with whichever version of the
player is on the roster now, so a team that swapped versions shows the old card's games under the
new card (the "10-point Griffey 2010" with 295 home runs and no Homer on its chart was mostly his
610-point 1996 card). Each team-page row lists the `card_ids` it really covers, and
`convert_sd2000_rosters.py` credits the row to that card: in the 2026-12-01 read, 199 rows were
relabeled and 1,449 rows that mix differently printed cards were left out (they can't be split;
about 17% of at-bats, skewed to star cards: 446 vs 338 points on average). The Leaders tables have
the same mislabeling and no card ids, so Leaders-based pulls (`convert_sd2000_raw.py`) can't fix it.

### How the showdown2000.fun data was collected

showdown2000.fun's cards and stats are only visible inside its app after signing in, and its
card charts appear only on card images. With the owner's account signed in, the app's own
screens were read in the browser: **Leaders** (every card on every team: G, AB, H, ... SB, CS,
DP; pitching IP, H, BB, SO, HR, ER) and **My Collection → All Cards** (all 5,949 cards: points,
On-Base/Control, Speed, IP, positions with fielding). Rows were pooled per card in the page and
saved to `data/raw/` (git-ignored; do not commit):

- `sd2000_hitters.psv`, `sd2000_pitchers.psv`: one row per card, catalog attributes + pooled stats
- `sd2000_meta.json`: date, cutoffs, team counts, and which teams were left out and why

The farm/test filter is crude: a few real teams with "farm" or "test" in the name are caught too.

## Chart-based results (2000 set, Showdown Bot 2004/05)

- 2000 set: points track value closely (correlation 0.95); the bargains are On-Base 9-10
  hitters with few out faces at mid prices.
- Showdown Bot 2004/2005 cards: points track chart value just as closely, and the price of a run
  and the worth of each attribute move by under 10% between seasons and sets:

| Pool | League runs / 9 | Hitters r | Runs / game per 100 pts | +1 On-Base (runs/game) | +1 Control (runs / 9) |
|---|---|---|---|---|---|
| 2004 set, 2025 season | 4.39 | 0.95 | 0.090 | +0.103 | +0.88 |
| 2004 set, 2026 season | 4.20 | 0.95 | 0.086 | +0.096 | +0.83 |
| 2005 set, 2025 season | 4.46 | 0.96 | 0.093 | +0.102 | +0.87 |
| 2005 set, 2026 season | 4.22 | 0.96 | 0.085 | +0.096 | +0.83 |

These chart-based values don't include each player's own glove or steals.

## Data sources

- showdown2000.fun (see above); rules from the site's public patch notes and in-app rules.
- [birdman093/showdown](https://github.com/birdman093/showdown): 2000 set as die ranges, plus positions and fielding.
- [digitgopher/showdown-app](https://github.com/digitgopher/showdown-app) (GPL-2.0): 2000 set as slot counts.
  Both agree on points, On-Base/Control, Speed and IP for all 612 cards; six charts differ, and
  in each case the digitgopher chart (the one covering exactly 20 faces) is used.
- [Showdown Bot](https://www.showdownbot.com) ([source](https://github.com/mgula57/mlb_showdown_card_bot),
  public domain): its public card-search endpoint, one request per set and season
  (2025 cards v4.0, 2026 cards v4.4, downloaded 2026-11-07).
