"""Turn the rows read from showdown2000.fun into the files build_sd2000.py reads.

In:  raw/catalog.tsv      My Collection > All Cards (one row per card)
     raw/leaders_all.tsv  Leaders batting + pitching, split by a ===PITCHING=== line
     raw/reread.tsv       optional second reads (batting x2, pitching), unioned in
Out: <analysis>/data/raw/sd2000_hitters.psv, sd2000_pitchers.psv, sd2000_meta.json

Same rules as the 2026-11-07 read: a team's line with a card counts if it has 80+ AB (hitters) or
23+ IP (pitchers); teams that look like credit farming or test games are left out (name has
farm/test/derby, 9+ runs allowed per 9 over 100+ innings, or team OPS 1.250+ over 500+ at-bats).
"""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

RAW_IN = Path(sys.argv[1])
OUT = Path(sys.argv[2])
DATE = sys.argv[3]
MIN_AB, MIN_IP = 80, 23


def read_tsv(name):
    with open(RAW_IN / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE))


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def innings(x):
    """Leaders IP like '25.32' means 25 and 1/3 (outs shown as hundredths of thirds); snap to thirds."""
    v = num(x)
    whole = int(v)
    frac = v - whole
    return whole + round(frac * 3) / 3 if frac < 0.9 else whole + 1


cat = read_tsv("catalog.tsv")
_both = (RAW_IN / "leaders_all.tsv").read_text(encoding="utf-8")
if _both.startswith("ERROR"):
    raise SystemExit(_both[:300])
_b, _p = _both.split("\n===PITCHING===\n")
_rd = lambda text: list(csv.DictReader(text.splitlines(), delimiter="\t", quoting=csv.QUOTE_NONE))  # noqa: E731
bat_sets, pit_sets = [_rd(_b)], [_rd(_p)]
# Second reads (sorted by at-bats with Min Games 7 and different page sizes, and pitching with a
# different page size) catch lines the first read lost where tied rows shift between big pages.
if (RAW_IN / "reread.tsv").exists():
    _r = (RAW_IN / "reread.tsv").read_text(encoding="utf-8")
    if _r.startswith("ERROR"):
        raise SystemExit(_r[:300])
    _a, _bb, _pp = _r.split("\n===SET===\n")
    bat_sets += [_rd(_a), _rd(_bb)]
    pit_sets += [_rd(_pp)]


def union(sets):
    out = {}
    for rows in sets:
        for r in rows:
            out[(r["team_id"], r["file_name"])] = r
    return list(out.values())


bat, pit = union(bat_sets), union(pit_sets)

by_file = defaultdict(list)
for c in cat:
    by_file[c["file_name"]].append(c)


def card_for(row):
    cands = by_file.get(row["file_name"], [])
    if not cands:
        return None
    same = [c for c in cands if str(int(num(c["points"]))) == str(int(num(row["points"])))]
    return (same or cands)[0]


def split_file(fn):
    """2025_2000_Jakob_Marsee_HITTER_pr_MIA -> (2025, 'MIA', 'pr')."""
    parts = fn.split("_")
    kind = next(i for i, p in enumerate(parts) if p in ("HITTER", "PITCHER"))
    return int(parts[0]), parts[-1], "_".join(parts[kind + 1:-1])


# ---- flagged teams (credit farms / test games) ----
team_name = {}
t_ab = defaultdict(float); t_h = defaultdict(float); t_bb = defaultdict(float); t_tb = defaultdict(float)
t_ip = defaultdict(float); t_r = defaultdict(float)
for r in bat:
    tid = r["team_id"]; team_name[tid] = r["user_team_name"]
    ab, h, d2, d3, hr, bb = (num(r[k]) for k in ("ab", "h", "doubles", "triples", "hr", "bb"))
    t_ab[tid] += ab; t_h[tid] += h; t_bb[tid] += bb; t_tb[tid] += h + d2 + 2 * d3 + 3 * hr
for r in pit:
    tid = r["team_id"]; team_name[tid] = r["user_team_name"]
    t_ip[tid] += innings(r["ip"]); t_r[tid] += num(r["r"])
flagged = {}
for tid, name in team_name.items():
    why = []
    if re.search(r"farm|test|derby", name, re.I):
        why.append("name")
    if t_ip[tid] >= 100 and t_r[tid] * 9 / t_ip[tid] >= 9:
        why.append("runs allowed")
    if t_ab[tid] >= 500:
        obp = (t_h[tid] + t_bb[tid]) / (t_ab[tid] + t_bb[tid])
        if obp + t_tb[tid] / t_ab[tid] >= 1.25:
            why.append("team OPS")
    if why:
        flagged[tid] = {"team": name, "why": why}

# ---- pool each card over the teams that used it enough ----
missing = set()


def pool(rows, qualifies, kind):
    cards = {}
    teams_seen = set()
    nrows = 0
    for r in rows:
        if not qualifies(r):
            continue
        teams_seen.add(r["team_id"])
        if r["team_id"] in flagged:
            continue
        c = card_for(r)
        if c is None:
            missing.add(r["file_name"]); continue
        # value each card only in its own role (pitchers bat; Ruth/Ohtani cards get used both ways)
        if c["player_role"] != ("Hitter" if kind == "H" else "Pitcher"):
            continue
        nrows += 1
        key = (r["file_name"], c["points"])
        e = cards.setdefault(key, {"card": c, "row": r, "teams": set(), "sum": defaultdict(float)})
        e["teams"].add(r["team_id"])
        for k, v in r.items():
            if k not in ("team_id", "user_team_name", "file_name", "player_name", "card_year", "points", "speed", "positions_defense"):
                e["sum"][k] += innings(v) if k == "ip" else num(v)
    return cards, teams_seen, nrows


hit, bat_teams, bat_rows = pool(bat, lambda r: num(r["ab"]) >= MIN_AB, "H")
pitc, pit_teams, pit_rows = pool(pit, lambda r: innings(r["ip"]) >= MIN_IP, "P")

(OUT).mkdir(parents=True, exist_ok=True)
clean = lambda s: str(s).replace("|", "/").replace("\n", " ").strip()  # noqa: E731
with open(OUT / "sd2000_hitters.psv", "w", encoding="utf-8", newline="\n") as f:
    for (fn, _), e in sorted(hit.items()):
        c, r, s = e["card"], e["row"], e["sum"]
        year, team, tag = split_file(fn)
        speed = c["numeric_speed"] or c["speed"] or r["speed"]
        f.write("|".join(clean(x) for x in [
            c["player_name"], year, team, tag, int(num(c["points"])), int(num(c["command"])), speed,
            c["positions_defense"] or r["positions_defense"], len(e["teams"]),
            int(s["games_played"]), int(s["ab"]), int(s["h"]), int(s["doubles"]), int(s["triples"]), int(s["hr"]),
            int(s["sb"]), int(s["cs"]), int(s["bb"]), int(s["so"]), int(s["dp"])]) + "\n")
with open(OUT / "sd2000_pitchers.psv", "w", encoding="utf-8", newline="\n") as f:
    for (fn, _), e in sorted(pitc.items()):
        c, r, s = e["card"], e["row"], e["sum"]
        year, team, tag = split_file(fn)
        role = (c["positions_defense"] or r["positions_defense"] or "").strip().title() or "Reliever"
        ip_card = int(num(c["ip"])) if c["ip"] not in ("", None) else ""
        f.write("|".join(clean(x) for x in [
            c["player_name"], year, team, tag, int(num(c["points"])), int(num(c["command"])), ip_card, role,
            len(e["teams"]), int(s["gs"]), round(s["ip"], 2), int(s["w"]), int(s["l"]), int(s["sv"]),
            int(s["h"]), int(s["r"]), int(s["er"]), int(s["bb"]), int(s["so"]), int(s["hr"])]) + "\n")

all_teams = bat_teams | pit_teams
n_flag = len([t for t in flagged if t in all_teams])
meta = {
    "collected": DATE,
    "source": "showdown2000.fun Leaders (All games) and My Collection > All Cards, read through the app while signed in",
    "min_ab": MIN_AB, "min_ip": MIN_IP, "min_card_pa_or_bf": 150,
    "teams_all": len(all_teams), "teams_total": len(all_teams) - n_flag,
    "batting_rows": bat_rows, "pitching_rows": pit_rows, "catalog_cards": len(cat),
    "flagged_note": f"{n_flag} teams that look like credit farming or test games are left out (name has farm/test/derby, "
                    "9+ runs allowed per 9 over 100+ innings, or team OPS 1.250+ over 500+ at-bats); a few are likely "
                    "real teams caught by the name rule",
    "flagged": [{"team_id": t, **v} for t, v in flagged.items() if t in all_teams],
}
(OUT / "sd2000_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"catalog {len(cat)}; batting rows read {len(bat)}, qualifying {bat_rows}; pitching rows read {len(pit)}, qualifying {pit_rows}")
print(f"hitter cards {len(hit)}, pitcher cards {len(pitc)}; teams {len(all_teams)} ({n_flag} flagged)")
if missing:
    print(f"{len(missing)} leaders cards not in the catalog, e.g. {sorted(missing)[:5]}")
