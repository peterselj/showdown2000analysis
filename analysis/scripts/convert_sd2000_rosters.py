"""Turn a team-by-team read of showdown2000.fun into the two pulls build_sd2000.py reads.

In:  <raw dir>/rosters.json   every team's per-card season stats from the app's team page
                              (getTeamRoster), read twice: all games ("all") and with
                              excludeSelfPlay ("ex"). Only lines with 80+ AB / 23+ IP are kept.
     <raw dir>/catalog.tsv    My Collection > All Cards (On-Base / Control, Speed, IP by file name)
Out: <analysis>/data/raw/sd2000_{hitters,pitchers}.psv + sd2000_meta.json          (all games)
     <analysis>/data/raw/no_self_play/ the same three files                          (no self-play)

Same rules as the Leaders-based pulls: a team's line with a card counts at 80+ AB (hitters) or
23+ IP (pitchers); teams that look like credit farming or test games (name has farm/test/derby,
9+ runs allowed per 9 over 100+ innings, or team OPS 1.250+ over 500+ at-bats) are left out.
Those flags come from each team's all-games totals and apply to both pulls, so the two views
cover the same teams.

Usage:  python scripts/convert_sd2000_rosters.py <raw dir> <date YYYY-MM-DD>
"""
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_IN, DATE = Path(sys.argv[1]), sys.argv[2]
MIN_AB, MIN_IP = 80, 23
NOTE = ("teams that look like credit farming or test games are left out (name has farm/test/derby, "
        "9+ runs allowed per 9 over 100+ innings, or team OPS 1.250+ over 500+ at-bats); a few are likely "
        "real teams caught by the name rule")


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def innings(x):
    """App IP like '25.32' means 25 and 1/3 (thirds shown as hundredths); snap to thirds."""
    v = num(x)
    whole, frac = int(v), v - int(v)
    return whole + round(frac * 3) / 3 if frac < 0.9 else whole + 1


def split_file(fn):
    """2025_2000_Jakob_Marsee_HITTER_pr_MIA -> (2025, 'MIA', 'pr')."""
    parts = fn.split("_")
    kind = next(i for i, p in enumerate(parts) if p in ("HITTER", "PITCHER"))
    return int(parts[0]), parts[-1], "_".join(parts[kind + 1:-1])


with open(RAW_IN / "catalog.tsv", encoding="utf-8", newline="") as f:
    catalog = {c["file_name"]: c for c in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)}
read = json.loads((RAW_IN / "rosters.json").read_text(encoding="utf-8"))
teams = read["teams"]


def flagged_teams():
    out = {}
    for tid, t in teams.items():
        a = t["all"]
        ab, h, bb, d2, d3, hr = a["tb"]
        ip, r = innings(a["tp"][0]), a["tp"][1]
        why = []
        if re.search(r"farm|test|derby", a["name"] or "", re.I):
            why.append("name")
        if ip >= 100 and r * 9 / ip >= 9:
            why.append("runs allowed")
        if ab >= 500 and (h + bb) / (ab + bb) + (h + d2 + 2 * d3 + 3 * hr) / ab >= 1.25:
            why.append("team OPS")
        if why:
            out[tid] = {"team": a["name"], "why": why}
    return out


FLAGGED = flagged_teams()
clean = lambda s: str(s).replace("|", "/").replace("\n", " ").strip()  # noqa: E731


def card_role(fn):
    return catalog.get(fn, {}).get("player_role")


BY_ID = {c["card_id"]: c for c in catalog.values()}
PRINT = ("player_name", "card_year", "team", "player_role", "command", "numeric_speed", "speed", "positions_defense", "ip")


def resolve(r, fix):
    """The game labels a team's stats row with the version of the player on its roster now, but the
    stats can come from a version it played earlier (Griffey 2010's row held his 1996 card's games).
    Each row's card_ids say which cards it really covers: credit the row to that card. A row that
    mixes cards with different printed numbers can't be split, so it is left out."""
    ids = r[16].split() if len(r) > 16 else []
    if not ids:
        fix["no ids"] += 1
        return r
    cards = [BY_ID.get(i) for i in ids]
    if any(c is None for c in cards):
        fix["unknown card"] += 1
        return None
    if any(tuple(c[k] for k in PRINT) != tuple(cards[0][k] for k in PRINT) for c in cards[1:]):
        fix["mixed cards (left out)"] += 1
        return None
    if cards[0]["file_name"] != r[0]:
        fix["relabeled"] += 1
    return [cards[0]["file_name"]] + list(r[1:])


def write_pull(key, out_dir):
    hit, pit = {}, {}
    used, rows_b, rows_p, missing = set(), 0, 0, set()
    off_role = [0, 0]
    fix = defaultdict(int)
    for tid, t in teams.items():
        d = {"bat": [x for x in (resolve(r, fix) for r in t[key]["bat"]) if x],
             "pit": [x for x in (resolve(r, fix) for r in t[key]["pit"]) if x]}
        # Pitchers bat and two-way cards (Ruth, Ohtani) get used both ways in games, so a team's page
        # can show batting for a pitcher card and pitching for a hitter card. Value each card only in
        # its own role: a pitcher card's Control is not an On-Base, and its batting is not a hitter card.
        qb = [r for r in d["bat"] if num(r[6]) >= MIN_AB and card_role(r[0]) != "Pitcher"]
        qp = [r for r in d["pit"] if innings(r[6]) >= MIN_IP and card_role(r[0]) != "Hitter"]
        off_role[0] += sum(1 for r in d["bat"] if num(r[6]) >= MIN_AB and card_role(r[0]) == "Pitcher")
        off_role[1] += sum(1 for r in d["pit"] if innings(r[6]) >= MIN_IP and card_role(r[0]) == "Hitter")
        if qb or qp:
            used.add(tid)
        if tid in FLAGGED:
            continue
        for r in qb:
            if r[0] not in catalog:
                missing.add(r[0]); continue
            e = hit.setdefault(r[0], {"teams": set(), "s": [0] * 10, "dp": 0})
            e["teams"].add(tid); rows_b += 1
            for i, v in enumerate(r[5:15]):  # G AB H 2B 3B HR SB CS BB SO
                e["s"][i] += int(num(v))
            e["dp"] += int(num(r[15]))
        for r in qp:
            if r[0] not in catalog:
                missing.add(r[0]); continue
            e = pit.setdefault(r[0], {"teams": set(), "ip": 0.0, "v": [0] * 10})
            e["teams"].add(tid); rows_p += 1
            e["ip"] += innings(r[6])
            for i, v in enumerate([r[5]] + r[7:16]):  # GS, then W L SV H R ER BB SO HR
                e["v"][i] += int(num(v))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "sd2000_hitters.psv", "w", encoding="utf-8", newline="\n") as f:
        for fn, e in sorted(hit.items()):
            c, (year, team, tag) = catalog[fn], split_file(fn)
            g, ab, h, d2, d3, hr, sb, cs, bb, so = e["s"]
            f.write("|".join(clean(x) for x in [
                c["player_name"], year, team, tag, int(num(c["points"])), int(num(c["command"])),
                c["numeric_speed"] or c["speed"], c["positions_defense"], len(e["teams"]),
                g, ab, h, d2, d3, hr, sb, cs, bb, so, e["dp"]]) + "\n")
    with open(out_dir / "sd2000_pitchers.psv", "w", encoding="utf-8", newline="\n") as f:
        for fn, e in sorted(pit.items()):
            c, (year, team, tag) = catalog[fn], split_file(fn)
            gs, w, l, sv, h, r, er, bb, so, hr = e["v"]
            role = (c["positions_defense"] or "").strip().title() or "Reliever"
            ip_card = int(num(c["ip"])) if c["ip"] not in ("", None) else ""
            f.write("|".join(clean(x) for x in [
                c["player_name"], year, team, tag, int(num(c["points"])), int(num(c["command"])), ip_card, role,
                len(e["teams"]), gs, round(e["ip"], 2), w, l, sv, h, r, er, bb, so, hr]) + "\n")
    n_flag = len([t for t in FLAGGED if t in used])
    # The league as it really plays: every team's runs allowed over its innings (bench and all, not
    # just the 80 AB / 23 IP lines the card values use), leaving out the flagged teams.
    ip_all = sum(innings(t[key]["tp"][0]) for tid, t in teams.items() if tid not in FLAGGED)
    r_all = sum(t[key]["tp"][1] for tid, t in teams.items() if tid not in FLAGGED)
    meta = {
        "league_runs_per_9_actual": round(r_all * 9 / ip_all, 2) if ip_all else None,
        "collected": DATE,
        "source": "showdown2000.fun team pages (every team's per-card season stats) and My Collection > All Cards, "
                  "read through the app while signed in",
        "self_play": key == "all",
        "min_ab": MIN_AB, "min_ip": MIN_IP, "min_card_pa_or_bf": 150,
        "teams_all": len(used), "teams_total": len(used) - n_flag,
        "batting_rows": rows_b, "pitching_rows": rows_p, "catalog_cards": len(catalog),
        "flagged_note": f"{n_flag} {NOTE}",
        "flagged": [{"team_id": t, **v} for t, v in FLAGGED.items() if t in used],
    }
    (out_dir / "sd2000_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{'all games' if key == 'all' else 'no self-play'}: {len(hit)} hitter cards, {len(pit)} pitcher cards, "
          f"{rows_b} batting + {rows_p} pitching lines, {len(used)} teams ({n_flag} flagged); left out "
          f"{off_role[0]} pitcher-card batting and {off_role[1]} hitter-card pitching lines"
          + (f"; {len(missing)} cards not in the catalog" if missing else "")
          + "\n   stats rows by card id: " + ", ".join(f"{k} {v}" for k, v in sorted(fix.items())))


print(f"{len(teams)} teams read on {read.get('read', '?')[:10]}; {len(read.get('fail', []))} could not be read")
write_pull("all", ROOT / "data" / "raw")
write_pull("ex", ROOT / "data" / "raw" / "no_self_play")
(ROOT / "data" / "raw" / "sd2000_card_images.txt").write_text(
    "\n".join(fn + ".png" for fn in catalog) + "\n", encoding="utf-8")
