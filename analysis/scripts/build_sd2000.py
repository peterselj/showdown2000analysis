"""Value showdown2000.fun cards from real game results and build the card explorer page.

Needs data/raw/sd2000_{cards,batting,batting_clean,pitching,pitching_clean}.tsv
(see README: showdown2000.fun data). Writes:
  results/sd2000_hitters.csv, results/sd2000_pitchers.csv
  results/showdown2000-explorer.html   (from explorer/sd2000.html)

Usage:  python scripts/build_sd2000.py            # flagged teams left out
        python scripts/build_sd2000.py --all      # every team
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from showdown import sd2000  # noqa: E402

OUT = ROOT / "results"
SPOTS = ["C", "1B", "2B", "3B", "SS", "LF/RF", "CF"]


def fit(df: pd.DataFrame, col: str) -> dict:
    slope, intercept = np.polyfit(df["points"], df[col], 1, w=np.sqrt(df["weight"]))
    return {"slope": float(slope), "intercept": float(intercept)}


IMG_BASE = "https://img.showdown2000.fun/"


def card_images(x, role: str) -> list[str]:
    """Image file names on img.showdown2000.fun for each version of this card (best guess at the
    site's naming: '{year}_2000_{Name}_{ROLE}_{tag_}{TEAM}.png', checked by scripts/check_card_images.py)."""
    import unicodedata
    name = unicodedata.normalize("NFKD", str(x["name"])).encode("ascii", "ignore").decode()
    name = "_".join(name.replace(".", "").replace("'", "").split())
    out = []
    for tag in str(x.get("version_tags", x["tag"]) or "").split("|") if "version_tags" in x else [x["tag"]]:
        mid = f"_{tag}" if tag else ""
        out.append(f"{int(x['year'])}_2000_{name}_{role}{mid}_{x['team']}.png")
    known = _known_images()
    return out if known is None else [n if n in known else "" for n in out]


def _known_images():
    """Image names confirmed by scripts/check_card_images.py, or None if it hasn't been run."""
    global _KNOWN
    if "_KNOWN" not in globals():
        path = ROOT / "data" / "raw" / "sd2000_card_images.txt"
        _KNOWN = set(path.read_text(encoding="utf-8").split()) if path.exists() else None
    return _KNOWN


def make_findings(hb: pd.DataFrame, pv: pd.DataFrame, rv: dict, tables: dict, steals: dict, gb_share: float,
                  spread: dict) -> list[str]:
    """Plain-language headline results, recomputed from the data on every build. Every claim's wording
    follows the numbers, so the same build can describe a different pull (e.g. without self-play)."""
    out = []
    big = hb[hb["PA"] >= 500]
    wide = hb[hb["teams"] >= 10]
    r = np.corrcoef(wide["points"], wide["raa_pa"])[0, 1]
    ratio = spread["team_sd"] / spread["talent_sd"] if spread["talent_sd"] else 0.0
    how_much = (f"about {ratio:.1f} times as much as" if ratio >= 1.15 else
                "about as much as" if ratio >= 0.85 else "less than")
    out.append(f"Points predict real results well: for the {len(wide)} hitter cards used by 10+ teams, price and "
               f"real runs per plate appearance correlate at {r:.2f}. One team's results are another matter: who a team "
               f"plays and how it plays moves a card's numbers {how_much} real differences between cards do, "
               f"so a card used by one or two teams is pulled back toward its price (each card shows how much its "
               f"own results count).")

    fast, rest = big[big["speed"] >= 24], big[big["speed"] < 24]
    if len(fast):
        edge = fast["surplus"].mean() - rest["surplus"].mean()
        lead = ("are the clearest hitter bargain" if edge >= 0.03 else
                "are priced about right" if edge > -0.03 else "cost more than they return")
        out.append(f"Very fast runners (Speed 24+) {lead}: {len(fast)} cards average "
                   f"{fast['surplus'].mean():+.2f} runs a game above their price (everyone else {rest['surplus'].mean():+.2f}), "
                   f"stealing {fast['sb_per_game'].mean():.1f} bases a game. A steal is worth {rv['SB']:+.2f} runs, "
                   f"caught stealing {rv['CS']:+.2f}, so stealing 2nd pays only at "
                   f"{-rv['CS'] / (rv['SB'] - rv['CS']):.0%}+ success.")

    cat = big[big["primary_spot"] == "C"].copy()
    if len(cat):
        d, f = steals["deter"], steals["fixed"]
        cat["arm"] = cat["positions"].str.extract(r"C\+(\d+)")[0].astype(float)
        weak, strong = cat[cat["arm"] <= 7], cat[cat["arm"] >= 12]
        out.append(f"Catcher arm, priced from every real steal attempt: compared with the league's catchers, a +5 arm "
                   f"costs {-d[5]:.2f} runs a game and a +3 {-d[3]:.2f}, while +12 gains {d[12]:+.2f} and +14 {d[14]:+.2f}. "
                   f"That assumes runners only go when the steal pays (at least {steals['T']:.0%} to make it); real "
                   f"runners succeed 75-85% of the time, a little bolder than that. If they never adjusted to the "
                   f"catcher at all, the spread would be wider (+5 {f[5]:+.2f}, +14 {f[14]:+.2f}); the truth is in between. "
                   f"Weak-armed catchers ({len(weak)} cards) average {weak['surplus'].mean():+.2f} vs price; "
                   f"+12 and up ({len(strong)}) {strong['surplus'].mean():+.2f}.")

    if len(cat):
        X = np.vstack([np.ones(len(hb)), hb["raa_per_game"], (hb["primary_spot"] == "C").astype(float)]).T
        coef = np.linalg.lstsq(X * np.sqrt(hb["trust"].to_numpy())[:, None],
                               hb["points"].to_numpy() * np.sqrt(hb["trust"].to_numpy()), rcond=None)[0]
        out.append(f"Catchers aren't priced at a premium (about {coef[2]:+.0f} points vs a non-catcher with the same bat), "
                   f"but their arm isn't priced at all: a +5 catcher costs about what a +12 does for the same bat. So a "
                   f"weak arm is an unpriced liability and a +12 a hidden bonus, which is why the worst bargains "
                   f"include weak-armed catchers like "
                   + " and ".join(f"{n} ({pos.split(',')[0]})" for n, pos in
                                  hb[hb["primary_spot"] == "C"].nsmallest(2, "surplus")[["name", "positions"]].values)
                   + ".")

    top = hb[hb["points"] <= 150].nlargest(4, "teams")
    names = ", ".join(f"{n} ({p} pts, {t} teams)" for n, p, t in zip(top["name"], top["points"], top["teams"]))
    out.append(f"Several of the most-used hitters are cheap filler, mostly +12 catchers: {names}. Their bats are well "
               f"below average ({top['raa_per_game'].mean():+.2f} runs a game); teams take them to save points for "
               f"stars while still shutting down the running game.")

    dp_rate = hb["DP"].sum() / hb["PA"].sum()
    ss, cf = tables["SS"], tables["CF"]
    out.append(f"Double plays happen on {dp_rate:.1%} of plate appearances (the model matches this by Speed once "
               f"{gb_share:.0%} of non-strikeout outs are grounders) and cost {-rv['DP']:.2f} runs each beyond the out. "
               f"A shortstop's glove moves the infield total: +0 costs {-ss[0]:.2f} runs a game vs an average one, "
               f"+5 gains {ss[5]:+.2f}. Center field matters more through throws on the bases: +0 {cf[0]:+.2f}, "
               f"+4 {cf[4]:+.2f}. Real, but small next to the bat.")

    rp = pv[(pv["staff"] == "RP") & (pv["BF"] >= 400)]
    if len(rp):
        good, other = rp[rp["command"] >= 5], rp[rp["command"] < 5]
        out.append(f"Relievers with Control 5-6 beat their price by {good['surplus'].mean():+.2f} runs per 9 on average "
                   f"(Control 4 or less: {other['surplus'].mean():+.2f}). Pitcher points track results less closely than "
                   f"hitter points, so there is more to gain from picking pitchers carefully.")
    return out


def build_data(clean: bool, write_csv: bool = True) -> dict:
    """Value every card from the pull in sd2000.RAW and return the page's data object."""
    bat = sd2000.load_hitters()
    pit = sd2000.load_pitchers()

    gb_share, dp_check = sd2000.calibrate_gb_share(bat)
    env = sd2000.league_env(bat, gb_share)
    rv = sd2000.run_values(env)
    t = bat[["1B", "2B", "3B"]].sum()
    rv["1B_mix"] = float((t["1B"] * rv["1B"] + t["2B"] * rv["2B"] + t["3B"] * rv["3B"]) / t.sum())

    # ---- hitters: game results + modelled glove ----
    hb = sd2000.value_batting(bat, rv)
    noise = sd2000.per_pa_variance(env, rv)
    sh = sd2000.shrink_to_price(hb["raa_pa"], hb["PA"], hb["teams"], hb["points"], noise)
    hb["raa_pa_shrunk"], hb["trust"] = sh["shrunk"], sh["weight"]
    hb["raa_per_game"] = hb["raa_pa_shrunk"] * rv["pa_per_inning"]
    print(f"Hitters: real edge sd {sh['talent_sd']:.4f} runs/PA, one team's situation sd {sh['team_sd']:.4f}")
    spot_avg = sd2000.spot_averages(hb)
    tables = sd2000.team_glove_tables(env, hb, spot_avg)
    steals = sd2000.steal_model(hb, rv, rv["pa_per_inning"] * 9)
    tables["C"] = steals["deter"]
    hb["glove"] = [sd2000.glove_runs(pos, tables) for pos in hb["positions"]]
    first_spot = lambda pos: next((p for p, _ in sd2000._pos_list(pos) if p in SPOTS), None)  # noqa: E731
    hb["primary_spot"] = hb["positions"].map(first_spot)
    hb["glove_primary"] = [g.get(s, 0.0) if s else 0.0 for g, s in zip(hb["glove"], hb["primary_spot"])]
    hb["value"] = hb["raa_per_game"] + hb["glove_primary"]
    hb["weight"] = hb["trust"]
    hfit = fit(hb, "value")
    hb["surplus"] = hb["value"] - (hfit["intercept"] + hfit["slope"] * hb["points"])
    # unadjusted: each card's own results as played, priced against a line fit to those results
    hb["raa_per_game_raw"] = hb["raa_pa"] * rv["pa_per_inning"]
    hb["value_raw"] = hb["raa_per_game_raw"] + hb["glove_primary"]
    raw_w = hb[["points", "value_raw"]].assign(weight=hb["PA"])
    hfit_raw = fit(raw_w, "value_raw")
    hb["surplus_raw"] = hb["value_raw"] - (hfit_raw["intercept"] + hfit_raw["slope"] * hb["points"])

    # ---- pitchers ----
    pv = sd2000.value_pitching(pit, rv)
    pv["staff"] = np.where(pv["role"] == "Starter", "SP", "RP")
    for staff, g in pv.groupby("staff"):          # starters and relievers have separate price lines
        psh = sd2000.shrink_to_price(-g["runs_vs_avg"] / g["BF"], g["BF"], g["teams"], g["points"], noise)
        pv.loc[g.index, "trust"] = psh["weight"]
        pv.loc[g.index, "runs_saved_per_9"] = psh["shrunk"] * rv["pa_per_inning"] * 9
        print(f"{staff}: real edge sd {psh['talent_sd']:.4f} runs/BF, one team's situation sd {psh['team_sd']:.4f}")
    pv["weight"] = pv["trust"]
    pfits = {}
    pv["surplus"] = np.nan
    for staff, g in pv.groupby("staff"):
        pfits[staff] = fit(g, "runs_saved_per_9")
        pv.loc[g.index, "surplus"] = g["runs_saved_per_9"] - (pfits[staff]["intercept"] + pfits[staff]["slope"] * g["points"])
    pv["runs_saved_per_9_raw"] = -pv["runs_vs_avg"] / pv["BF"] * rv["pa_per_inning"] * 9
    pfits_raw = {}
    for staff, g in pv.groupby("staff"):
        pfits_raw[staff] = fit(g[["points", "runs_saved_per_9_raw"]].assign(weight=g["BF"]), "runs_saved_per_9_raw")
        pv.loc[g.index, "surplus_raw"] = g["runs_saved_per_9_raw"] - (
            pfits_raw[staff]["intercept"] + pfits_raw[staff]["slope"] * g["points"])

    OUT.mkdir(exist_ok=True)
    if write_csv:
        hb.drop(columns=["glove"]).sort_values("surplus", ascending=False).to_csv(OUT / "sd2000_hitters.csv", index=False)
        pv.sort_values("surplus", ascending=False).to_csv(OUT / "sd2000_pitchers.csv", index=False)

    total_teams = int(sd2000.read_meta().get("teams_total", hb["teams"].max()))
    meta = sd2000.read_meta()
    r = lambda x, d=4: None if pd.isna(x) else round(float(x), d)  # noqa: E731
    hitters = [{
        "n": x["name"], "y": int(x["year"]), "t": x["team"], "p": int(x["points"]), "ob": int(x["command"]),
        "sp": None if pd.isna(x["speed"]) else int(x["speed"]), "pos": x["positions"],
        "tm": int(x["teams"]), "g": int(x["G"]), "pa": int(x["PA"]), "hr": int(x["HR"]), "sb": int(x["SB"]),
        "cs": int(x["CS"]), "dp": int(x["DP"]), "bb": int(x["BB"]), "so": int(x["SO"]),
        "obp": r(x["obp"], 3), "slg": r(x["slg"], 3), "bat": r(x["raa_per_game"]), "braw": r(x["raa_per_game_raw"]), "sraw": r(x["surplus_raw"]), "run": r(x["running_runs"] / max(x["G"], 1)),
        "gl": {k: r(v) for k, v in x["glove"].items()}, "v": r(x["value"]), "s": r(x["surplus"]),
        "ver": x["versions"], "pr": x["points_range"], "img": card_images(x, "HITTER"), "tr": r(x["trust"], 2), "_k": x["key"],
    } for _, x in hb.iterrows()]
    pitchers = [{
        "n": x["name"], "y": int(x["year"]), "t": x["team"], "p": int(x["points"]), "ctl": int(x["command"]),
        "ip": None if pd.isna(x["ip"]) else int(x["ip"]), "role": x["role"], "tm": int(x["teams"]),
        "g": int(x["G"]), "gs": int(x["GS"]), "ipt": r(x["IP"], 1), "era": r(x["era"], 2),
        "whip": r((x["H"] + x["BB"]) / x["IP"] if x["IP"] else np.nan, 3), "k9": r(x["SO"] * 9 / x["IP"] if x["IP"] else np.nan, 2),
        "bf": int(x["BF"]), "v": r(x["runs_saved_per_9"]), "s": r(x["surplus"]),
        "vraw": r(x["runs_saved_per_9_raw"]), "sraw": r(x["surplus_raw"]),
        "ver": x["versions"], "pr": x["points_range"], "img": card_images(x, "PITCHER"), "tr": r(x["trust"], 2), "_k": x["key"],
    } for _, x in pv.iterrows()]
    findings = make_findings(hb, pv, rv, tables, steals, gb_share, sh)
    for f in findings:
        print("-", f)
    data = {
        "meta": {**meta, "clean": clean, "teams_total": total_teams,
                 "league_runs_per_9": round(rv["runs_per_9"], 2),
                 "rv": {k: round(v, 3) for k, v in rv.items() if k in ("1B", "2B", "3B", "HR", "BB", "SO", "OUT", "SB", "CS", "DP")},
                 "arm_table": {str(k): round(v, 3) for k, v in steals["deter"].items()},
                 "arm_table_fixed": {str(k): round(v, 3) for k, v in steals["fixed"].items()},
                 "steal_threshold": steals["T"], "gb_share": round(gb_share, 3),
                 "glove_tables": {sp: {str(k): round(v, 3) for k, v in t.items()} for sp, t in tables.items() if sp != "C"},
                 "findings": findings,
                 "spot_avg": {k: round(v, 2) for k, v in spot_avg.items()},
                 "catalog_cards": int(sd2000.read_meta().get("catalog_cards", 0))},
        "fit": {"hitters": hfit, **pfits}, "fit_raw": {"hitters": hfit_raw, **pfits_raw},
        "hitters": hitters, "pitchers": pitchers,
    }
    print(f"League: {rv['runs_per_9']:.2f} runs/9; run values " + ", ".join(f"{k} {rv[k]:+.3f}" for k in ("1B", "2B", "HR", "BB", "OUT", "SB", "CS", "DP")))
    print(f"Grounder share calibrated to real double plays: {gb_share:.3f}")
    print(dp_check[["speed", "real_dp_per_pa", "model_dp_per_pa"]].round(4).to_string())
    print(f"Steal threshold T = {steals['T']}; check by Speed:")
    print(steals["check"].round(3).to_string(index=False))
    print("Catcher arm, with deterrence: " + ", ".join(f"+{k} {v:+.3f}" for k, v in steals["deter"].items()))
    print("Catcher arm, fixed attempts:  " + ", ".join(f"+{k} {v:+.3f}" for k, v in steals["fixed"].items()))
    for sp in ("1B", "2B", "3B", "SS", "LF/RF", "CF"):
        print(f"{sp:>5} (avg +{spot_avg[sp]:.1f}): " + ", ".join(f"+{k} {v:+.3f}" for k, v in tables[sp].items()))
    print(f"{len(hb)} hitters, {len(pv)} pitchers valued")
    return data


NO_SELF_PLAY = ROOT / "data" / "raw" / "no_self_play"


def add_self_share(data: dict, data_ns: dict, ns_pa: pd.Series, ns_ip: pd.Series) -> None:
    """Give each card "sf": the share of its plate appearances (hitters) or innings (pitchers) that came
    in self-play. Both pulls show the all-games figure, so the number doesn't change with the switch.
    The no-self-play side is read from the raw pull, so a team whose games with the card were nearly
    all self-play counts as 0 there (it falls under 80 AB / 23 IP), not as missing."""
    share = {}
    for kind, size, ns in (("hitters", "pa", ns_pa), ("pitchers", "ipt", ns_ip)):
        for c in data[kind]:
            tot = c[size] or 0
            if tot > 0:
                share[c["_k"]] = round(min(1.0, max(0.0, 1 - float(ns.get(c["_k"], 0)) / tot)), 2)
    for d in (data, data_ns):
        for c in d["hitters"] + d["pitchers"]:
            c["sf"] = share.get(c["_k"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="include the flagged teams")
    args = ap.parse_args()
    clean = not args.all

    data = build_data(clean)
    # Same cards and rules, with games a player played against his own team left out
    # (data/raw/no_self_play/, same three files). The page's "Include self-play" box switches between them.
    data_ns = None
    if (NO_SELF_PLAY / "sd2000_hitters.psv").exists():
        print("\n==== Without self-play ====")
        all_raw, sd2000.RAW = sd2000.RAW, NO_SELF_PLAY
        try:
            data_ns = build_data(clean, write_csv=False)
            ns_pa = sd2000.load_hitters().set_index("key")["PA"]
            ns_ip = sd2000.load_pitchers().set_index("key")["IP"]
        finally:
            sd2000.RAW = all_raw
        add_self_share(data, data_ns, ns_pa, ns_ip)
    for d in (data, data_ns):
        for c in (d or {}).get("hitters", []) + (d or {}).get("pitchers", []):
            c.pop("_k", None)

    # explorer/sd2000.html is the whole page (same file as the live site's index.html, with the data
    # swapped for __DATA__ / __DATA_NOSELF__ and the share-card text for __OG_DESC__).
    template = (ROOT / "explorer" / "sd2000.html").read_text(encoding="utf-8")
    m = data["meta"]
    og = (f"{len(data['hitters']) + len(data['pitchers']):,} cards valued from real games across {m['teams_total']:,} teams: "
          "who uses them, what they did, and which are bargains for their points.")
    template = template.replace("__OG_DESC__", og)
    js = lambda d: json.dumps(d, separators=(",", ":")).replace("</", "<\\/")  # noqa: E731

    def public(d):
        if d is None:
            return None
        d = json.loads(json.dumps(d))
        d["meta"].pop("flagged", None)   # other players' team names stay out of the public page
        return d

    out = OUT / "showdown2000-explorer.html"
    out.write_text(template.replace("__DATA_NOSELF__", js(data_ns)).replace("__DATA__", js(data)), encoding="utf-8")
    site = OUT / "site"
    site.mkdir(exist_ok=True)
    page = template.replace("__DATA_NOSELF__", js(public(data_ns))).replace("__DATA__", js(public(data)))
    (site / "index.html").write_text(page, encoding="utf-8", newline="\n")
    print(f"Wrote {out} and {site / 'index.html'} ({len(page.encode()) / 1e6:.2f} MB)"
          + ("" if data_ns else "; no data/raw/no_self_play/, so the self-play switch is hidden"))


if __name__ == "__main__":
    main()
