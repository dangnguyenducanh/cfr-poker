"""M5: cross-check against DeepMind's OpenSpiel.

  python scripts/crosscheck.py det --game leduc --variant cfr_plus [--long]
        OpenSpiel's solver and ours, same iteration count, exploitability of the average policy of each
        -> results/crosscheck.csv (game, variant, iteration, ours_chips, openspiel_chips, abs_diff, rel_diff).
        Required checkpoints: 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000. --long adds later ones
        (Kuhn up to 1e5, Leduc up to 1e4: the horizons of the README table); those are reported, not required.
  python scripts/crosscheck.py br
        OpenSpiel's exploitability() run on OUR policies, converted to its TabularPolicy by a lockstep walk
        of both game trees -> results/crosscheck_br.csv. Tests our best response, independent of any solver.
  python scripts/crosscheck.py es
        external-sampling MCCFR, ours (fast engine) vs OpenSpiel C++, seeds 0-4, 1e4 / 1e5 / 1e6 iterations
        -> results/crosscheck_es.csv
  python scripts/crosscheck.py summary
        the numbers the README quotes -> results/crosscheck_summary.json

"Ours" is the fast engine. It equals the reference engine bit for bit (tests/test_fast.py, and the committed
curves in results/convergence_*.csv are equal to rel 1e-8), so this is also a check of the reference engine.
Rows of the (game, variant) just run replace the old rows of the same pair, so the jobs can run in parallel.
"""
import argparse
import csv
import fcntl
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from cfr import fast  # noqa: E402
from cfr.best_response import exploitability as np_exploitability  # noqa: E402
from cfr.best_response import policy_to_array  # noqa: E402
from cfr.games import Kuhn, Leduc, kuhn_equilibrium  # noqa: E402
from cfr.tree import build_tree  # noqa: E402

GAMES = {"kuhn": Kuhn, "leduc": Leduc}
OS_NAME = {"kuhn": "kuhn_poker", "leduc": "leduc_poker"}
VARIANTS = ("cfr", "cfr_linavg", "cfr_plus", "lcfr", "dcfr")
REQUIRED = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
LONG = {"kuhn": (2000, 5000, 10_000, 20_000, 50_000, 100_000), "leduc": (2000, 5000, 10_000)}
ES_ITERS = (10_000, 100_000, 1_000_000)
ES_SEEDS = range(5)
RES = ROOT / "results"


def merge_csv(path, header, rows, same_group):
    """Rewrite `path`: keep old rows for which same_group(row) is False, add `rows`. Under a lock."""
    with open(RES / ".convergence.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = []
        if path.exists():
            with open(path) as f:
                next(f)
                old = [r for r in csv.reader(f) if not same_group(r)]
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(old + [[str(x) for x in r] for r in rows])


def read_csv(name):
    with open(RES / name) as f:
        return list(csv.DictReader(f))


# ----------------------------------------------------------------------------------------------------------
# deterministic solvers
# ----------------------------------------------------------------------------------------------------------

def openspiel_solver(variant, game):
    import pyspiel
    from open_spiel.python.algorithms import cfr, discounted_cfr
    return {"cfr": pyspiel.CFRSolver, "cfr_plus": pyspiel.CFRPlusSolver,
            "lcfr": discounted_cfr.LCFRSolver, "dcfr": discounted_cfr.DCFRSolver,
            # SPEC 3.4: plain regret matching with linear averaging, alternating updates
            "cfr_linavg": lambda g: cfr._CFRSolver(g, regret_matching_plus=False, alternating_updates=True,
                                                   linear_averaging=True)}[variant](game)


def det(game_name, variant, long):
    import pyspiel
    from open_spiel.python.algorithms import exploitability as os_expl
    grid = sorted(set(REQUIRED) | (set(LONG[game_name]) if long else set()))
    os_game = pyspiel.load_game(OS_NAME[game_name])
    theirs = openspiel_solver(variant, os_game)
    tree = build_tree(GAMES[game_name]())
    ours = fast.FastCFR(tree, variant)
    rows, done = [], 0
    for t in grid:
        ours.run(t - done)
        for _ in range(t - done):
            theirs.evaluate_and_update_policy()
        done = t
        e_ours = fast.exploitability(tree, ours.average_sigma())
        e_them = os_expl.exploitability(os_game, theirs.average_policy())
        rows.append([game_name, variant, t, e_ours, e_them, abs(e_ours - e_them), abs(e_ours - e_them) / e_them])
        print(*rows[-1], flush=True)
    merge_csv(RES / "crosscheck.csv",
              ["game", "variant", "iteration", "ours_chips", "openspiel_chips", "abs_diff", "rel_diff"],
              rows, lambda r: r[0] == game_name and r[1] == variant)


# ----------------------------------------------------------------------------------------------------------
# best response: OpenSpiel's exploitability() on our policies
# ----------------------------------------------------------------------------------------------------------

def infoset_map(game, os_game):
    """Walk our game and OpenSpiel's side by side. Returns {OpenSpiel information-state string: our infoset key}.

    Asserts at every node that player, legal actions and chance outcomes agree, and that an OpenSpiel infoset
    never maps to two of ours. Suited Leduc is one to one (936); with merge_suits=True many OpenSpiel infosets
    map to one of ours (936 -> 288).
    """
    out = {}

    def walk(mine, theirs):
        if game.is_terminal(mine):
            assert theirs.is_terminal()
            return
        if game.is_chance(mine):
            assert theirs.is_chance_node()
            moves = [o for o, _ in game.chance_outcomes(mine)]
            assert moves == [o for o, _ in theirs.chance_outcomes()]
        else:
            assert game.player(mine) == theirs.current_player()
            moves = game.legal_actions(mine)
            assert moves == theirs.legal_actions()
            os_key, my_key = theirs.information_state_string(), game.infoset_key(mine)
            assert out.setdefault(os_key, my_key) == my_key, (os_key, my_key, out[os_key])
        for a in moves:
            walk(game.next_state(mine, a), theirs.child(a))

    walk(game.initial_state(), os_game.new_initial_state())
    return out


def to_openspiel_policy(tree, sigma, os_game, mapping):
    """Our sigma[n_infosets, max_actions] -> OpenSpiel TabularPolicy (columns are positions in the infoset's action list)."""
    from open_spiel.python import policy as os_policy
    tp = os_policy.TabularPolicy(os_game)
    index = {k: i for i, k in enumerate(tree.infoset_keys)}
    assert set(mapping.values()) == set(index), "every infoset of ours must be reached by the walk"
    for os_key, my_key in mapping.items():
        I = index[my_key]
        row = tp.state_lookup[os_key]
        tp.action_probability_array[row, :] = 0.0
        for col, a in enumerate(tree.infoset_actions[I]):
            tp.action_probability_array[row, a] = sigma[I, col]
    return tp


def random_sigma(tree, seed):
    """A strictly positive random policy: Dirichlet(1) at every infoset."""
    rng = np.random.default_rng(seed)
    sigma = np.zeros((tree.n_infosets, tree.max_actions))
    for I in range(tree.n_infosets):
        m = tree.infoset_n_actions[I]
        sigma[I, :m] = rng.dirichlet(np.ones(m))
    return sigma


def policies(game_name, tree):
    """Name -> sigma for the best-response check. Solver policies come from the fast engine."""
    out = {"uniform": policy_to_array(tree, {}), "random_seed0": random_sigma(tree, 0)}
    s = fast.FastCFR(tree, "cfr"); s.run(100); out["cfr@100"] = s.average_sigma()
    s = fast.FastCFR(tree, "cfr_plus"); s.run(1000); out["cfr_plus@1000"] = s.average_sigma()
    s = fast.FastES(tree, 0); s.run(100_000); out["es_mccfr@1e5_seed0"] = s.average_sigma()
    if game_name == "kuhn":
        out["analytic_alpha0.2"] = policy_to_array(tree, kuhn_equilibrium(0.2))
    return out


def br():
    import pyspiel
    from open_spiel.python.algorithms import exploitability as os_expl
    rows = []
    for label, game_name, merge in (("kuhn", "kuhn", False), ("leduc", "leduc", False), ("leduc_merged", "leduc", True)):
        game = Kuhn() if game_name == "kuhn" else Leduc(merge_suits=merge)
        os_game = pyspiel.load_game(OS_NAME[game_name])
        tree = build_tree(game)
        mapping = infoset_map(game, os_game)
        print(f"{label}: {len(mapping)} OpenSpiel infosets -> {tree.n_infosets} of ours", flush=True)
        for name, sigma in policies(game_name, tree).items():
            e_np = np_exploitability(tree, sigma)
            e_fast = fast.exploitability(tree, sigma)
            e_os = os_expl.exploitability(os_game, to_openspiel_policy(tree, sigma, os_game, mapping))
            rows.append([label, name, tree.n_infosets, len(mapping), e_np, e_fast, e_os, abs(e_np - e_os)])
            print(*rows[-1], flush=True)
    with open(RES / "crosscheck_br.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game", "policy", "our_infosets", "openspiel_infosets", "ours_numpy_chips", "ours_fast_chips",
                    "openspiel_chips", "abs_diff"])
        w.writerows(rows)


# ----------------------------------------------------------------------------------------------------------
# external-sampling MCCFR
# ----------------------------------------------------------------------------------------------------------

def es():
    import pyspiel
    from open_spiel.python.algorithms import exploitability as os_expl
    rows = []
    for game_name in GAMES:
        os_game = pyspiel.load_game(OS_NAME[game_name])
        tree = build_tree(GAMES[game_name]())
        fast.FastES(tree, 0).run(2)  # numba compile outside everything
        for seed in ES_SEEDS:
            for engine in ("ours_fast", "openspiel_cpp"):
                solver = fast.FastES(tree, seed) if engine == "ours_fast" else pyspiel.ExternalSamplingMCCFRSolver(os_game, seed)
                done = 0
                for t in ES_ITERS:
                    if engine == "ours_fast":
                        solver.run(t - done)
                        e = fast.exploitability(tree, solver.average_sigma())
                    else:
                        for _ in range(t - done):
                            solver.run_iteration()
                        e = os_expl.exploitability(os_game, solver.average_policy())
                    done = t
                    rows.append([game_name, engine, seed, t, 1000 * e])
                    print(*rows[-1], flush=True)
    with open(RES / "crosscheck_es.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game", "engine", "seed", "iteration", "exploitability_mbb"])
        w.writerows(rows)


# ----------------------------------------------------------------------------------------------------------
# summary
# ----------------------------------------------------------------------------------------------------------

def summary():
    out = {"deterministic": {}, "best_response": {}, "es_mccfr": {}}
    det_rows = read_csv("crosscheck.csv")
    for game in GAMES:
        for variant in VARIANTS:
            rows = [r for r in det_rows if r["game"] == game and r["variant"] == variant]
            req = [r for r in rows if int(r["iteration"]) in REQUIRED]
            beyond = [r for r in rows if int(r["iteration"]) > 1000]
            out["deterministic"][f"{game}/{variant}"] = {
                "required_checkpoints": len(req),
                "max_rel_diff_to_1000": max(float(r["rel_diff"]) for r in req),
                "beyond_1000": {r["iteration"]: float(r["rel_diff"]) for r in beyond},
            }
    out["deterministic"]["max_rel_diff_to_1000_all"] = max(
        v["max_rel_diff_to_1000"] for k, v in out["deterministic"].items() if "/" in k)
    br_rows = read_csv("crosscheck_br.csv")
    out["best_response"] = {"max_abs_diff": max(float(r["abs_diff"]) for r in br_rows), "policies_checked": len(br_rows)}
    es_rows = read_csv("crosscheck_es.csv")
    for game in GAMES:
        for t in ES_ITERS:
            med = {}
            for engine in ("ours_fast", "openspiel_cpp"):
                v = [float(r["exploitability_mbb"]) for r in es_rows
                     if r["game"] == game and r["engine"] == engine and int(r["iteration"]) == t]
                assert len(v) == len(ES_SEEDS)
                med[engine] = statistics.median(v)
            out["es_mccfr"][f"{game}/{t}"] = {"ours_median_mbb": med["ours_fast"], "openspiel_median_mbb": med["openspiel_cpp"],
                                              "ratio": med["ours_fast"] / med["openspiel_cpp"]}
    (RES / "crosscheck_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["det", "br", "es", "summary"])
    ap.add_argument("--game", choices=GAMES)
    ap.add_argument("--variant", choices=VARIANTS)
    ap.add_argument("--long", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    if a.mode == "det":
        det(a.game, a.variant, a.long)
    else:
        {"br": br, "es": es, "summary": summary}[a.mode]()
    print(f"done in {time.time() - t0:.1f} s")
