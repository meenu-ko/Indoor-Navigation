"""Run the parser on one page and keep its internals for build_building.py.

  python run_floor.py PDF PAGE SCALE NAME        NAME must be <prefix>_p<page>, e.g. jsw_p2
                                                 SCALE is like "1/16in=1ft", "0.2222ft/pt" or "auto"

If the printed room areas show the scale is wrong for this page (some buildings draw
one floor at a different scale, and some PDFs were shrunk to fit the paper), the page
is parsed again at the corrected scale.
"""
import math, pickle, sys
import parse_floorplan as pf

STANDARD = {"1/32in=1ft": 1 / (72 / 32), "3/64in=1ft": 1 / (72 * 3 / 64), "1/16in=1ft": 1 / (72 / 16),
            "3/32in=1ft": 1 / (72 * 3 / 32), "1/8in=1ft": 1 / (72 / 8), "1in=10ft": 10 / 72, "1in=20ft": 20 / 72,
            "1in=30ft": 30 / 72, "1in=40ft": 40 / 72, "1in=50ft": 50 / 72, "1in=60ft": 60 / 72}

pdf, page, scale, name = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
auto = scale.lower() == "auto"       # no scale given: start from door widths, then check against room areas
res = pf.run(pdf, page, None if auto else scale, 'floors', name)
ac = res["scale"].get("area_check")
fixed = None
if auto and ac and ac["rooms_compared"] >= 8:
    est = res["scale"]["ft_per_pt"] * math.sqrt(0.92 / ac["median_measured_over_label"])
    near = min(STANDARD, key=lambda s: abs(STANDARD[s] - est))
    fixed = near if abs(STANDARD[near] - est) < 0.06 * est else f"{est:.5f}ft/pt"
    if abs(pf.parse_scale(fixed) - res["scale"]["ft_per_pt"]) < 0.03 * est:
        fixed = None                                  # the door estimate was already right
    else:
        print(f"Scale from door widths was off (rooms measure {ac['median_measured_over_label']:.2f}x "
              f"their printed area). Parsing again at {fixed}.", flush=True)
        res = pf.run(pdf, page, fixed, 'floors', name)
        fixed = None
    ac = None
if ac and ac["rooms_compared"] >= 8 and not 0.8 < ac["median_measured_over_label"] < 1.12:
    # measured floor area runs a little under the printed area even at the right scale
    est = res["scale"]["ft_per_pt"] * math.sqrt(0.92 / ac["median_measured_over_label"])
    near = min(STANDARD, key=lambda s: abs(STANDARD[s] - est))
    fixed = near if abs(STANDARD[near] - est) < 0.06 * est else f"{est:.5f}ft/pt"
    # a second opinion from door widths: only switch if the new scale agrees with it better
    dk = res["scale"].get("from_doors_ft_per_pt")
    new_k, old_k = pf.parse_scale(fixed), res["scale"]["ft_per_pt"]
    if dk and abs(math.log(dk / new_k)) >= abs(math.log(dk / old_k)):
        fixed = None
        print("The printed room areas disagree with the scale, but the door widths agree with it. Keeping it.", flush=True)
if fixed:
    print(f"Scale {scale} doesn't fit this page (rooms measure {ac['median_measured_over_label']:.2f}x "
          f"their printed area). Parsing again at {fixed}.", flush=True)
    res = pf.run(pdf, page, fixed, 'floors', name)
D = {k: pf.DEBUG[k] for k in ('reg', 'walk', 'k', 'roi', 'linework', 'assumed', 'walls', 'outdoor')}
pickle.dump(D, open(f'floors/{name}.pkl', 'wb'))
