"""Run the parser on one page and keep its internals for build_building.py."""
import sys, pickle
import parse_floorplan as pf
pdf, page, scale, name = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
res = pf.run(pdf, page, scale, 'floors', name)
D = {k: pf.DEBUG[k] for k in ('reg', 'walk', 'k', 'roi', 'linework', 'assumed', 'walls', 'outdoor')}
pickle.dump(D, open(f'floors/{name}.pkl', 'wb'))
