"""ML surrogate: `warp-lab train-surrogate`, `warp-lab prefilter-demo`.

`features.py` turns raw candidate params (cheap) into a fixed-length
vector; `dataset.py` pulls (params, score) pairs straight from whatever
is in the DB already; `surrogate.py` is a RandomForestRegressor per
target field; `prefilter.py` demonstrates the actual point — use the
surrogate to cheaply rank a big batch, then only run the real
finite-difference physics pipeline on the promising subset.
"""
