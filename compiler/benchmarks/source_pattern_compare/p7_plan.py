"""One P7 design, no executable inputs, process creation, or measurement."""
from fractions import Fraction


ROLES = ("O1", "O2", "Q1", "Q2")
PRODUCTS = (*ROLES, "OC", "QC", "QE")
PAIRS = (
    ("discovery", ("O1:O2", "O1:Q1", "O2:O1", "Q1:O1",
                   "Q2:Q1", "Q2:O2", "Q1:Q2", "O2:Q2")),
    ("confirmation", ("O1:Q1", "Q2:Q1", "O2:Q2", "O2:O1",
                      "Q2:O2", "O1:O2", "Q1:O1", "Q1:Q2")),
)
BASE = "25fb987aa413ab245fda58222214b6d931b7ac1b"
PRODUCER = "344c254e98ab4b36744c262320c68857b2d5041f"
SOURCE_SHA = "4cc1535d74526933e359cc08aba6a7788b0d3f020dce421ff32e21192c004f5d"
PREP_COMMANDS, PREP_SECONDS, AUDIT_SECONDS = 76, 300, 180
PROCESS_SECONDS, COLLECTION_SECONDS = 20, 180
RAW_CAP, ARTIFACT_CAP = 64 << 20, 256 << 20


def order():
    return [dict(block=block, pair=i, position=j, role=role, cell=0)
            for block, pairs in PAIRS for i, pair in enumerate(pairs)
            for j, role in enumerate(pair.split(":"))]


def slots():
    return [dict(endpoint="initial", role="O1"), *order(), dict(endpoint="final", role="Q1")]


def plan():
    return dict(schema="p7.plan.v1", canonical_method=BASE, producer=PRODUCER,
                rendered_source=SOURCE_SHA, native_abi="p6.native.v1", mkn=[33, 35, 37],
                tiles=[5, 3], repetitions=512, warmups=1, measured=5, cpu=2,
                seed=0x4D44534C50310001, clock="CLOCK_MONOTONIC",
                interval="source-region-call-return+Result-move;retained-ownership;release-excluded",
                estimator="sum of every measured wall_ns / 2560", floor_ns=1_000_000,
                null_limit=[11, 10], stability_limit=[6, 5], materiality=[3, 2],
                environment={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "OMP_NUM_THREADS": "1",
                             "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
                instances=list(PRODUCTS), schedule=slots(), prepare_commands=PREP_COMMANDS,
                prepare_directory_queries=1,collection_directory_queries=1,audit_children=0,
                prepare_seconds=PREP_SECONDS, prepare_child_seconds=60, experiment_children=34,
                process_seconds=PROCESS_SECONDS, collection_seconds=COLLECTION_SECONDS, audit_seconds=AUDIT_SECONDS,
                payload_cap=64 << 20, raw_cap=RAW_CAP, artifact_cap=ARTIFACT_CAP,
                ownership="one trusted collector; no policy or equivalence claim")


def judge(elapsed):
    if type(elapsed) is not list or len(elapsed) != 32:
        raise ValueError("incomplete P7 process inventory")
    sums = []
    for group in elapsed:
        if type(group) is not list or len(group) != 5 or any(
                type(x) is not int or not 1 <= x <= PROCESS_SECONDS*10**9 for x in group):
            raise ValueError("invalid or missing measured wall interval")
        sums.append(sum(group))
    observations = dict(O2_O1=[], Q2_Q1=[], Q1_O1=[], Q2_O2=[])
    schedule = order()
    for i in range(0, 32, 2):
        pair = {schedule[j]["role"]: sums[j] for j in (i, i+1)}
        [(key, quotient)] = [(key, Fraction(pair[top], pair[bottom])) for key in observations
                             for top, bottom in [key.split("_")] if top in pair and bottom in pair]
        observations[key].append(quotient)
    failed = []
    if any(x < 1_000_000 for group in elapsed for x in group):
        failed.append("floor")
    def stable(group):
        return max(group)*5 <= min(group)*6
    for key in ("O2_O1", "Q2_Q1"):
        if any(not Fraction(10,11) <= x <= Fraction(11,10) for x in observations[key]):
            failed.append(key+"-null")
        if not stable(observations[key]):
            failed.append(key+"-stability")
    primary = observations["Q1_O1"] + observations["Q2_O2"]
    if not stable(primary):
        failed.append("primary-stability")
    for publication_or_kind in (*ROLES, "O", "Q"):
        if not stable([s for s, row in zip(sums, schedule)
                       if row["role"].startswith(publication_or_kind)]):
            failed.append(publication_or_kind+"-stability")
    categories = {"MATERIALLY_LOWER" if x <= Fraction(2,3) else
                  "MATERIALLY_HIGHER" if x >= Fraction(3,2) else "NO_COARSE_SEPARATION" for x in primary}
    if len(categories) != 1:
        failed.append("mixed-primary-categories")
    ratio = lambda r: [r.numerator, r.denominator]
    return dict(status="INCONCLUSIVE" if failed else "QUALIFIED",
                category=None if failed else next(iter(categories)), failures=failed,
                process_mean_ns=[ratio(Fraction(s, 2560)) for s in sums],
                contrasts={k:[ratio(v) for v in values] for k, values in observations.items()})
