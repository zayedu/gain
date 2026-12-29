from gain.benchmark import audit, benchmark
from gain.environment import situations


def test_paired(pair, tmp_path):
    states = list(situations({t.id: t for t in pair}))
    result = benchmark(states, ["random", "heuristic"], {}, tmp_path / "run.jsonl")
    assert result["policies"]["random"]["n"] == 2
    assert result["paired"]["random minus heuristic"]["n"] == 2
    assert audit(states)["component_variance"]["downbeat"] == 0
