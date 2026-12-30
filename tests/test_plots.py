from strategic_game.experiments.comparison import compare_algorithms
from strategic_game.experiments.plots import save_figures


def test_both_figures_are_saved(tmp_path):
    data = compare_algorithms(sizes=(10, 20), seeds=range(2))

    save_figures(data, tmp_path)

    assert {file.name for file in tmp_path.iterdir()} == {
        "part1_guards.png",
        "part1_rounds.png",
    }