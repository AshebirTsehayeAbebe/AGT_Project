import networkx as nx
from PIL import Image

from strategic_game.experiments.drawings import save_animation, save_drawings


def test_drawings_work_on_any_graph(tmp_path):
    save_drawings(nx.path_graph(["A", "B", "C"]), "path", folder=tmp_path)

    assert {file.name for file in tmp_path.iterdir()} == {
        "path_network.png",
        "path_best_response.gif",
        "path_fictitious_play.gif",
        "path_regret_matching.gif",
    }


def test_animation_has_one_frame_per_round_and_plays_once(tmp_path):
    history = [{0: 0, 1: 0}, {0: 1, 1: 0}, {0: 0, 1: 1}]
    path = tmp_path / "edge.gif"

    save_animation(
        nx.path_graph(2), {0: (0, 0), 1: (1, 0)}, history, "Edge", path
    )

    with Image.open(path) as animation:
        assert animation.n_frames == 3
        assert "loop" not in animation.info