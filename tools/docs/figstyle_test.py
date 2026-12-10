#!/usr/bin/env python3
"""Tests of the legend/data overlap check of tools/docs/figstyle.py (run by tools/dev/precheck.sh)."""
import pathlib
import sys
import tempfile
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import figstyle  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


def overlaps(plot, loc):
    fig, ax = plt.subplots(figsize=(4, 3))
    plot(ax)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.legend(loc=loc)
    found = figstyle.legend_overlaps(fig)
    plt.close(fig)
    return found


class LegendOverlaps(unittest.TestCase):
    def test_line_through_the_legend(self):
        self.assertEqual(overlaps(lambda ax: ax.plot([0, 10], [9, 9], label="a"), "upper right"),
                         ["legend touches Line2D 'a'"])
        self.assertEqual(overlaps(lambda ax: ax.plot([0, 10], [9, 9], label="a"), "lower right"), [])

    def test_segment_between_points_outside_the_legend(self):
        self.assertTrue(overlaps(lambda ax: ax.plot([0, 10], [10, 0], label="a"), "center"))

    def test_step_line_whose_points_miss_the_legend(self):
        # particle_fluxes (#1755): the riser of a step line crossed the legend between two data points
        step = lambda ax: ax.plot([1, 9], [1, 9], drawstyle="steps-post", label="a")
        self.assertTrue(overlaps(step, "lower right"))
        self.assertEqual(overlaps(lambda ax: ax.plot([1, 9], [1, 9], linestyle="none", label="a"), "lower right"), [])

    def test_markers_reach_by_their_size(self):
        near = lambda ms: lambda ax: ax.plot([9.6], [9.6], "o", ms=ms, label="a")
        self.assertTrue(overlaps(near(30), "upper right"))

    def test_step_histograms_scatter_and_filled_areas(self):
        self.assertTrue(overlaps(lambda ax: ax.stairs([1, 9.5], [0, 5, 10], label="a"), "upper right"))
        self.assertEqual(overlaps(lambda ax: ax.stairs([1, 1], [0, 5, 10], label="a"), "upper right"), [])
        self.assertTrue(overlaps(lambda ax: ax.scatter([9.5], [9.5], s=100, label="a"), "upper right"))
        self.assertEqual(overlaps(lambda ax: ax.scatter([0.5], [0.5], s=100, label="a"), "upper right"), [])
        self.assertTrue(overlaps(lambda ax: ax.fill_between([0, 10], [0, 0], [10, 10], label="a"), "center"))

    def test_axes_frame_is_not_data(self):
        self.assertEqual(overlaps(lambda ax: ax.plot([0, 1], [0, 1], label="a"), "upper right"), [])

    def test_bars(self):
        self.assertTrue(overlaps(lambda ax: ax.bar([8], [10], label="a"), "upper right"))
        self.assertTrue(overlaps(lambda ax: ax.bar([5], [10], width=10, label="a"), "center"))
        self.assertEqual(overlaps(lambda ax: ax.bar([2], [5], label="a"), "upper right"), [])

    def test_save_refuses_an_overlap_unless_allowed(self):
        def draw(P):
            fig, ax = plt.subplots()
            ax.plot([0, 10], [9.5, 9.5], label="a")
            ax.set_ylim(0, 10)
            ax.legend(loc="upper right")
            return fig
        with tempfile.TemporaryDirectory() as out:
            with self.assertRaisesRegex(RuntimeError, "legend touches Line2D 'a'"):
                figstyle.save("x", draw, out=pathlib.Path(out))
            figstyle.save("x", draw, out=pathlib.Path(out), legend_overlap_ok=True)
            self.assertEqual(len(list(pathlib.Path(out).glob("x-*.svg"))), len(figstyle.THEMES))


if __name__ == "__main__":
    unittest.main()
