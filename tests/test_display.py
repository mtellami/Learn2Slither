import unittest
from unittest.mock import Mock, patch

from src.display import CELL_SIZE, Display


class DisplayTests(unittest.TestCase):
    def test_board_window_has_readable_cell_dimensions(self):
        self.assertEqual(CELL_SIZE, 128)

    def make_display(self, step_by_step):
        display = Display.__new__(Display)
        display.root = Mock()
        display.canvas = Mock()
        display.step_by_step = step_by_step
        display.delay = 25
        display.ready = False
        display.space_down = False
        display.space_release_id = None
        if step_by_step:
            display.button = Mock()
        return display

    def test_timed_mode_schedules_each_move_and_session(self):
        display = self.make_display(False)
        session = Mock()
        session.summary = None
        display.session = session
        display.report_summary = Mock()
        display.render = Mock()
        display.ready = True
        display.advance()
        session.advance.assert_called_once()
        self.assertEqual(
            display.root.after.call_args.args,
            (25, display.advance),
        )
        session.summary = object()
        display.advance()
        display.report_summary.assert_called_once_with(session.summary)
        self.assertEqual(display.root.after.call_args.args,
                         (25, display.start_session))

    def test_step_mode_advances_once_and_waits_for_each_input(self):
        display = self.make_display(True)
        session = Mock()
        session.summary = None
        display.session = session
        display.render = Mock()
        display.ready = True
        display.advance()
        session.advance.assert_called_once()
        display.root.after.assert_not_called()

        display.ready = False
        display.ready = True
        display.space_press(None)
        display.space_press(None)
        self.assertTrue(display.space_down)
        self.assertEqual(session.advance.call_count, 2)
        display.space_release(None)
        display.root.after_idle.assert_called_once_with(display.reset_space)

    def test_button_and_space_share_the_single_move_callback(self):
        display = self.make_display(True)
        display.advance = Mock()
        display.button_command = display.advance
        display.button_command()
        display.space_press(None)
        display.space_press(None)
        self.assertEqual(display.advance.call_count, 2)

    def test_timed_render_refreshes_canvas_after_every_action(self):
        display = self.make_display(False)
        session = Mock()
        session.summary = None
        display.session = session
        display.report_summary = Mock()
        display.render = Mock()
        display.ready = True
        with patch("src.display.show_vision"):
            display.advance()
        display.render.assert_called_once_with(session.board)
