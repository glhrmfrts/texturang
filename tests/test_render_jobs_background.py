import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from typing import Tuple

import pygame

from texturang.model import Connection, Project, ProjectRenderJob, TextureGraph
from texturang.nodes import create_node, load_node_modules
from texturang.ui import TexturangApp


class TestRenderJobsBackground(unittest.TestCase):
    def setUp(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.init()
        load_node_modules()
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()
        pygame.quit()

    def _create_test_app(self, num_textures: int = 2, num_frames: int = 2) -> Tuple[TexturangApp, ProjectRenderJob]:
        textures = []
        for i in range(num_textures):
            t = TextureGraph(id=f"t{i}", name=f"Texture_{i}", width=128, height=128)
            n_col = create_node("ConstantColor", 20, 20, color=(100 + i * 20, 120, 140))
            n_out = create_node("Output", 200, 20)
            t.add_node(n_col)
            t.add_node(n_out)
            t.connections.append(Connection(n_col.id, "color", n_out.id, "in"))
            textures.append(t)

        job = ProjectRenderJob(
            id="job1",
            name="TestBackgroundJob",
            texture_ids=[t.id for t in textures],
            output_format="PNG",
            start_time=0.0,
            end_time=1.0 if num_frames > 1 else 0.0,
            fps=num_frames - 1 if num_frames > 1 else 30,
            output_dir=self.temp_dir.name,
        )
        proj = Project(name="BgRenderProj", textures=textures, render_jobs=[job])
        app = TexturangApp(proj, output_dir=self.temp_dir.name)
        return app, job

    def test_run_render_jobs_in_background(self):
        """Render jobs run in background thread and update progress count without freezing."""
        app, job = self._create_test_app(num_textures=2, num_frames=2)
        expected_total = 2 * 2  # 4 frames

        # Trigger background render
        total_frames = app.action_run_render_jobs([job], background=True)
        self.assertEqual(total_frames, expected_total)
        self.assertTrue(app.render_progress_dialog_open)
        self.assertEqual(app.render_progress_total, expected_total)

        # Wait for thread to finish
        self.assertIsNotNone(app.render_progress_thread)
        app.render_progress_thread.join(timeout=10.0)

        self.assertFalse(app.render_progress_running)
        self.assertEqual(app.render_progress_done, expected_total)
        self.assertEqual(len(app.render_progress_errors), 0)

        # Check files were created on disk
        target_dir = Path(self.temp_dir.name) / "BgRenderProj"
        for i in range(2):
            for f in range(2):
                p = target_dir / f"Texture_{i}" / f"Texture_{i}_{f}.png"
                self.assertTrue(p.exists(), f"File should exist: {p}")

    def test_progress_dialog_rendering_and_text(self):
        """Progress dialog displays rendered frames vs total number of frames and progress bar."""
        app, job = self._create_test_app(num_textures=2, num_frames=3)
        expected_total = 6

        app.render_progress_dialog_open = True
        app.render_progress_running = True
        app.render_progress_total = expected_total
        app.render_progress_done = 4
        app.render_progress_current_desc = "Texture_1 (Frame 2/3)"

        with patch("pygame.display.set_mode", return_value=pygame.Surface((1280, 720))):
            buttons = app.render_progress_dialog()
            self.assertGreater(len(buttons), 0)

            # Buttons should include Cancel and Hide Dialog while running
            btn_labels = []
            with patch.object(app, "draw_button", wraps=app.draw_button) as mock_draw_btn:
                app.render_progress_dialog()
                btn_labels = [call.args[1] for call in mock_draw_btn.call_args_list]
            self.assertIn("Cancel", btn_labels)
            self.assertIn("Hide Dialog", btn_labels)

            # Verify dialog displays rendered vs total
            self.assertEqual(app.render_progress_done, 4)
            self.assertEqual(app.render_progress_total, 6)

            # Once complete, buttons should include Close
            app.render_progress_running = False
            app.render_progress_done = 6
            with patch.object(app, "draw_button", wraps=app.draw_button) as mock_draw_btn:
                close_buttons = app.render_progress_dialog()
                btn_labels = [call.args[1] for call in mock_draw_btn.call_args_list]
            self.assertIn("Close", btn_labels)

            # Clicking Close button should dismiss dialog
            self.assertTrue(app.render_progress_dialog_open)
            close_cb = close_buttons[0][1]
            close_cb()
            self.assertFalse(app.render_progress_dialog_open)

    def test_cancel_render_job(self):
        """User can cancel background render jobs via cancel flag."""
        app, job = self._create_test_app(num_textures=4, num_frames=5)

        app.action_run_render_jobs([job], background=True)
        self.assertTrue(app.render_progress_running)

        # Cancel immediately
        app.render_progress_cancel_requested = True

        app.render_progress_thread.join(timeout=10.0)
        self.assertFalse(app.render_progress_running)
        self.assertLess(app.render_progress_done, app.render_progress_total)
        self.assertIn("Cancelled", app.render_jobs_status)

    def test_run_render_jobs_in_background_with_sub_directory(self):
        """Render job with sub_directory=True outputs files into a sub-directory named after the job."""
        app, job = self._create_test_app(num_textures=1, num_frames=1)
        job.sub_directory = True
        job.name = "MySpecialJob"

        app.action_run_render_jobs([job], background=True)
        self.assertIsNotNone(app.render_progress_thread)
        app.render_progress_thread.join(timeout=10.0)

        # Check file was created in BgRenderProj/MySpecialJob/...
        expected_file = Path(self.temp_dir.name) / "BgRenderProj" / "MySpecialJob" / "Texture_0.png"
        self.assertTrue(expected_file.exists(), f"File should exist in sub-directory: {expected_file}")


if __name__ == "__main__":
    unittest.main()
