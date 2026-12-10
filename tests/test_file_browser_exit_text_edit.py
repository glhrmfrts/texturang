import os
import unittest
from pathlib import Path
from unittest.mock import patch
import pygame

from texturang.model import Node, Project, TextureGraph, ProjectRenderJob, ProjectPalette, PaletteColor
from texturang.nodes import create_node
from texturang.ui import TexturangApp


class TestFileBrowserExitTextEdit(unittest.TestCase):
    def setUp(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.init()

    def tearDown(self):
        try:
            if hasattr(self, "app") and hasattr(self.app, "worker"):
                self.app.worker.shutdown()
        except Exception:
            pass
        pygame.quit()

    def _create_app_with_image_node(self):
        node = create_node("ReadImage", 100, 100)
        node.params["path"] = "initial_texture.png"
        tex = TextureGraph(id="t1", name="Tex1", nodes={node.id: node}, selected_node_id=node.id)
        proj = Project(name="TestProj", textures=[tex], active_texture_id="t1")
        self.app = TexturangApp(proj)
        self.app.render_right_inspector()
        return self.app, node

    def test_run_native_file_dialog_exits_active_text_edit_state(self):
        """_run_native_file_dialog exits any text-edit state and ensures is_typing_text is False."""
        app, node = self._create_app_with_image_node()

        # Set up an active text edit
        app.text_edit = ("texture_name", "t1", "RenamedTex")
        self.assertTrue(app.is_typing_text)

        with patch("tkinter.Tk"), patch("tkinter.filedialog.askopenfilename", return_value="chosen.png"):
            res = app._run_native_file_dialog("open")

        self.assertEqual(res, "chosen.png")
        self.assertIsNone(app.text_edit)
        self.assertFalse(app.is_typing_text)
        # Texture rename should have been committed
        self.assertEqual(app.project.textures[0].name, "RenamedTex")

    def test_browse_image_path_when_editing_path_replaces_value_with_browser_result(self):
        """When user is in text-edit state for image path, opening Browse exits text edit and applying 'Use external file' sets chosen file."""
        app, node = self._create_app_with_image_node()

        # Simulate user entering text-edit state on the path
        app.text_edit = ("node_param_path", f"{node.id}:path", "partially_typed_rubbish")
        self.assertTrue(app.is_typing_text)

        # Trigger browse callback -> opens Asset Picker dialog and exits text edit
        insp_btns, _ = app.render_right_inspector()
        browse_btn_cb = None
        for brect, cb in insp_btns:
            if "_browse_param_cb" in cb.__qualname__:
                browse_btn_cb = cb
                break

        self.assertIsNotNone(browse_btn_cb, "Should find browse button callback")
        browse_btn_cb()

        # Text edit state must be cleanly exited and asset picker modal open
        self.assertIsNone(app.text_edit)
        self.assertFalse(app.is_typing_text)
        self.assertIsNotNone(app.asset_picker_state)

        # Click 'Use external file' inside the Asset Picker dialog
        picker_btns = app.render_asset_picker_modal()
        ext_cb = None
        for brect, cb in picker_btns:
            if "_use_external_file_cb" in cb.__qualname__:
                ext_cb = cb
                break
        self.assertIsNotNone(ext_cb, "Should find 'Use external file' button callback")

        with patch.object(app, "_run_native_file_dialog", return_value="C:/assets/final_texture.png"):
            ext_cb()

        self.assertIsNone(app.asset_picker_state)
        self.assertIsNone(app.text_edit)
        self.assertFalse(app.is_typing_text)
        # Final value must be the file browser result, NOT the partially typed text
        self.assertEqual(node.params["path"], "C:/assets/final_texture.png")

    def test_browse_image_path_cancelled_preserves_initial_value_and_exits_text_edit(self):
        """When user cancels the file browser via Asset Picker, text-edit state is exited and original value is preserved."""
        app, node = self._create_app_with_image_node()
        self.assertEqual(node.params["path"], "initial_texture.png")

        # Simulate user editing the path box
        app.text_edit = ("node_param_path", f"{node.id}:path", "bad_path_typing")
        insp_btns, _ = app.render_right_inspector()

        browse_btn_cb = None
        for brect, cb in insp_btns:
            if "_browse_param_cb" in cb.__qualname__:
                browse_btn_cb = cb
                break

        self.assertIsNotNone(browse_btn_cb)
        browse_btn_cb()
        self.assertIsNotNone(app.asset_picker_state)

        picker_btns = app.render_asset_picker_modal()
        ext_cb = next((cb for _, cb in picker_btns if "_use_external_file_cb" in cb.__qualname__), None)
        self.assertIsNotNone(ext_cb)

        # Simulate cancelling file browser (returns None)
        with patch.object(app, "_run_native_file_dialog", return_value=None):
            ext_cb()

        self.assertIsNone(app.text_edit)
        self.assertFalse(app.is_typing_text)
        # Original value preserved
        self.assertEqual(node.params["path"], "initial_texture.png")

    def test_render_job_output_dir_browse_exits_text_edit_and_sets_final_value(self):
        """In Render Jobs modal, browsing for output directory exits edit mode and sets chosen directory without overwrite."""
        app, _ = self._create_app_with_image_node()
        job = ProjectRenderJob(name="Job1", output_dir="old_dir")
        app.project.render_jobs = [job]
        app.selected_render_job_id = job.id
        app.render_jobs_modal_open = True

        # Simulate editing output_dir in the modal
        app.render_job_edit_field = "output_dir"
        app.render_job_edit_str = "typed_dir_text"
        self.assertTrue(app.is_typing_text)

        # Render modal to get browse button
        modal_btns = app.render_render_jobs_modal()
        browse_btn_cb = None
        for brect, cb in modal_btns:
            if "_browse_outdir" in cb.__qualname__:
                browse_btn_cb = cb
                break

        self.assertIsNotNone(browse_btn_cb, "Should find _browse_outdir callback")

        with patch.object(app, "_run_native_file_dialog", return_value="D:/Exports/FinalFolder"):
            browse_btn_cb()

        # Text edit state must be None
        self.assertIsNone(app.render_job_edit_field)
        self.assertEqual(app.render_job_edit_str, "")
        self.assertFalse(app.is_typing_text)

        # Final value must be the file browser result
        self.assertEqual(job.output_dir, "D:/Exports/FinalFolder")

        # Now simulate a subsequent commit (e.g. clicking away or pressing Enter)
        # It should NOT overwrite the output_dir
        app._commit_render_job_field_edit()
        self.assertEqual(job.output_dir, "D:/Exports/FinalFolder")

    def test_render_job_name_edit_committed_when_browse_opens(self):
        """In Render Jobs modal, editing name then browsing output dir commits name and sets output dir."""
        app, _ = self._create_app_with_image_node()
        job = ProjectRenderJob(name="OldName", output_dir="old_dir")
        app.project.render_jobs = [job]
        app.selected_render_job_id = job.id
        app.render_jobs_modal_open = True

        app.render_job_edit_field = "name"
        app.render_job_edit_str = "NewJobName"

        modal_btns = app.render_render_jobs_modal()
        browse_btn_cb = None
        for brect, cb in modal_btns:
            if "_browse_outdir" in cb.__qualname__:
                browse_btn_cb = cb
                break

        with patch.object(app, "_run_native_file_dialog", return_value="D:/Exports/Target"):
            browse_btn_cb()

        self.assertIsNone(app.render_job_edit_field)
        self.assertEqual(job.name, "NewJobName")
        self.assertEqual(job.output_dir, "D:/Exports/Target")

    def test_save_project_as_exits_all_text_edits(self):
        """action_save_project(save_as=True) exits text-edit states before prompting file dialog."""
        app, _ = self._create_app_with_image_node()
        app.text_edit = ("project_name", "root", "MyNewProjectName")
        app.fps_input_focused = True
        app.fps_input_str = "120"
        app.node_lib_search_focused = True

        with patch.object(app, "_run_native_file_dialog", return_value=None):
            app.action_save_project(save_as=True)

        self.assertIsNone(app.text_edit)
        self.assertFalse(app.fps_input_focused)
        self.assertFalse(app.node_lib_search_focused)
        self.assertEqual(app.project.name, "MyNewProjectName")
        self.assertEqual(app.project.fps, 120)

    def test_load_project_exits_all_text_edits(self):
        """action_load_project exits text-edit states when opening file dialog."""
        app, _ = self._create_app_with_image_node()
        app.text_edit = ("texture_name", "t1", "NewName")
        app.node_lib_search_focused = True

        with patch.object(app, "_run_native_file_dialog", return_value=None):
            app.action_load_project()

        self.assertIsNone(app.text_edit)
        self.assertFalse(app.node_lib_search_focused)

    def test_export_png_exits_all_text_edits(self):
        """action_export_png exits text-edit states when opening file dialog."""
        app, _ = self._create_app_with_image_node()
        app.text_edit = ("node_title", list(app.project.textures[0].nodes.keys())[0], "RenamedNode")
        app.fps_input_focused = True
        app.fps_input_str = "30"

        with patch.object(app, "_run_native_file_dialog", return_value=None):
            app.action_export_png(export_all=False)

        self.assertIsNone(app.text_edit)
        self.assertFalse(app.fps_input_focused)
        self.assertFalse(app.is_typing_text)
        # Node title was committed
        node_id = list(app.project.textures[0].nodes.keys())[0]
        self.assertEqual(app.project.textures[0].nodes[node_id].title, "RenamedNode")

    def test_event_click_browse_button_in_inspector_exits_text_edit(self):
        """Clicking the Browse button in inspector via pygame event loop exits text edit and opens Asset Picker."""
        app, node = self._create_app_with_image_node()
        app.text_edit = ("node_param_path", f"{node.id}:path", "partial_text_draft")

        insp_btns, _ = app.render_right_inspector()
        browse_rect = None
        for brect, cb in insp_btns:
            if "_browse_param_cb" in cb.__qualname__:
                browse_rect = brect
                break

        self.assertIsNotNone(browse_rect)

        pygame.event.post(
            pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=browse_rect.center)
        )
        pygame.event.post(
            pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=browse_rect.center)
        )
        app.run(max_frames=1)

        self.assertIsNone(app.text_edit)
        self.assertFalse(app.is_typing_text)
        self.assertIsNotNone(app.asset_picker_state)
        self.assertEqual(node.params["path"], "initial_texture.png")

    def test_event_click_browse_in_render_jobs_modal_exits_text_edit(self):
        """Clicking Browse in Render Jobs modal via pygame event loop exits edit and applies chosen directory."""
        app, _ = self._create_app_with_image_node()
        job = ProjectRenderJob(name="Job1", output_dir="initial_dir")
        app.project.render_jobs = [job]
        app.selected_render_job_id = job.id
        app.render_jobs_modal_open = True

        app.render_job_edit_field = "output_dir"
        app.render_job_edit_str = "typing_outdir"

        modal_btns = app.render_render_jobs_modal()
        browse_rect = None
        for brect, cb in modal_btns:
            if "_browse_outdir" in cb.__qualname__:
                browse_rect = brect
                break

        self.assertIsNotNone(browse_rect)

        with patch.object(app, "_run_native_file_dialog", return_value="C:/MyRenders"):
            pygame.event.post(
                pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=browse_rect.center)
            )
            pygame.event.post(
                pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=browse_rect.center)
            )
            app.run(max_frames=1)

        self.assertIsNone(app.render_job_edit_field)
        self.assertEqual(app.render_job_edit_str, "")
        self.assertFalse(app.is_typing_text)
        self.assertEqual(job.output_dir, "C:/MyRenders")


if __name__ == "__main__":
    unittest.main()
