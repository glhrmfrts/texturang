import os
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
import json
import tempfile
import pygame

from texturang.model import Project, TextureGraph
from texturang.ui import TexturangApp


class TestQuickSave(unittest.TestCase):
    def setUp(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.init()
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()
        pygame.quit()

    def test_quick_save_unsaved_project_prompts_file_dialog(self):
        """When project hasn't been saved yet (file_path is None), file dialog is opened."""
        proj = Project(name="UnsavedTestProj", textures=[TextureGraph(id="t1", name="Tex1", nodes={})], file_path=None)
        app = TexturangApp(proj)

        save_target = Path(self.temp_dir.name) / "new_project.txproj"

        with patch.object(app, "_run_native_file_dialog", return_value=str(save_target)) as mock_dialog:
            app.action_save_project()

            mock_dialog.assert_called_once()
            self.assertTrue(save_target.exists())
            self.assertEqual(app.project.file_path, str(save_target))
            self.assertIn("Project saved to", app.status_message[1] if app.status_message else "")

    def test_quick_save_saved_project_skips_file_dialog(self):
        """When project has already been saved (file_path is set), file dialog is skipped and saved directly."""
        save_target = Path(self.temp_dir.name) / "existing_project.txproj"
        proj = Project(name="ExistingTestProj", textures=[TextureGraph(id="t1", name="Tex1", nodes={})], file_path=str(save_target))
        app = TexturangApp(proj)

        with patch.object(app, "_run_native_file_dialog") as mock_dialog:
            app.action_save_project()

            mock_dialog.assert_not_called()
            self.assertTrue(save_target.exists())
            data = json.loads(save_target.read_text(encoding="utf-8"))
            self.assertEqual(data["name"], "ExistingTestProj")
            self.assertIn("Project saved to", app.status_message[1] if app.status_message else "")

    def test_save_project_as_always_prompts_dialog(self):
        """When save_as=True, file dialog is always invoked even if file_path is already set."""
        save_initial = Path(self.temp_dir.name) / "initial.txproj"
        save_initial.write_text("{}", encoding="utf-8")
        save_new = Path(self.temp_dir.name) / "as_new.txproj"

        proj = Project(name="SaveAsTestProj", textures=[TextureGraph(id="t1", name="Tex1", nodes={})], file_path=str(save_initial))
        app = TexturangApp(proj)

        with patch.object(app, "_run_native_file_dialog", return_value=str(save_new)) as mock_dialog:
            app.action_save_project(save_as=True)

            mock_dialog.assert_called_once()
            self.assertTrue(save_new.exists())
            self.assertEqual(app.project.file_path, str(save_new))

    def test_save_commits_pending_text_edit(self):
        """Saving automatically commits any pending text edit before writing."""
        save_target = Path(self.temp_dir.name) / "commit_edit_proj.txproj"
        proj = Project(name="OldProjectName", textures=[TextureGraph(id="t1", name="Tex1", nodes={})], file_path=str(save_target))
        app = TexturangApp(proj)

        app.text_edit = ("project_name", "", "NewProjectName")
        with patch.object(app, "_run_native_file_dialog") as mock_dialog:
            app.action_save_project()
            mock_dialog.assert_not_called()

            data = json.loads(save_target.read_text(encoding="utf-8"))
            self.assertEqual(data["name"], "NewProjectName")
            self.assertIsNone(app.text_edit)

    def test_ctrl_s_key_event_triggers_quick_save(self):
        """Test that posting a Ctrl+S KEYDOWN event triggers action_save_project in the app run loop."""
        save_target = Path(self.temp_dir.name) / "ctrl_s_project.txproj"
        proj = Project(name="CtrlSProj", textures=[TextureGraph(id="t1", name="Tex1", nodes={})], file_path=str(save_target))
        app = TexturangApp(proj)

        event = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_s, mod=pygame.KMOD_CTRL)
        pygame.event.post(event)

        with patch.object(app, "action_save_project") as mock_save:
            app.run(max_frames=1)
            mock_save.assert_called_with(save_as=False)

    def test_ctrl_shift_s_key_event_triggers_save_as(self):
        """Test that posting a Ctrl+Shift+S KEYDOWN event triggers action_save_project(save_as=True)."""
        save_target = Path(self.temp_dir.name) / "ctrl_shift_s_project.txproj"
        proj = Project(name="CtrlShiftSProj", textures=[TextureGraph(id="t1", name="Tex1", nodes={})], file_path=str(save_target))
        app = TexturangApp(proj)

        event = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_s, mod=pygame.KMOD_CTRL | pygame.KMOD_SHIFT)
        pygame.event.post(event)

        with patch.object(app, "action_save_project") as mock_save:
            app.run(max_frames=1)
            mock_save.assert_called_with(save_as=True)

    def test_file_submenu_groups_project_and_export_actions(self):
        """Test that New Project, Load Project, Save Project, and Export PNG are removed from toolbar and grouped in File sub-menu."""
        proj = Project(name="FileMenuProj", textures=[TextureGraph(id="t1", name="Tex1", nodes={})])
        app = TexturangApp(proj)
        try:
            with patch.object(app, "draw_button", wraps=app.draw_button) as mock_draw_btn:
                tb_buttons = app.render_toolbar()
                tb_labels = [call.args[1] for call in mock_draw_btn.call_args_list]
                self.assertIn("File", tb_labels)
                for removed in ("New Proj", "New Project", "Load Proj", "Load Project", "Save Proj", "Save Project", "Export PNG"):
                    self.assertNotIn(removed, tb_labels)

            # Closed by default
            self.assertFalse(app.file_menu_open)
            self.assertEqual(app.render_file_menu(), [])

            # Toggle File menu via first toolbar button ("File")
            tb_buttons[0][1]()
            self.assertTrue(app.file_menu_open)

            with patch.object(app, "draw_button", wraps=app.draw_button) as mock_draw_btn:
                fmenu_buttons = app.render_file_menu()
                fmenu_labels = [call.args[1] for call in mock_draw_btn.call_args_list]
                self.assertEqual(
                    fmenu_labels,
                    ["New Project", "Load Project", "Import Project", "Save Project", "Save Project As...", "Export PNG"],
                )
                self.assertEqual(len(fmenu_buttons), 6)

            # Verify each menu item triggers its corresponding action and closes the File sub-menu
            with patch.object(app, "action_new_project") as mock_new:
                app.file_menu_open = True
                fmenu_buttons[0][1]()
                mock_new.assert_called_once()
                self.assertFalse(app.file_menu_open)

            with patch.object(app, "action_load_project") as mock_load:
                app.file_menu_open = True
                fmenu_buttons[1][1]()
                mock_load.assert_called_once()
                self.assertFalse(app.file_menu_open)

            with patch.object(app, "action_import_project") as mock_import:
                app.file_menu_open = True
                fmenu_buttons[2][1]()
                mock_import.assert_called_once()
                self.assertFalse(app.file_menu_open)

            with patch.object(app, "action_save_project") as mock_save:
                app.file_menu_open = True
                fmenu_buttons[3][1]()
                mock_save.assert_called_once()
                self.assertFalse(app.file_menu_open)

            with patch.object(app, "action_save_project_as") as mock_save_as:
                app.file_menu_open = True
                fmenu_buttons[4][1]()
                mock_save_as.assert_called_once()
                self.assertFalse(app.file_menu_open)

            with patch.object(app, "action_export_png") as mock_export:
                app.file_menu_open = True
                fmenu_buttons[5][1]()
                mock_export.assert_called_once_with(False)
                self.assertFalse(app.file_menu_open)
        finally:
            app.worker.shutdown()

    def test_action_import_project_concatenates_texture_graphs(self):
        """Test that Import Project concatenates all texture graphs from another project into the current project."""
        from texturang.model import Node

        cur_proj = Project(
            name="CurrentProj",
            textures=[
                TextureGraph(id="t1", name="CurrentTex1", folder="base", nodes={}),
                TextureGraph(id="t2", name="CurrentTex2", folder="", nodes={}),
            ],
        )
        other_proj = Project(
            name="OtherProj",
            textures=[
                TextureGraph(
                    id="t1",  # Collides with CurrentProj's "t1"
                    name="ImportedSub",
                    folder="imported/subs",
                    is_subgraph=True,
                    nodes={},
                ),
                TextureGraph(
                    id="t3",
                    name="ImportedTex3",
                    folder="imported",
                    nodes={
                        "n_call": Node(
                            id="n_call",
                            node_type="CallSubGraph",
                            title="Call Sub",
                            x=0,
                            y=0,
                            params={"subgraph_id": "t1", "subgraph": "t1"},
                        )
                    },
                ),
            ],
            folders=["imported/empty_folder"],
        )
        other_path = Path(self.temp_dir.name) / "other_project.txproj"
        other_proj.save_to_file(other_path)

        app = TexturangApp(cur_proj)
        try:
            with patch.object(app, "_run_native_file_dialog", return_value=str(other_path)) as mock_dialog:
                app.action_import_project()
                mock_dialog.assert_called_once()

            self.assertEqual(len(app.project.textures), 4)
            self.assertEqual(
                [t.name for t in app.project.textures],
                ["CurrentTex1", "CurrentTex2", "ImportedSub", "ImportedTex3"],
            )
            # Active texture of current project remains preserved
            self.assertEqual(app.project.active_texture_id, "t1")
            # Colliding ID "t1" from other_proj was remapped and CallSubGraph updated
            imported_sub = app.project.textures[2]
            imported_tex3 = app.project.textures[3]
            self.assertNotEqual(imported_sub.id, "t1")
            self.assertEqual(imported_tex3.nodes["n_call"].params["subgraph_id"], imported_sub.id)
            self.assertIn("imported/subs", app.project.folders)
            self.assertIn("imported/empty_folder", app.project.folders)

            # Undo restores project to 2 textures
            app.action_undo()
            self.assertEqual(len(app.project.textures), 2)
        finally:
            app.worker.shutdown()


if __name__ == "__main__":
    unittest.main()
