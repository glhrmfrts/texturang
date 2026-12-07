import os
import unittest
from pathlib import Path
from unittest.mock import patch
import json
import tempfile
import pygame

from texturang.model import Project, TextureGraph, ProjectRenderJob
from texturang.headless import resolve_render_jobs
from texturang.ui import TexturangApp


class TestRenderJobs(unittest.TestCase):
    def setUp(self):
        os.environ["SDL_VIDEODRIVER"] = "dummy"
        pygame.init()
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()
        pygame.quit()

    def test_render_job_model_texture_selection(self):
        """Test ProjectRenderJob stores texture_ids and serializes without job_type."""
        t1 = TextureGraph(id="t1", name="Albedo", nodes={})
        t2 = TextureGraph(id="t2", name="Normal", nodes={})
        t3 = TextureGraph(id="t3", name="Roughness", nodes={})
        proj = Project(name="TestProj", textures=[t1, t2, t3])

        job = ProjectRenderJob(
            name="My Export Job",
            texture_ids=["t1", "t3"],
            output_format="PNG",
        )
        self.assertTrue(job.is_texture_included("t1"))
        self.assertFalse(job.is_texture_included("t2"))
        self.assertTrue(job.is_texture_included("t3"))

        # Target textures resolution
        targets = job.get_target_textures(proj)
        self.assertEqual([t.id for t in targets], ["t1", "t3"])

        # Toggle texture
        self.assertTrue(job.toggle_texture("t2"))
        self.assertTrue(job.is_texture_included("t2"))
        self.assertFalse(job.toggle_texture("t1"))
        self.assertFalse(job.is_texture_included("t1"))

        # Serialization: to_dict has texture_ids and no job_type distinction
        data = job.to_dict()
        self.assertIn("texture_ids", data)
        self.assertEqual(data["texture_ids"], ["t3", "t2"])
        self.assertNotIn("job_type", data)

        # Deserialization from new format
        loaded_job = ProjectRenderJob.from_dict(data)
        self.assertEqual(loaded_job.texture_ids, ["t3", "t2"])

    def test_render_job_legacy_format_backward_compatibility(self):
        """Older txproj files with job_type and texture_id are loaded correctly."""
        t1 = TextureGraph(id="t1", name="Albedo", nodes={})
        t2 = TextureGraph(id="t2", name="Normal", nodes={})

        # Case 1: Legacy specific_texture
        legacy_spec_data = {
            "id": "j1",
            "name": "Single Tex Job",
            "job_type": "specific_texture",
            "texture_id": "t1",
            "output_format": "JPEG",
        }
        loaded_spec = ProjectRenderJob.from_dict(legacy_spec_data)
        self.assertEqual(loaded_spec.texture_ids, ["t1"])

        # Case 2: Legacy all_textures resolved by Project.from_dict
        proj_dict = {
            "name": "LegacyProj",
            "textures": [t1.to_dict(), t2.to_dict()],
            "render_jobs": [
                {
                    "id": "j2",
                    "name": "All Tex Job",
                    "job_type": "all_textures",
                    "output_format": "PNG",
                }
            ],
        }
        loaded_proj = Project.from_dict(proj_dict)
        self.assertEqual(len(loaded_proj.render_jobs), 1)
        self.assertEqual(loaded_proj.render_jobs[0].texture_ids, ["t1", "t2"])

    def test_hierarchical_folder_aware_selection(self):
        """Test hierarchical folder-aware selection across root and nested folders."""
        t_root1 = TextureGraph(id="tr1", name="Root1", folder="", nodes={})
        t_root2 = TextureGraph(id="tr2", name="Root2", folder="", nodes={})
        t_char1 = TextureGraph(id="tc1", name="HeroSkin", folder="characters", nodes={})
        t_char2 = TextureGraph(id="tc2", name="HeroHair", folder="characters", nodes={})
        t_armor1 = TextureGraph(id="ta1", name="HeroHelmet", folder="characters/armor", nodes={})
        t_env1 = TextureGraph(id="te1", name="Grass", folder="environment", nodes={})

        proj = Project(
            name="HierarchyProj",
            textures=[t_root1, t_root2, t_char1, t_char2, t_armor1, t_env1],
            folders=["characters", "characters/armor", "environment"],
        )

        job = ProjectRenderJob(name="Hierarchical Job", texture_ids=[])

        # 1. Initially nothing selected
        state, sel, tot = proj.get_folder_selection_state("characters", job.texture_ids, recursive=True)
        self.assertEqual(state, "unchecked")
        self.assertEqual(sel, 0)
        self.assertEqual(tot, 3)  # tc1, tc2, ta1

        # 2. Toggle folder "characters" (unchecked -> checked)
        proj.toggle_folder_selection(job, "characters", recursive=True)
        self.assertEqual(set(job.texture_ids), {"tc1", "tc2", "ta1"})

        state, sel, tot = proj.get_folder_selection_state("characters", job.texture_ids, recursive=True)
        self.assertEqual(state, "checked")
        self.assertEqual(sel, 3)
        self.assertEqual(tot, 3)

        # Root folder state should be partial now (3 out of 6 selected)
        r_state, r_sel, r_tot = proj.get_folder_selection_state("", job.texture_ids, recursive=True)
        self.assertEqual(r_state, "partial")
        self.assertEqual(r_sel, 3)
        self.assertEqual(r_tot, 6)

        # 3. Uncheck one texture in characters/armor -> characters becomes partial
        job.toggle_texture("ta1")
        state, sel, tot = proj.get_folder_selection_state("characters", job.texture_ids, recursive=True)
        self.assertEqual(state, "partial")
        self.assertEqual(sel, 2)
        self.assertEqual(tot, 3)

        # 4. Toggle folder when partial -> should select all
        proj.toggle_folder_selection(job, "characters", recursive=True)
        self.assertEqual(set(job.texture_ids), {"tc1", "tc2", "ta1"})
        state, sel, tot = proj.get_folder_selection_state("characters", job.texture_ids, recursive=True)
        self.assertEqual(state, "checked")

        # 5. Toggle folder when checked -> should deselect all in that folder
        proj.toggle_folder_selection(job, "characters", recursive=True)
        self.assertEqual(job.texture_ids, [])
        state, sel, tot = proj.get_folder_selection_state("characters", job.texture_ids, recursive=True)
        self.assertEqual(state, "unchecked")

        # 6. Toggle root folder -> selects all 6 textures
        proj.toggle_folder_selection(job, "", recursive=True)
        self.assertEqual(len(job.texture_ids), 6)
        r_state, r_sel, r_tot = proj.get_folder_selection_state("", job.texture_ids, recursive=True)
        self.assertEqual(r_state, "checked")
        self.assertEqual(r_sel, 6)

    def test_texture_removal_cleans_up_render_jobs(self):
        """When a texture is removed from project, it is removed from job.texture_ids."""
        t1 = TextureGraph(id="t1", name="T1", nodes={})
        t2 = TextureGraph(id="t2", name="T2", nodes={})
        proj = Project(name="P", textures=[t1, t2])
        job = ProjectRenderJob(name="J", texture_ids=["t1", "t2"])
        proj.add_render_job(job)

        self.assertIn("t1", job.texture_ids)
        proj.remove_texture("t1")
        self.assertNotIn("t1", job.texture_ids)
        self.assertEqual(job.texture_ids, ["t2"])

    def test_headless_resolve_render_jobs(self):
        """Headless resolution handles no job types, specific textures, and default jobs."""
        t1 = TextureGraph(id="t1", name="Wood", nodes={})
        t2 = TextureGraph(id="t2", name="Metal", nodes={})
        proj = Project(name="HeadlessProj", textures=[t1, t2])

        # Empty render_jobs creates default with all textures
        jobs = resolve_render_jobs(proj, None)
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].texture_ids, ["t1", "t2"])

        # Specifying texture name creates dynamic job with that single texture
        jobs_wood = resolve_render_jobs(proj, "Wood")
        self.assertEqual(len(jobs_wood), 1)
        self.assertEqual(jobs_wood[0].texture_ids, ["t1"])

    def test_ui_render_jobs_modal(self):
        """Test UI actions for render jobs modal without type distinction."""
        t1 = TextureGraph(id="t1", name="Tex1", folder="f1", nodes={})
        t2 = TextureGraph(id="t2", name="Tex2", folder="f1", nodes={})
        proj = Project(name="UIProj", textures=[t1, t2], folders=["f1"])
        app = TexturangApp(proj)

        # Open modal
        app.action_open_render_jobs_modal()
        self.assertTrue(app.render_jobs_modal_open)
        self.assertIsNotNone(app.selected_render_job_id)

        # Default job contains all textures
        job = app.project.get_render_job(app.selected_render_job_id)
        self.assertIsNotNone(job)
        self.assertEqual(job.texture_ids, ["t1", "t2"])

        # Add job
        new_job = app.action_add_render_job()
        self.assertEqual(new_job.texture_ids, ["t1", "t2"])

        # Render modal frame
        buttons = app.render_render_jobs_modal()
        self.assertGreater(len(buttons), 0)

    def test_toolbar_export_all_removed_and_f9_f10_shortcuts(self):
        """Test that Export All is removed from toolbar, F9 triggers Export PNG, and F10 runs enabled render jobs."""
        t1 = TextureGraph(id="t1", name="Tex1", nodes={})
        j_enabled = ProjectRenderJob(id="j1", name="EnabledJob", texture_ids=["t1"], enabled=True)
        j_disabled = ProjectRenderJob(id="j2", name="DisabledJob", texture_ids=["t1"], enabled=False)
        proj = Project(name="ShortcutProj", textures=[t1], render_jobs=[j_enabled, j_disabled])
        app = TexturangApp(proj)

        # Verify File button is in toolbar and Export All / individual file buttons are not in toolbar
        with patch.object(app, "draw_button", wraps=app.draw_button) as mock_draw_btn:
            app.render_toolbar()
            drawn_labels = [call.args[1] for call in mock_draw_btn.call_args_list]
            self.assertIn("File", drawn_labels)
            self.assertNotIn("Export PNG", drawn_labels)
            self.assertNotIn("Export All", drawn_labels)

        # Verify F9 triggers action_export_png(False)
        f9_event = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F9, mod=0, unicode="")
        pygame.event.post(f9_event)
        with patch.object(app, "action_export_png") as mock_export_png:
            app.run(max_frames=1)
            mock_export_png.assert_called_once_with(False)

        # Re-init display after app.run() called pygame.quit()
        pygame.init()
        app2 = TexturangApp(proj)
        f10_event = pygame.event.Event(pygame.KEYDOWN, key=pygame.K_F10, mod=0, unicode="")
        pygame.event.post(f10_event)
        with patch.object(app2, "action_run_render_jobs") as mock_run_jobs:
            app2.run(max_frames=1)
            mock_run_jobs.assert_called_once_with([j_enabled])

    def test_render_job_sub_directory_option_and_serialization(self):
        """Test boolean option sub_directory on RenderJob, default False, aliases, and serialization."""
        job_default = ProjectRenderJob(name="Job Default")
        self.assertFalse(job_default.sub_directory)
        self.assertFalse(job_default.subdir)
        self.assertFalse(job_default.sub_dir)

        # Setting via property
        job_default.sub_directory = True
        self.assertTrue(job_default.sub_directory)
        self.assertTrue(job_default.subdir)
        self.assertTrue(job_default.sub_dir)

        job_default.subdir = False
        self.assertFalse(job_default.sub_directory)

        # Initializing with aliases
        job1 = ProjectRenderJob(name="Job1", sub_directory=True)
        self.assertTrue(job1.sub_directory)

        job2 = ProjectRenderJob(name="Job2", subdir=True)
        self.assertTrue(job2.sub_directory)

        job3 = ProjectRenderJob(name="Job3", sub_dir=True)
        self.assertTrue(job3.sub_directory)

        # to_dict & from_dict serialization
        d = job1.to_dict()
        self.assertIn("sub_directory", d)
        self.assertTrue(d["sub_directory"])

        loaded = ProjectRenderJob.from_dict(d)
        self.assertTrue(loaded.sub_directory)
        self.assertTrue(loaded.subdir)

        # from_dict with alias key
        loaded_alias = ProjectRenderJob.from_dict({"name": "JobAlias", "subdir": True})
        self.assertTrue(loaded_alias.sub_directory)

    def test_compute_output_path_with_sub_directory(self):
        """Test compute_output_path creates a sub-directory with the job's name when option is checked."""
        t_root = TextureGraph(id="tr", name="Rock", folder="", nodes={})
        t_nested = TextureGraph(id="tn", name="Brick", folder="nature/stone", nodes={})

        job_disabled = ProjectRenderJob(
            name="JobA",
            output_format="PNG",
            sub_directory=False,
        )
        job_enabled = ProjectRenderJob(
            name="JobA",
            output_format="PNG",
            sub_directory=True,
        )

        # 1. Texture with no folder, single frame
        p_dis = job_disabled.compute_output_path("MyProject", t_root)
        p_en = job_enabled.compute_output_path("MyProject", t_root)
        self.assertEqual(p_dis, Path("exports/MyProject/Rock.png"))
        self.assertEqual(p_en, Path("exports/MyProject/JobA/Rock.png"))

        # 2. Texture with folder, single frame
        p_nested_dis = job_disabled.compute_output_path("MyProject", t_nested)
        p_nested_en = job_enabled.compute_output_path("MyProject", t_nested)
        self.assertEqual(p_nested_dis, Path("exports/MyProject/nature/stone/Brick.png"))
        self.assertEqual(p_nested_en, Path("exports/MyProject/JobA/nature/stone/Brick.png"))

        # 3. Sequence (>1 frame)
        job_seq_dis = ProjectRenderJob(name="SeqJob", start_time=0.0, end_time=1.0, fps=10, sub_directory=False)
        job_seq_en = ProjectRenderJob(name="SeqJob", start_time=0.0, end_time=1.0, fps=10, sub_directory=True)
        p_seq_dis = job_seq_dis.compute_output_path("MyProject", t_root, frame_number=3)
        p_seq_en = job_seq_en.compute_output_path("MyProject", t_root, frame_number=3)
        self.assertEqual(p_seq_dis, Path("exports/MyProject/Rock/Rock_3.png"))
        self.assertEqual(p_seq_en, Path("exports/MyProject/SeqJob/Rock/Rock_3.png"))

        # 4. Custom base_dir / output_dir
        p_custom = job_enabled.compute_output_path("MyProject", t_root, base_dir="C:/CustomOutput")
        self.assertEqual(p_custom, Path("C:/CustomOutput/MyProject/JobA/Rock.png"))

    def test_ui_render_jobs_modal_sub_directory_checkbox(self):
        """Test that the sub-directory checkbox is interactive in the Render Jobs modal."""
        t1 = TextureGraph(id="t1", name="Tex1", nodes={})
        proj = Project(name="UIProj", textures=[t1])
        app = TexturangApp(proj)
        app.action_open_render_jobs_modal()

        job = app.project.get_render_job(app.selected_render_job_id)
        self.assertIsNotNone(job)
        self.assertFalse(job.sub_directory)

        # Render modal and find sub-directory toggle button
        buttons = app.render_render_jobs_modal()
        toggle_cb = None
        for rect, cb in buttons:
            if getattr(cb, "__name__", "") == "_toggle_subdir":
                toggle_cb = cb
                break
        self.assertIsNotNone(toggle_cb, "Expected _toggle_subdir button in Render Jobs modal")
        toggle_cb()
        self.assertTrue(job.sub_directory)
        toggle_cb()
        self.assertFalse(job.sub_directory)


if __name__ == "__main__":
    unittest.main()
