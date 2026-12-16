"""Tests for multi-harness Agent Skills management (mumwelt.skills_pkg + CLI)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from mumwelt import cli, skills_pkg


class _IsolatedEnvMixin:
    """Provide an isolated temp HOME, empty PATH/env overrides, and nonexistent /etc/codex."""

    def setUp(self) -> None:
        super().setUp()
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.home = self.tmp / "home"
        self.home.mkdir()
        self.work = self.tmp / "work"
        self.work.mkdir()
        self.addCleanup(self._tmp.cleanup)

        clean_env = {
            k: v
            for k, v in os.environ.items()
            if k not in ("CLAUDE_CONFIG_DIR", "CODEX_HOME", "XDG_CONFIG_HOME")
        }
        clean_env["HOME"] = str(self.home)
        clean_env["USERPROFILE"] = str(self.home)
        clean_env["PATH"] = ""

        self._patches = [
            mock.patch.dict(os.environ, clean_env, clear=True),
            mock.patch.object(skills_pkg, "CODEX_ADMIN_DIR", self.tmp / "no-etc-codex"),
        ]
        for p in self._patches:
            p.start()
            self.addCleanup(p.stop)

    def run_cli(self, *argv: str) -> tuple[str, str]:
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            cli.main(list(argv))
        return out.getvalue(), err.getvalue()


class TestSkillSpecAndFrontmatter(unittest.TestCase):
    def test_bundled_skills_conform_to_agentskills_spec(self) -> None:
        bundled = skills_pkg._skill_dirs()
        names = [d.name for d in bundled]
        self.assertEqual(names, ["mumwelt", "mumwelt-code", "mumwelt-publish"])
        for d in bundled:
            self.assertEqual(skills_pkg.validate_skill(d), [], f"spec errors in {d}")

        # Also validate with PyYAML when installed to guarantee strict YAML parsing.
        try:
            import yaml
        except ImportError:
            return
        for d in bundled:
            lines = (d / "SKILL.md").read_text(encoding="utf-8").splitlines()
            end = lines.index("---", 1)
            data = yaml.safe_load("\n".join(lines[1:end]))
            self.assertEqual(data["name"], d.name)
            self.assertTrue(isinstance(data["description"], str) and data["description"])

    def test_parse_frontmatter_variants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            md = Path(td) / "SKILL.md"
            md.write_text(
                '---\n'
                'name: "my-skill"\n'
                'description: >-\n'
                '  First line of description.\n'
                '  Second line continues.\n'
                'license: \'Apache-2.0\'\n'
                'notes: |\n'
                '  line one\n'
                '  line two\n'
                '---\n'
                '# Body\n',
                encoding="utf-8",
            )
            fm = skills_pkg.parse_frontmatter(md)
            self.assertEqual(fm["name"], "my-skill")
            self.assertEqual(fm["description"], "First line of description. Second line continues.")
            self.assertEqual(fm["license"], "Apache-2.0")
            self.assertEqual(fm["notes"], "line one\nline two")

    def test_validate_skill_catches_errors(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            skill_dir = Path(td) / "bad-skill"
            skill_dir.mkdir()
            (skill_dir / "SKILL.md").write_text(
                "---\n"
                "name: Wrong_Name\n"
                "description: Unquoted colon: breaks strict YAML parsers\n"
                "---\n",
                encoding="utf-8",
            )
            errs = skills_pkg.validate_skill(skill_dir)
            joined = "\n".join(errs)
            self.assertIn("unquoted scalar contains ': '", joined)
            self.assertIn("invalid skill name", joined)
            self.assertIn("does not match directory", joined)


class TestTargetsAndDetection(_IsolatedEnvMixin, unittest.TestCase):
    def test_lookup_and_aliases(self) -> None:
        for alias, expected in [
            ("claude", "claude"),
            ("claude-code", "claude"),
            ("CLAUDE-CODE", "claude"),
            ("codex", "codex"),
            ("antigravity", "antigravity"),
            ("agy", "antigravity"),
            ("antigravity-cli", "antigravity"),
            ("agents", "agents"),
            ("universal", "agents"),
            ("standard", "agents"),
            ("gemini", "gemini"),
            ("gemini-cli", "gemini"),
            ("copilot", "copilot"),
            ("github-copilot", "copilot"),
            ("roo", "roo"),
            ("roo-code", "roo"),
        ]:
            t = skills_pkg.lookup_target(alias)
            self.assertIsNotNone(t, f"missing alias {alias}")
            assert t is not None
            self.assertEqual(t.id, expected)
        self.assertIsNone(skills_pkg.lookup_target("does-not-exist"))

    def test_antigravity_does_not_false_positive_gemini_cli(self) -> None:
        (self.home / ".gemini" / "antigravity-cli").mkdir(parents=True)
        detected = [t.id for t in skills_pkg.detect_targets(home=self.home)]
        self.assertEqual(detected, ["antigravity"])

    def test_gemini_cli_detects_on_settings_json(self) -> None:
        (self.home / ".gemini").mkdir(parents=True)
        (self.home / ".gemini" / "settings.json").write_text("{}", encoding="utf-8")
        detected = [t.id for t in skills_pkg.detect_targets(home=self.home)]
        self.assertEqual(detected, ["gemini"])

    def test_env_overrides_respected(self) -> None:
        custom_claude = self.tmp / "custom-claude"
        custom_claude.mkdir()
        custom_codex = self.tmp / "custom-codex"
        custom_codex.mkdir()
        custom_xdg = self.tmp / "xdg-cfg"
        (custom_xdg / "opencode").mkdir(parents=True)

        with mock.patch.dict(
            os.environ,
            {
                "CLAUDE_CONFIG_DIR": str(custom_claude),
                "CODEX_HOME": str(custom_codex),
                "XDG_CONFIG_HOME": str(custom_xdg),
            },
        ):
            detected = [t.id for t in skills_pkg.detect_targets(home=self.home)]
            self.assertEqual(detected, ["claude", "codex", "opencode"])
            claude_t = skills_pkg.lookup_target("claude")
            assert claude_t is not None
            self.assertEqual(
                skills_pkg.target_dir(claude_t, home=self.home),
                custom_claude / "skills",
            )


class TestSkillsCLI(_IsolatedEnvMixin, unittest.TestCase):
    def test_list_and_default_subcommand(self) -> None:
        out_bare, _ = self.run_cli("skills")
        out_list, _ = self.run_cli("skills", "list")
        self.assertEqual(out_bare, out_list)
        self.assertIn("mumwelt", out_list)
        self.assertIn("mumwelt-code", out_list)
        self.assertIn("mumwelt-publish", out_list)

    def test_print_all_and_single_and_unknown(self) -> None:
        out_all, _ = self.run_cli("skills", "print")
        self.assertIn("===== mumwelt =====", out_all)
        self.assertIn("===== mumwelt-code =====", out_all)
        self.assertIn("===== mumwelt-publish =====", out_all)

        out_one, _ = self.run_cli("skills", "print", "mumwelt-code")
        self.assertIn("===== mumwelt-code =====", out_one)
        self.assertNotIn("===== mumwelt-publish =====", out_one)

        with self.assertRaises(SystemExit):
            self.run_cli("skills", "print", "no-such-skill")

    def test_install_fallback_when_no_harness_detected(self) -> None:
        _, err = self.run_cli("skills", "install")
        self.assertIn("no harness detected", err)
        self.assertIn("~/.agents/skills", err)
        for name in ("mumwelt", "mumwelt-code", "mumwelt-publish"):
            self.assertTrue((self.home / ".agents" / "skills" / name / "SKILL.md").is_file())
        self.assertFalse((self.home / ".claude").exists())

    def test_install_autodetect_multi_harness_and_dedupe(self) -> None:
        (self.home / ".claude").mkdir()
        (self.home / ".codex").mkdir()
        (self.home / ".pi" / "agent").mkdir(parents=True)
        (self.home / ".gemini" / "config").mkdir(parents=True)

        _, err = self.run_cli("skills", "install")
        # codex and pi both map to ~/.agents/skills and should be written once together.
        self.assertIn("~/.claude/skills (claude)", err)
        self.assertIn("~/.agents/skills (codex, pi)", err)
        self.assertIn("~/.gemini/config/skills (antigravity)", err)
        self.assertEqual(len(err.strip().splitlines()), 3)

        for root in (
            self.home / ".claude" / "skills",
            self.home / ".agents" / "skills",
            self.home / ".gemini" / "config" / "skills",
        ):
            for name in ("mumwelt", "mumwelt-code", "mumwelt-publish"):
                self.assertTrue((root / name / "SKILL.md").is_file())

    def test_install_explicit_targets_and_bare_target_name(self) -> None:
        _, err = self.run_cli("skills", "install", "-t", "codex,cursor", "-t", "agy")
        self.assertIn("~/.agents/skills (codex, cursor)", err)
        self.assertIn("~/.gemini/config/skills (antigravity)", err)

        # Bare target name positional arg routes to that target, not ./claude in cwd.
        prev = Path.cwd()
        os.chdir(self.work)
        try:
            _, err2 = self.run_cli("skills", "install", "claude")
            self.assertIn("~/.claude/skills (claude)", err2)
            self.assertFalse((self.work / "claude").exists())
            self.assertTrue((self.home / ".claude" / "skills" / "mumwelt" / "SKILL.md").is_file())
        finally:
            os.chdir(prev)

    def test_install_custom_dir_and_existing_local_dir_named_like_target(self) -> None:
        custom = self.tmp / "my-skills"
        _, err = self.run_cli("skills", "install", str(custom))
        self.assertIn(str(custom), err)
        self.assertTrue((custom / "mumwelt" / "SKILL.md").is_file())

        # If ./claude already exists as a directory in CWD, treat positional `claude` as that path.
        local_claude = self.work / "claude"
        local_claude.mkdir()
        prev = Path.cwd()
        os.chdir(self.work)
        try:
            self.run_cli("skills", "install", "claude")
            self.assertTrue((local_claude / "mumwelt" / "SKILL.md").is_file())
            self.assertFalse((self.home / ".claude" / "skills" / "mumwelt").exists())
        finally:
            os.chdir(prev)

    def test_install_project_scope_and_dir_flag(self) -> None:
        repo = self.tmp / "repo"
        repo.mkdir()
        _, err = self.run_cli("skills", "install", "--project", "--dir", str(repo))
        self.assertIn(".agents/skills (agents)", err)
        self.assertTrue((repo / ".agents" / "skills" / "mumwelt" / "SKILL.md").is_file())

        _, err2 = self.run_cli(
            "skills", "install", "--project", "--dir", str(repo), "-t", "claude,codex,antigravity"
        )
        self.assertIn(".claude/skills (claude)", err2)
        self.assertIn(".agents/skills (codex, antigravity)", err2)
        self.assertTrue((repo / ".claude" / "skills" / "mumwelt" / "SKILL.md").is_file())

    def test_install_link_overwrite_stale_files_and_dry_run(self) -> None:
        dest = self.tmp / "dest"

        # Dry run writes nothing.
        _, err = self.run_cli("skills", "install", str(dest), "--dry-run")
        self.assertIn("would install 3 skill(s)", err)
        self.assertFalse(dest.exists())

        # --link creates symlinks to bundled sources.
        _, err = self.run_cli("skills", "install", str(dest), "--link")
        self.assertIn("linked 3 skill(s)", err)
        linked = dest / "mumwelt"
        self.assertTrue(linked.is_symlink())
        self.assertEqual(linked.resolve(), (skills_pkg.SKILLS_DIR / "mumwelt").resolve())

        # Re-installing in copy mode replaces symlink cleanly without touching bundled source.
        self.run_cli("skills", "install", str(dest))
        self.assertFalse(linked.is_symlink())
        self.assertTrue((linked / "SKILL.md").is_file())

        # Stale leftover files inside an installed skill dir are cleaned up on reinstall.
        stale = linked / "stale.txt"
        stale.write_text("old", encoding="utf-8")
        self.run_cli("skills", "install", str(dest))
        self.assertFalse(stale.exists())

        # Broken symlink is cleanly replaced.
        broken = dest / "mumwelt-code"
        skills_pkg._remove_entry(broken)
        broken.symlink_to(self.tmp / "nonexistent")
        self.assertTrue(broken.is_symlink() and not broken.exists())
        self.run_cli("skills", "install", str(dest), "--skill", "mumwelt-code")
        self.assertFalse(broken.is_symlink())
        self.assertTrue((broken / "SKILL.md").is_file())

    def test_link_fallback_to_copy_on_oserror(self) -> None:
        dest = self.tmp / "fallback-dest"
        with mock.patch.object(Path, "symlink_to", side_effect=OSError("symlinks disabled")):
            _, err = self.run_cli("skills", "install", str(dest), "--link")
        self.assertIn("falling back to copy", err)
        self.assertFalse((dest / "mumwelt").is_symlink())
        self.assertTrue((dest / "mumwelt" / "SKILL.md").is_file())

    def test_refuses_to_overwrite_bundled_source(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            self.run_cli("skills", "install", str(skills_pkg.SKILLS_DIR))
        self.assertIn("refusing to overwrite", str(ctx.exception))

    def test_status_and_uninstall(self) -> None:
        (self.home / ".claude").mkdir()
        (self.home / ".codex").mkdir()

        # Install copies to claude, symlinks to codex (~/.agents/skills).
        self.run_cli("skills", "install", "-t", "claude")
        self.run_cli("skills", "install", "-t", "codex", "--link")

        # Mutate one copied skill so it reports outdated; add an unrelated user skill.
        (self.home / ".claude" / "skills" / "mumwelt-publish" / "SKILL.md").write_text(
            "modified", encoding="utf-8"
        )
        unrelated = self.home / ".claude" / "skills" / "my-other-skill"
        unrelated.mkdir()
        (unrelated / "SKILL.md").write_text("---\nname: my-other-skill\n---\n", encoding="utf-8")

        out_json, _ = self.run_cli("skills", "status", "--json")
        data = json.loads(out_json)
        self.assertEqual(data["scope"], "global")
        by_id = {row["id"]: row for row in data["targets"]}
        self.assertTrue(by_id["claude"]["detected"])
        self.assertEqual(by_id["claude"]["skills"]["mumwelt"], "installed")
        self.assertEqual(by_id["claude"]["skills"]["mumwelt-publish"], "outdated")
        self.assertTrue(by_id["codex"]["detected"])
        self.assertEqual(by_id["codex"]["skills"]["mumwelt"], "linked")
        self.assertEqual(by_id["antigravity"]["skills"]["mumwelt"], "missing")

        # Human-readable table runs cleanly.
        out_table, _ = self.run_cli("skills", "status")
        self.assertIn("claude", out_table)
        self.assertIn("antigravity", out_table)
        self.assertIn("3/3 linked", out_table)

        # Dry-run uninstall changes nothing.
        _, err_dry = self.run_cli("skills", "uninstall", "--dry-run")
        self.assertIn("would remove", err_dry)
        self.assertTrue((self.home / ".claude" / "skills" / "mumwelt").exists())

        # Real uninstall removes bundled skills from both locations, preserves unrelated skill & bundled source.
        _, err_rm = self.run_cli("skills", "uninstall")
        self.assertIn("removed 3 skill(s) from ~/.agents/skills (agents)", err_rm)
        self.assertIn("removed 3 skill(s) from ~/.claude/skills (claude)", err_rm)
        self.assertFalse((self.home / ".claude" / "skills" / "mumwelt").exists())
        self.assertFalse((self.home / ".agents" / "skills" / "mumwelt").is_symlink())
        self.assertTrue((unrelated / "SKILL.md").is_file())
        self.assertTrue((skills_pkg.SKILLS_DIR / "mumwelt" / "SKILL.md").is_file())

        # Second uninstall reports nothing to uninstall.
        _, err_empty = self.run_cli("skills", "uninstall")
        self.assertIn("nothing to uninstall", err_empty)

    def test_project_status_and_selective_uninstall(self) -> None:
        repo = self.tmp / "proj"
        repo.mkdir()
        self.run_cli("skills", "install", "--project", "--dir", str(repo))
        self.run_cli("skills", "install", "--project", "--dir", str(repo), "-t", "claude")

        out_json, _ = self.run_cli("skills", "status", "--project", "--dir", str(repo), "--json")
        data = json.loads(out_json)
        self.assertEqual(data["scope"], "project")
        by_id = {row["id"]: row for row in data["targets"]}
        self.assertTrue(by_id["agents"]["detected"])
        self.assertEqual(by_id["agents"]["skills"]["mumwelt"], "installed")
        self.assertTrue(by_id["claude"]["detected"])
        self.assertEqual(by_id["claude"]["skills"]["mumwelt"], "installed")
        self.assertFalse(by_id["windsurf"]["detected"])

        # Remove a single skill from claude project dir only.
        _, err = self.run_cli(
            "skills", "uninstall", "--project", "--dir", str(repo), "-t", "claude", "--skill", "mumwelt-code"
        )
        self.assertIn("removed 1 skill(s)", err)
        self.assertFalse((repo / ".claude" / "skills" / "mumwelt-code").exists())
        self.assertTrue((repo / ".claude" / "skills" / "mumwelt").exists())
        self.assertTrue((repo / ".agents" / "skills" / "mumwelt-code").exists())

        # Explicit target uninstall when nothing found prints a clear notice.
        _, err_none = self.run_cli("skills", "uninstall", "--project", "--dir", str(repo), "-t", "windsurf")
        self.assertIn("no mumwelt skills found", err_none)

        # Project-wide uninstall sweeps both .agents/skills and .claude/skills.
        _, err_all = self.run_cli("skills", "uninstall", "--project", "--dir", str(repo))
        self.assertIn("removed 3 skill(s)", err_all)
        self.assertIn("removed 2 skill(s)", err_all)
        self.assertFalse((repo / ".agents" / "skills" / "mumwelt").exists())
        self.assertFalse((repo / ".claude" / "skills" / "mumwelt").exists())

    def test_invalid_flag_combinations_exit_cleanly(self) -> None:
        with self.assertRaises(SystemExit):
            self.run_cli("skills", "install", "/some/dir", "-t", "codex")
        with self.assertRaises(SystemExit):
            self.run_cli("skills", "install", "--dir", str(self.work))
        with self.assertRaises(SystemExit):
            self.run_cli("skills", "install", "--project", "/some/dir")
        with self.assertRaises(SystemExit):
            self.run_cli("skills", "install", "-t", "nonexistent-harness")
        with self.assertRaises(SystemExit):
            self.run_cli("skills", "status", "--dir", str(self.work))


if __name__ == "__main__":
    unittest.main()
