"""AngelSlim's Hy4.1-Flash GGUF builds in the Models catalog, the install plan and the setup branch (strata_control/hy4_gguf.py)."""
from __future__ import annotations

import os
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "tools"))

import setup  # noqa: E402
import strata_mcp as M  # noqa: E402
from strata_control import hy4_family as hy4, hy4_flash, hy4_gguf  # noqa: E402

NV = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "vram_gb": 32.0, "usable": True, "vendor": "nvidia"}
AMD = {"index": 0, "name": "AMD Radeon RX 9070", "vram_gb": 16.0, "usable": True, "vendor": "amd"}
INTEL = {"index": 0, "name": "Intel Arc B580", "vram_gb": 12.0, "usable": True, "vendor": "intel"}
MAC = {"index": 0, "name": "Apple M4 Max", "vram_gb": 0.0, "unified_gb": 128.0, "usable": True, "vendor": "apple"}


class Data(unittest.TestCase):
    def test_the_pins_are_the_repositorys(self):
        self.assertEqual(hy4_gguf.REPO, "AngelSlim/Hy4.1-flash-GGUF")
        self.assertEqual(hy4_gguf.REVISION, "6e4532ba75ed34cb38480222dc72836f37a4693e")
        self.assertTrue(re.fullmatch(r"[0-9a-f]{40}", hy4_gguf.REVISION))
        self.assertEqual(hy4_gguf.COMPANION_REPO, "strata-engine/Hy4.1-Flash-Strata")
        self.assertEqual(hy4_gguf.COMPANION_REVISION, "6b6d5cd2c49537889a02722ad0efda13324aa856")
        self.assertTrue(re.fullmatch(r"[0-9a-f]{40}", hy4_gguf.COMPANION_REVISION))
        for name, (size, sha) in hy4_gguf.FILES.items():
            self.assertTrue(re.fullmatch(r"[0-9a-f]{64}", sha), name)
            self.assertGreater(size, 10**9, name)
        self.assertEqual(hy4_gguf.files_of("IQ2_CH"), [
            "Hy4.1-flash-IQ2_CH-00001-of-00002.gguf",
            "Hy4.1-flash-IQ2_CH-00002-of-00002.gguf",
            hy4_gguf.DFLY_FILE,
            hy4_gguf.VISION_FILE,
        ])
        self.assertEqual(hy4_gguf.files_of("IQ2_AH"), [
            "Hy4.1-flash-IQ2_AH-00001-of-00002.gguf",
            "Hy4.1-flash-IQ2_AH-00002-of-00002.gguf",
            hy4_gguf.DFLY_FILE,
            hy4_gguf.VISION_FILE,
        ])
        self.assertEqual(hy4_gguf.files_of("Q4_K_M", vision=False), [
            "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
            "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf",
            hy4_gguf.DFLY_FILE,
        ])
        self.assertEqual(hy4_gguf.files_of("Q4_K_M", vision=False, dfly=False), [
            "Hy4.1-flash-Q4_K_M-00001-of-00002.gguf",
            "Hy4.1-flash-Q4_K_M-00002-of-00002.gguf",
        ])
        self.assertTrue(all(n in hy4_gguf.pins() for b in hy4_gguf.ORDER for n in hy4_gguf.files_of(b)))
        # All 3 live builds share the exact same Hy4.1 Shard-2 SHA-256
        for b in hy4_gguf.ORDER:
            s2 = hy4_gguf.second_shard_name(b)
            self.assertEqual(hy4_gguf.FILES[s2], (hy4_gguf.SHARD2_BYTES, hy4_gguf.SHARD2_SHA256))
        self.assertEqual(
            hy4_gguf.url_of("Hy4.1-flash-IQ2_CH-00001-of-00002.gguf"),
            f"https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF/resolve/{hy4_gguf.REVISION}/Hy4.1-flash-IQ2_CH-00001-of-00002.gguf",
        )
        for comp in (hy4_gguf.DFLY_FILE, hy4_gguf.VISION_FILE):
            self.assertEqual(
                hy4_gguf.url_of(comp),
                f"https://huggingface.co/{hy4_gguf.COMPANION_REPO}/resolve/{hy4_gguf.COMPANION_REVISION}/{comp}",
            )

    def test_sizes_and_the_default(self):
        self.assertEqual(hy4_gguf.ORDER, ("IQ2_CH", "IQ2_AH", "Q4_K_M"))
        self.assertEqual(hy4_gguf.DEFAULT_BUILD, "IQ2_CH")
        comp_bytes = hy4_gguf.DFLY_BYTES + hy4_gguf.VISION_BYTES
        self.assertEqual(hy4_gguf.download_gb("IQ2_CH"), round((62_736_392_224 + 63_360_616_128 + comp_bytes) / 1e9, 1))
        self.assertEqual(hy4_gguf.download_gb("IQ2_AH"), round((71_635_656_736 + 63_360_616_128 + comp_bytes) / 1e9, 1))
        self.assertEqual(hy4_gguf.download_gb("Q4_K_M"), round((104_986_517_536 + 63_360_616_128 + comp_bytes) / 1e9, 1))
        self.assertEqual(hy4_gguf.DEFAULT_CONTEXT, 131072)
        self.assertEqual(hy4_gguf.canonical("iq2_ch"), "IQ2_CH")
        self.assertEqual(hy4_gguf.canonical("iq2_ah"), "IQ2_AH")
        self.assertEqual(hy4_gguf.canonical("q4_k_m"), "Q4_K_M")
        self.assertIsNone(hy4_gguf.canonical("SQ-64"))
        self.assertIsNone(hy4_gguf.canonical("Q3_K"))  # pending until AngelSlim uploads shard 1

    def test_the_ram_words_and_recommendations(self):
        self.assertEqual(hy4_gguf.fit_words("Q4_K_M", 192)["level"], "ok")
        self.assertEqual(hy4_gguf.fit_words("Q4_K_M", 128)["level"], "ok")
        self.assertEqual(hy4_gguf.fit_words("Q4_K_M", None)["level"], "unknown")
        tight = hy4_gguf.fit_words("Q4_K_M", 64)
        self.assertEqual((tight["level"], tight["suggest"]), ("tight", "IQ2_CH"))
        self.assertEqual(hy4_gguf.fit_words("IQ2_CH", 64)["level"], "ok")
        self.assertEqual(hy4_gguf.fit_words("IQ2_AH", 96)["level"], "ok")
        self.assertEqual(hy4_gguf.recommend(192, 32), "Q4_K_M")
        self.assertEqual(hy4_gguf.recommend(128, 32), "Q4_K_M")
        self.assertEqual(hy4_gguf.recommend(96, None, unified=True), "IQ2_AH")
        self.assertEqual(hy4_gguf.recommend(64, 16), "IQ2_CH")

    def test_local_files_need_the_exact_size_and_no_part_file(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            name = hy4_gguf.VISION_FILE
            (folder / name).write_bytes(b"short")
            self.assertEqual(hy4_gguf.local_files(folder), {})
            with mock.patch.dict(hy4_gguf.COMPANION_FILES, {name: (5, "0" * 64)}):
                self.assertEqual(list(hy4_gguf.local_files(folder)), [name])
                (folder / (name + ".part")).write_bytes(b"x")
                self.assertEqual(hy4_gguf.local_files(folder), {})


class Setup(unittest.TestCase):
    def test_the_family_table_and_the_pins(self):
        models = setup.HY4_FAMILIES["hy4-flash"]["models"]
        self.assertEqual([b for b in models if models[b]["format"] == "gguf"], list(hy4_gguf.ORDER))
        self.assertEqual([b for b in models if models[b]["format"] == "strata"], [])  # no public .strata quants for Hy4.1
        self.assertEqual(models["IQ2_CH"]["ram_gb"], 64)
        self.assertEqual(models["IQ2_AH"]["ram_gb"], 80)
        self.assertEqual(models["Q4_K_M"]["ram_gb"], 128)
        self.assertEqual(setup.REPO_PINS[hy4_gguf.REPO], hy4_gguf.pins())
        self.assertEqual(setup.REPO_PINS[hy4_gguf.COMPANION_REPO], hy4_gguf.COMPANION_FILES)
        self.assertEqual(setup.HF_REVISIONS[hy4_gguf.COMPANION_REPO], hy4_gguf.COMPANION_REVISION)
        self.assertTrue(setup.sizes_of_family(setup.HY4_FAMILIES["hy4-flash"]).keys() >= set(hy4_gguf.ORDER))

    def test_the_run_config_of_a_gguf_install_is_read_back_as_its_size(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "strata-hy4-flash-iq2_ah.json"
            cfg.write_text('{"arch": "hy4-flash", "args": ["--native", "x.gguf", "--context", "131072", "--vision-shard", "m.gguf"], "port": 18500}', encoding="utf-8")
            got = setup.choices_from_config(cfg)
        self.assertEqual((got["family"], got["model"], got["context"], got["vision"]), ("hy4-flash", "IQ2_AH", 131072, "yes"))

    def test_setup_refuses_a_gguf_build_without_any_usable_gpu_before_fetching(self):
        a = types.SimpleNamespace(model="IQ2_CH", vision=None, gguf_dir=None, models_dir=None, backend=None, gpus=None, context=None)
        with mock.patch.object(setup, "download", side_effect=AssertionError("nothing is downloaded")), mock.patch.object(setup, "fail", side_effect=SystemExit(2)) as failed:
            with self.assertRaises(SystemExit):
                setup.install_hy4_flash(a, "hy4-flash", None, False, [], None, [], 18500, 128.0, None)
        self.assertIn("no usable GPU", failed.call_args.args[0])


class Catalog(unittest.TestCase):
    def setUp(self):
        patch = mock.patch.dict(os.environ, {"STRATA_HY4_SHOW": "0", "STRATA_HY4_GGUF_SHOW": "0"})
        patch.start()
        self.addCleanup(patch.stop)
        # The hardware supplied to the catalog can differ from the host running it.
        probe = mock.patch.object(hy4_gguf, "runs_here", return_value=False)
        probe.start()
        self.addCleanup(probe.stop)
        self.s = M.Strata(HERE)

    def rows(self, hw):
        fams = {f["family"]: f for f in self.s.model_table(hw)}
        if "hy4-flash" not in fams:
            return {}
        return {x["model"]: x for x in fams["hy4-flash"]["sizes"] if x.get("format") == "gguf"}

    def test_all_four_gpu_vendors_get_all_three_hy41_builds(self):
        for hw in (
            {"ram_gb": 192.0, "gpus": [NV]},
            {"ram_gb": 192.0, "gpus": [AMD]},
            {"ram_gb": 192.0, "gpus": [INTEL]},
            {"ram_gb": 128.0, "gpus": [MAC], "mac": {"chip": "Apple M4 Max", "macos": "15.4", "unified_gb": 128.0}},
        ):
            by = self.rows(hw)
            self.assertEqual(list(by), ["IQ2_CH", "IQ2_AH", "Q4_K_M"], hw)
            self.assertEqual(by["IQ2_CH"]["id"], "hy4-flash-iq2_ch")
            self.assertEqual(by["IQ2_AH"]["id"], "hy4-flash-iq2_ah")
            self.assertEqual(by["Q4_K_M"]["id"], "hy4-flash-q4_k_m")
            self.assertEqual(by["IQ2_CH"]["hy4"]["context"], 131072)
            self.assertTrue(by["IQ2_CH"]["images"])

    def test_a_pc_with_64_gb_ram_recommends_iq2_ch_and_warns_on_q4_k_m(self):
        by = self.rows({"ram_gb": 64.0, "gpus": [{"index": 0, "name": "NVIDIA RTX 4060", "vram_gb": 8.0, "usable": True, "vendor": "nvidia"}]})
        self.assertEqual(by["IQ2_CH"]["on_this_pc"], "fits")
        self.assertTrue(by["IQ2_CH"]["hy4"]["recommended"])
        self.assertEqual(by["Q4_K_M"]["on_this_pc"], "may run slower")
        self.assertEqual(by["Q4_K_M"]["hy4"]["fit"]["suggest"], "IQ2_CH")

    def test_no_gpu_gets_no_gguf_build_unless_installed(self):
        self.assertEqual(self.rows({"ram_gb": 192.0, "gpus": []}), {})
        with mock.patch.object(self.s, "configs", return_value=[Path("strata-hy4-flash-iq2_ch.json")]):
            by = self.rows({"ram_gb": 192.0, "gpus": []})
            self.assertEqual(list(by), ["IQ2_CH"])
            self.assertTrue(by["IQ2_CH"]["installed"])
            # An installed config stays visible for management without enabling new CPU installs.
            with mock.patch.object(self.s, "hardware", return_value={"gpus": []}), mock.patch.object(self.s, "hy4_visible", return_value=False):
                schema = next(t for t in M.Tools(self.s).defs() if t["name"] == "strata_install")
                self.assertNotIn("hy4-flash", schema["inputSchema"]["properties"]["family"]["enum"])
                self.assertNotIn("hy4-flash", self.s.install_tables({"gpus": []})[1])


def small_legacy_files():
    return mock.patch.dict(hy4.FILES, {name: (16, digest) for name, (_, digest) in hy4.FILES.items()})


class InstallEligibility(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.s = M.Strata(Path(root.name), HERE)
        self.tools = M.Tools(self.s)
        self.hw = {"ram_gb": 192.0, "gpus": []}
        for patch in (mock.patch.dict(os.environ, STRATA_HY4_SOURCE="", STRATA_HY4_SHOW="0", STRATA_HY4_GGUF_SHOW="0"),
                      mock.patch.object(self.s, "hardware", return_value=self.hw),
                      mock.patch.object(self.s, "disk_free", return_value=900.0)):
            patch.start()
            self.addCleanup(patch.stop)
        launch = mock.patch.object(self.tools, "launch_install", return_value={})
        self.launch = launch.start()
        self.addCleanup(launch.stop)

    def catalog(self):
        result = self.tools.call("strata_models", {})
        return {r["model"]: r for f in result["families"] if f["family"] == "hy4-flash" for r in f["sizes"]}

    def choices(self):
        props = next(t for t in self.tools.defs() if t["name"] == "strata_install")["inputSchema"]["properties"]
        return props["family"]["enum"], props["model"]["enum"]

    def rejected(self, model):
        for family in (None, "hy4-flash"):
            args = {"model": model}
            if family:
                args["family"] = family
            with self.subTest(args=args):
                with self.assertRaisesRegex(M.ToolError, "GPU"):
                    self.tools.call("strata_install", {**args, "confirm": True})
                with self.assertRaisesRegex(M.ToolError, "GPU"):
                    self.tools.install_plan(family, model, None, None, None, None, None, None, None, None, None)
        self.launch.assert_not_called()

    def test_no_usable_card_cannot_start_a_download(self):
        vega = dict(AMD, name="Vega", arch="gfx900")
        vega["usable"] = setup.amd_problem(vega) is None
        self.assertFalse(vega["usable"])
        for cards, vendor in (([], None), ([], "nvidia"), ([vega], "amd"), ([vega, dict(NV, usable=False)], None),
                              ([AMD], "nvidia"), ([dict(NV, vram_gb=0)], None)):
            with self.subTest(cards=cards, vendor=vendor):
                self.hw.update(gpus=cards, engine_vendor=vendor)
                self.assertEqual(self.catalog(), {})
                families, models = self.choices()
                self.assertNotIn("hy4-flash", families)
                self.assertFalse({"IQ2_CH", "IQ2_AH"} & set(models))
                self.assertIn("Q4_K_M", models)  # Ornith also uses this name
                self.assertIn("SQ-96", models)   # Ling also uses this name
                self.rejected("IQ2_AH")
        with self.assertRaises(M.ToolError):
            self.tools.install_plan(None, "not-a-build", None, None, None, None, None, None, None, None, None)
        self.assertIn("ornith", self.tools.call("strata_install", {"family": "ornith", "model": "Q4_K_M"})["plan"]["setup_command"])

    def test_legacy_source_cannot_enable_gguf_or_a_default_download_without_a_gpu(self):
        os.environ["STRATA_HY4_SOURCE"] = "https://example.invalid/legacy"
        self.assertFalse(set(hy4_gguf.ORDER) & set(self.catalog()))
        self.assertNotIn("IQ2_AH", self.choices()[1])
        for name in hy4_gguf.ORDER:
            self.rejected(name)
        with self.assertRaisesRegex(M.ToolError, "GPU"):
            self.tools.call("strata_install", {"family": "hy4-flash", "confirm": True})
        self.launch.assert_not_called()
        self.hw.update(gpus=[NV])
        self.assertIn("SQ-64", self.choices()[1])
        self.assertIn("SQ-64", self.tools.call("strata_install", {"family": "hy4-flash", "model": "SQ-64"})["plan"]["setup_command"])

    def test_shared_names_require_family_even_when_a_source_disappears(self):
        self.hw.update(gpus=[NV])
        os.environ["STRATA_HY4_SOURCE"] = "https://example.invalid/legacy"
        args = {"family": "hy4-flash", "model": "SQ-96"}
        self.assertEqual(self.tools.call("strata_install", args)["plan"]["family"], "hy4-flash")
        for source in (os.environ["STRATA_HY4_SOURCE"], ""):
            os.environ["STRATA_HY4_SOURCE"] = source
            for model in ("SQ-96", "Q4_K_M", "IQ3_S"):
                for confirm in (False, True):
                    with self.subTest(model=model, source=source, confirm=confirm):
                        with self.assertRaisesRegex(M.ToolError, "specify family"):
                            self.tools.call("strata_install", {"model": model, "confirm": confirm})
        with self.assertRaisesRegex(M.ToolError, "source"):
            self.tools.call("strata_install", {**args, "confirm": True})
        self.launch.assert_not_called()
        ling = self.tools.call("strata_install", {"family": "ling-3.2-air", "model": "SQ-96"})
        self.assertEqual(ling["plan"]["family"], "ling-3.2-air")

    @small_legacy_files()
    def test_legacy_library_prefers_one_complete_copy_for_the_requested_vision_setting(self):
        self.hw.update(gpus=[NV])
        for main, child, vision, winner in (("full", "primary", "yes", "root"),
                                            ("primary", "full", "yes", "models"),
                                            ("full", "full", "yes", "root"),
                                            ("text", "full", "yes", "models"),
                                            ("text", "full", "no", "root"),
                                            ("text", "images", "yes", None)):
            library = self.s.root / f"Strata-{main}-{child}-{vision}"
            os.environ["STRATA_MODELS_DIR"] = str(library)
            for base, contents in ((library, main), (library / "models", child)):
                folder = base / hy4.FAMILY
                folder.mkdir(parents=True)
                for model in ("SQ-64", "SQ-96"):
                    (folder / hy4.build_file(model)).write_bytes(bytes(16))
                if contents in ("full", "text"):
                    (folder / hy4.ENGRAM_FILE).write_bytes(bytes(16))
                if contents in ("full", "images"):
                    (folder / hy4.VISION_FILE).write_bytes(bytes(16))
            for source in ("", "https://example.invalid/legacy"):
                os.environ["STRATA_HY4_SOURCE"] = source
                for model in ("SQ-64", "SQ-96"):
                    with self.subTest(main=main, child=child, vision=vision, model=model, source=source):
                        args = dict(family=hy4.FAMILY, model=model, data_dir=str(library), vision=vision)
                        self.launch.reset_mock()
                        if winner is None and not source:
                            with self.assertRaisesRegex(M.ToolError, "source"):
                                self.tools.call("strata_install", dict(args, confirm=True))
                            self.launch.assert_not_called()
                            continue
                        preview = self.tools.call("strata_install", args)["plan"]
                        self.tools.call("strata_install", dict(args, confirm=True))
                        self.launch.assert_called_once()
                        plan, argv = self.launch.call_args.args
                        expected = library if winner == "root" else library / "models"
                        for result in (preview, plan):
                            self.assertEqual(result["model_folder"], str(expected / hy4.FAMILY))
                            self.assertEqual(result["files_complete"], winner is not None)
                            if winner:
                                self.assertEqual((result["download_gb"], result["download_left_gb"]), (0, 0))
                        if winner == "root":
                            self.assertIn("--models-dir", argv)
                            self.assertEqual(argv[argv.index("--models-dir") + 1], str(library))
                        else:
                            self.assertNotIn("--models-dir", argv)

    def test_legacy_partial_primary_resumes_in_its_own_library(self):
        self.hw.update(gpus=[NV])
        self.s.disk_free.return_value = 100.0
        sizes = {name: hy4.size_of(name) for name in hy4.FILES}
        for model in ("SQ-64", "SQ-96"):
            with self.subTest(model=model), small_legacy_files(), mock.patch.object(hy4, "size_of", side_effect=sizes.get):
                library = self.s.root / ("Strata-" + model)
                os.environ.update(STRATA_MODELS_DIR=str(library), STRATA_HY4_SOURCE="")
                folder = library / hy4.FAMILY
                folder.mkdir(parents=True)
                primary = hy4.build_file(model)
                for name in hy4.files_of(model, True):
                    (folder / name).write_bytes(bytes(16))
                (folder / (primary + ".part")).write_bytes(b"x")
                args = dict(family=hy4.FAMILY, model=model, data_dir=str(library), vision="yes")
                self.launch.reset_mock()
                for confirm in (False, True):
                    with self.assertRaisesRegex(M.ToolError, "source"):
                        self.tools.call("strata_install", dict(args, confirm=confirm))
                self.launch.assert_not_called()

                os.environ["STRATA_HY4_SOURCE"] = "https://example.invalid/legacy"
                preview = self.tools.call("strata_install", args)["plan"]
                gb = round(sizes[primary] / 1e9, 1)
                self.assertEqual(preview["download_gb"], gb)
                self.tools.call("strata_install", dict(args, confirm=True))
                self.launch.assert_called_once()
                plan, argv = self.launch.call_args.args
                self.assertEqual(argv[argv.index("--models-dir") + 1], str(library))
                for result in (preview, plan):
                    self.assertEqual(result["model_folder"], str(folder))
                    self.assertFalse(result["files_complete"])
                    self.assertEqual((result["download_gb"], result["download_left_gb"]), (gb, gb))

                child = library / "models" / hy4.FAMILY
                child.mkdir(parents=True)
                (folder / hy4.VISION_FILE).rename(child / hy4.VISION_FILE)
                split = self.tools.call("strata_install", args)["plan"]
                self.assertEqual(split["model_folder"], str(folder))
                self.assertEqual(split["download_gb"], round((sizes[primary] + sizes[hy4.VISION_FILE]) / 1e9, 1))

                for name in (primary, hy4.ENGRAM_FILE):
                    (child / name).write_bytes(bytes(16))
                complete = self.tools.call("strata_install", args)["plan"]
                self.assertEqual(complete["model_folder"], str(child))
                self.assertTrue(complete["files_complete"])
                self.assertEqual(complete["download_gb"], 0)

    @small_legacy_files()
    def test_legacy_partial_engram_requires_a_source_unless_setup_marked_it_done(self):
        self.hw.update(gpus=[NV])
        library = self.s.root / "Strata-library"
        os.environ["STRATA_MODELS_DIR"] = str(library)
        folder = library / hy4.FAMILY
        folder.mkdir(parents=True)
        for name in hy4.files_of("SQ-64", True):
            (folder / name).write_bytes(bytes(16))
        (folder / (hy4.ENGRAM_FILE + ".part")).write_bytes(b"x")
        args = dict(family=hy4.FAMILY, model="SQ-64", data_dir=str(library))
        with self.assertRaisesRegex(M.ToolError, "source"):
            self.tools.call("strata_install", dict(args, confirm=True))
        self.launch.assert_not_called()
        os.environ["STRATA_HY4_SOURCE"] = "https://example.invalid/legacy"
        # Model a nonzero download while keeping the files on disk small.
        with mock.patch.object(hy4, "size_of", return_value=67_584_905_216):
            plan = self.tools.call("strata_install", args)["plan"]
            self.assertFalse(plan["files_complete"])
            self.assertEqual((plan["download_gb"], plan["download_left_gb"]), (67.6, 67.6))
            self.assertEqual(self.catalog()["SQ-64"]["remaining_download_gb"], 67.6)
        (folder / (hy4.ENGRAM_FILE + ".done")).write_text("done")
        plan = self.tools.call("strata_install", args)["plan"]
        self.assertTrue(plan["files_complete"])
        self.assertEqual((plan["download_gb"], plan["download_left_gb"]), (0, 0))

    def test_desktop_legacy_library_is_used_only_when_it_is_the_requested_data_dir(self):
        self.hw.update(gpus=[NV])
        library = self.s.root / "Strata-library"
        other = self.s.root / "Strata-other"
        folder = library / hy4.FAMILY
        folder.mkdir(parents=True)
        # A different data root is not itself a library, even if it has a loose copy of this build.
        (other / hy4.FAMILY).mkdir(parents=True)
        os.environ.update(STRATA_MODELS_DIR=str(library), STRATA_SETTINGS_FILE=str(self.s.root / "settings.json"))
        with small_legacy_files():
            for model in ("SQ-64", "SQ-96"):
                for name in hy4.files_of(model, True):
                    (folder / name).write_bytes(bytes(16))
                    (other / hy4.FAMILY / name).write_bytes(bytes(16))
                args = {"family": hy4.FAMILY, "model": model, "data_dir": str(library)}
                for source in ("", "https://example.invalid/legacy"):
                    os.environ["STRATA_HY4_SOURCE"] = source
                    with self.subTest(model=model, source=source, target=library):
                        preview = self.tools.call("strata_install", args)["plan"]
                        self.launch.reset_mock()
                        self.tools.call("strata_install", {**args, "confirm": True})
                        self.launch.assert_called_once()
                        plan, argv = self.launch.call_args.args
                        for result in (preview, plan):
                            self.assertEqual(result["model_folder"], str(folder))
                            self.assertTrue(result["files_complete"])
                            self.assertEqual((result["download_gb"], result["download_left_gb"]), (0, 0))
                        self.assertIn("--models-dir", argv)
                        self.assertEqual(argv[argv.index("--models-dir") + 1], str(library))
                    with self.subTest(model=model, source=source, target=other):
                        self.launch.reset_mock()
                        request = {**args, "data_dir": str(other), "confirm": True}
                        if not source:
                            with self.assertRaisesRegex(M.ToolError, "source"):
                                self.tools.call("strata_install", request)
                            self.launch.assert_not_called()
                        else:
                            self.tools.call("strata_install", request)
                            self.launch.assert_called_once()
                            plan, argv = self.launch.call_args.args
                            self.assertEqual(plan["model_folder"], str(other / "models" / hy4.FAMILY))
                            self.assertFalse(plan["files_complete"])
                            self.assertNotIn("--models-dir", argv)

    def test_legacy_build_uses_the_requested_folder_and_rechecks_before_launch(self):
        self.hw.update(gpus=[NV])
        default = self.s.root / "Strata-default"
        target = self.s.root / "Strata-other"
        folder = target / "models" / hy4.FAMILY
        folder.mkdir(parents=True)
        os.environ.update(STRATA_DATA_DIR=str(default), STRATA_MODELS_DIR=str(default / "models"),
                          STRATA_SETTINGS_FILE=str(self.s.root / "settings.json"))
        with small_legacy_files():
            for model in ("SQ-64", "SQ-96"):
                for name in hy4.files_of(model, True):
                    (folder / name).write_bytes(bytes(16))
                args = {"family": hy4.FAMILY, "model": model, "data_dir": str(target)}
                plan = self.tools.call("strata_install", args)["plan"]
                self.assertEqual((plan["family"], plan["download_gb"], plan["files_complete"]), (hy4.FAMILY, 0, True))
                self.assertEqual(plan["data_folder"], str(target))
                if model == "SQ-64":
                    self.assertEqual(self.tools.call("strata_install", {"model": model, "data_dir": str(target)})["plan"]["family"], hy4.FAMILY)
                self.hw.update(gpus=[])
                with self.assertRaisesRegex(M.ToolError, "GPU"):
                    self.tools.call("strata_install", {**args, "confirm": True})
                self.hw.update(gpus=[NV])
            args = {"family": hy4.FAMILY, "model": "SQ-96", "data_dir": str(target)}
            # A shared file can disappear too. Without a source the old plan is no longer valid.
            (folder / hy4.ENGRAM_FILE).rename(target / hy4.ENGRAM_FILE)
            with self.assertRaisesRegex(M.ToolError, "source"):
                self.tools.call("strata_install", {**args, "confirm": True})
            (target / hy4.ENGRAM_FILE).rename(folder / hy4.ENGRAM_FILE)
            # The same build in the default folder must not silently replace the requested one.
            other = default / "models" / hy4.FAMILY
            other.mkdir(parents=True)
            (folder / hy4.build_file("SQ-96")).rename(other / hy4.build_file("SQ-96"))
            with self.assertRaisesRegex(M.ToolError, "source"):
                self.tools.call("strata_install", {**args, "confirm": True})
            with self.assertRaisesRegex(M.ToolError, "specify family"):
                self.tools.call("strata_install", {"model": "SQ-96", "data_dir": str(target), "confirm": True})
            self.launch.assert_not_called()

    def test_installed_configs_remain_visible_but_do_not_enable_installs(self):
        for build in ("iq2_ch", "sq-64"):
            (self.s.root / f"strata-hy4-flash-{build}.json").write_text("{}")
        for mac in (False, True):
            with self.subTest(mac=mac):
                if mac:
                    self.hw.update(mac={"unified_gb": 128.0}, gpus=[dict(MAC, usable=False)])
                rows = self.catalog()
                self.assertEqual(set(rows), {"IQ2_CH", "SQ-64"})
                for row in rows.values():
                    self.assertTrue(row["installed"])
                    self.assertFalse(row["offered"])
                    self.assertIsNone(row["on_this_pc"])
                self.rejected("IQ2_CH")
                self.rejected("SQ-64")

    def test_apple_unified_memory_and_mixed_cards_with_one_usable_card(self):
        for cards, mac in (([dict(AMD, usable=False), NV], None), ([dict(MAC, vram_gb=0)], {"unified_gb": 128.0})):
            with self.subTest(cards=cards):
                self.hw.update(gpus=cards, mac=mac)
                self.assertEqual(list(self.catalog()), list(hy4_gguf.ORDER))
                families, models = self.choices()
                self.assertIn("hy4-flash", families)
                self.assertIn("IQ2_AH", models)
                self.assertNotIn("SQ-64", models)
                for args in ({"model": "IQ2_AH"}, {"family": "hy4-flash", "model": "IQ2_AH"}):
                    self.assertIn("--family hy4-flash --model IQ2_AH", self.tools.call("strata_install", args)["plan"]["setup_command"])
                with self.assertRaises(M.ToolError):
                    self.tools.call("strata_install", {"family": "hy4-flash", "model": "SQ-64", "confirm": True})
                self.launch.assert_not_called()


class Plan(unittest.TestCase):
    def plan(self, model, hw, **kw):
        s = M.Strata(HERE)
        tools = M.Tools(s)
        with tempfile.TemporaryDirectory() as d, mock.patch.object(s, "hardware", return_value=hw), mock.patch.object(s, "disk_free", return_value=900.0), \
                mock.patch.object(s, "engine_gpus", return_value=[NV]), mock.patch.object(hy4_gguf, "runs_here", return_value=False):
            return tools.install_plan("hy4-flash", model, kw.pop("context", None), kw.pop("vision", None), kw.pop("kv", None), None, None, "cuda", None, None,
                                      data_dir=str(Path(d) / "Strata-data"), **kw)

    HW = {"ram_gb": 192.0, "gpus": [NV], "os": "Windows"}

    def test_no_context_asked_leaves_the_engines_own_fit_and_images_are_on(self):
        plan, args = self.plan("IQ2_CH", self.HW)
        self.assertNotIn("--context", args)
        self.assertEqual(args[:6], ["--yes", "--no-start", "--family", "hy4-flash", "--model", "IQ2_CH"])
        self.assertEqual(plan["images"], "yes")
        self.assertEqual(plan["download_gb"], hy4_gguf.download_gb("IQ2_CH"))

    def test_choices_reach_setup(self):
        _plan, args = self.plan("Q4_K_M", self.HW, context=65536, kv="fp16", drafter="mtp", mtp="on", vision="no")
        self.assertEqual(args[args.index("--context") + 1], "65536")
        self.assertEqual(args[args.index("--kv") + 1], "fp16")
        self.assertEqual(args[args.index("--drafter") + 1], "mtp")
        self.assertEqual(args[args.index("--mtp") + 1], "on")
        self.assertEqual(args[args.index("--vision") + 1], "no")

    def test_expected_files_are_the_two_hy41_shards_and_companions(self):
        out = M.expected_files(setup, "hy4-flash", "IQ2_CH", Path("/models"), True)
        self.assertEqual([(Path(x["path"]).name, x["role"]) for x in out], [
            ("Hy4.1-flash-IQ2_CH-00001-of-00002.gguf", "model"),
            ("Hy4.1-flash-IQ2_CH-00002-of-00002.gguf", "model"),
            (hy4_gguf.DFLY_FILE, "model"),
            (hy4_gguf.VISION_FILE, "vision"),
        ])
        self.assertEqual(out[0]["bytes"], 62_736_392_224)
        self.assertEqual(out[1]["bytes"], 63_360_616_128)
        self.assertEqual(out[2]["bytes"], hy4_gguf.DFLY_BYTES)
        self.assertEqual(out[3]["bytes"], hy4_gguf.VISION_BYTES)


class MtpSwitch(unittest.TestCase):
    """A Hy4.1-Flash GGUF config has `--mtp --draft-tokens 3`: --mtp is a switch there, not a folder."""

    CFG = {"arch": "hy4-flash", "exe": "component:strata-engine",
           "args": ["--native", "/nowhere/m-00001-of-00002.gguf", "--pack", "/nowhere/pack", "--context", "131072", "--mtp", "--draft-tokens", "3"]}

    def test_the_footprint_names_no_draft_folder(self):
        from strata_control import discovery
        fp = discovery.footprint(self.CFG)
        self.assertIsNone(fp.mtp)
        self.assertEqual(discovery.footprint({"args": ["--pack", "p", "--mtp", "/m/mtp"]}).mtp, Path("/m/mtp"))
        self.assertIsNone(discovery.footprint({"args": ["--mtp", "2"]}).mtp)

    def test_the_doctor_checks_no_draft_folder(self):
        from strata_control import doctor
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "strata-x.json"
            cfg.write_text(__import__("json").dumps({**self.CFG, "tokenizer": str(Path(d) / "tok")}), encoding="utf-8")
            found = doctor.inspect(cfg)
        names = [c.get("name") for c in found.get("components", [])]
        self.assertNotIn("mtp", names)

    def test_the_models_paths_name_no_draft_folder(self):
        s = M.Strata(HERE)
        files, dirs = s.model_paths(self.CFG)
        self.assertEqual([p.name for p in dirs], ["pack"])
        self.assertEqual(s.model_paths({"args": ["--mtp", "/m/mtp"]})[1], [Path("/m/mtp")])


class AppConfig(unittest.TestCase):
    def test_effort_position_end_is_not_sent_to_the_hy4_gguf_engine(self):
        from serve import server
        with tempfile.TemporaryDirectory() as d:
            exe = Path(d) / "strata"
            exe.write_bytes(b"\0--tail-role-token\0")
            tok = types.SimpleNamespace(encode=lambda text, parse_special=False: [7])
            self.assertEqual(server.effort_end_args({"effort_position": "end"}, str(exe), tok), ["--tail-role-token", "7"])
            self.assertIsNone(server.effort_end_args({"effort_position": "end", "arch": "hy4-flash"}, str(exe), tok))


class EngineWords(unittest.TestCase):
    def test_cuda12_is_no_longer_refused_with_stale_cuda13_message(self):
        self.assertFalse(hy4_flash.cuda12_without_gguf())
        self.assertFalse(hasattr(hy4_flash, "NO_GGUF_CUDA12"))


if __name__ == "__main__":
    unittest.main()
