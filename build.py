"""Build a portable Windows x64 folder and verify the release archive."""
import hashlib
import importlib.metadata as metadata
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
VERSION = "0.10.0-beta.7"
NAME = f"Shiny-Counter-v{VERSION}-Windows-x64"
APP = "ShinyDesktop"


def bundle():
    assets = [f"{i}.png" for i in range(1, 906)]
    assets += ["ball.png", "egg.png", "forest.png", "counter.png", "ShinyCounter.ico",
               "names.json", "credits.txt"]
    if set(p.name for p in Path("assets").iterdir()) != set(assets):
        raise ValueError("Unexpected or missing asset")
    args = [sys.executable, "-m", "PyInstaller", "--clean", "--noconfirm",
            "--onedir", "--windowed", "--name", APP, "--icon", "assets/ShinyCounter.ico"]
    for item in ("assets:assets", "desktop.py:.", "src/research.py:src", "src/i18n.py:src",
                 "src/enemy_panel.png:.", "src/enemy_panel_mask.png:."):
        args.extend(["--add-data", item])
    for mod in ("matplotlib", "scipy", "pandas", "torch", "IPython", "pytest", "PIL"):
        args.extend(["--exclude-module", mod])
    subprocess.run([*args, "src/launch.py"], check=True)


def notices(dest):
    dest.mkdir(exist_ok=True)
    prefix = Path(sys.base_prefix)
    shutil.copyfile(prefix / "LICENSE.txt", dest / "Python.txt")
    shutil.copyfile("assets/credits.txt", dest / "Artwork.txt")
    for f in (prefix / "tcl").glob("*/license.terms"):
        shutil.copyfile(f, dest / (f.parent.name + ".txt"))
    for name in ("numpy", "opencv-python", "pyinstaller"):
        dist = metadata.distribution(name)
        for f in dist.files or []:
            if "license" not in f.name.lower() or ".dist-info" not in str(f):
                continue
            path = dest / name / Path(*f.parts[1:])
            path.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(dist.locate_file(f), path)


def archive():
    src = ROOT / "dist" / APP
    for source, target, link, packaged in (
        ("README.md", "使用说明.md", "(README.en.md)", "(README.md)"),
        ("README.en.md", "README.md", "(README.md)", "(使用说明.md)"),
    ):
        guide = (ROOT / source).read_text(encoding="utf8")
        if guide.count(link) != 1:
            raise ValueError(f"Check language link in {source}")
        (src / target).write_text(guide.replace(link, packaged), encoding="utf8")
    notices(src / "licenses")
    result = src.parent / (NAME + ".zip")
    with ZipFile(result, "w", ZIP_DEFLATED, compresslevel=6) as z:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                rel = f.relative_to(src)
                if rel.parts[0] not in ("_internal", "licenses", APP + ".exe", "README.md", "使用说明.md"):
                    raise ValueError(f"Unexpected file {rel}")
                z.write(f, Path("Shiny-Counter") / rel)
    digest = hashlib.sha256(result.read_bytes()).hexdigest()
    result.with_suffix(".zip.sha256").write_text(f"{digest}  {result.name}\n", encoding="ascii")
    print(result, digest)
    return result


def verify(result, english=False):
    with TemporaryDirectory(prefix="计数测试-") as temp:
        with ZipFile(result) as z:
            z.extractall(temp)
        folder = Path(temp) / "Shiny-Counter"
        args = [folder / (APP + ".exe"), "--selftest"]
        if english:
            args.append("--english-test")
        run = subprocess.run(args, cwd=folder, timeout=100)
        failure = folder / "testdata" / "failure"
        passed = folder / "testdata" / ("english-passed" if english else "passed")
        error = folder / "selftest-error.txt"
        if error.exists():
            raise RuntimeError(error.read_text("utf8"))
        if run.returncode or not passed.exists() or passed.read_text() != "PASS" or (not english and failure.stat().st_size):
            raise RuntimeError(failure.read_text("utf8") if failure.exists() else run.returncode)
        print("English self-test PASS" if english else "Chinese self-test PASS")


if __name__ == "__main__":
    os.chdir(ROOT)
    bundle()
    result = archive()
    verify(result)
    verify(result, english=True)
    print("ZIP self-test PASS")
