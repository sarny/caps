"""Build the CAPS MOA extension from source."""

import argparse
import hashlib
import subprocess
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
MOA_HASH = "e2e5661d361c7e42912be4546168b10e858e85e64a75bc8627d5a5493ec30e63"
TREE_HASH = "948effed2d8969743d86515405be9cb09658ceb62a23e2d6325864683e992545"
TREE_URL = (
    "https://raw.githubusercontent.com/canoalberto/ROSE/"
    "c86c8e111c8f823d394639a8a3a0e3d3598ad5a7/"
    "src/main/java/moa/classifiers/trees/RandomSubspaceHT.java"
)


def moa_jar():
    if version("capymoa") != "0.14.0":
        raise RuntimeError("CAPS requires CapyMOA 0.14.0.")
    spec = find_spec("capymoa")
    return Path(spec.origin).parent / "jar" / "moa.jar"


def verify(content, expected, name):
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"{name} does not match the pinned SHA-256.")


def build(tree_source):
    moa = moa_jar()
    verify(moa.read_bytes(), MOA_HASH, "CapyMOA's MOA JAR")
    if tree_source:
        source = tree_source.read_bytes()
    else:
        with urlopen(TREE_URL, timeout=30) as response:
            source = response.read()
    verify(source, TREE_HASH, "ROSE's RandomSubspaceHT.java")

    BUILD.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=BUILD) as directory:
        work = Path(directory)
        tree = work / "RandomSubspaceHT.java"
        tree.write_bytes(source)
        classes = work / "classes"
        classes.mkdir()
        sources = sorted((ROOT / "java").rglob("*.java"))
        subprocess.run(["javac", "--release", "17", "-cp", str(moa), "-d", str(classes),
                        str(tree), *map(str, sources)], check=True)
        learner = work / "caps.jar"
        subprocess.run(["jar", "--create", "--file", str(learner), "-C", str(classes), "."],
                       check=True)
        manifest = work / "sizeof.mf"
        manifest.write_text("Premain-Class: sizeof.agent.SizeOfAgent\n\n")
        agent = work / "sizeof-agent.jar"
        subprocess.run(["jar", "--create", "--file", str(agent), "--manifest", str(manifest)],
                       check=True)
        agent.replace(BUILD / agent.name)
        learner.replace(BUILD / learner.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree-source", type=Path, help="Local copy of the pinned ROSE tree source.")
    build(parser.parse_args().tree_source)
