"""CapyMOA interface for the final CAPS classifier."""

import os
import shlex

import jpype
import jpype.imports

from build import BUILD, MOA_HASH, moa_jar, verify


def _start_jvm():
    if jpype.isJVMStarted():
        try:
            jpype.JClass("org.caps.moa.CAPS")
            agent = jpype.JClass("sizeof.agent.SizeOfAgent")
            if agent.sizeOf(jpype.JString("probe")) > 0:
                return
        except (TypeError, jpype.JException):
            pass
        raise RuntimeError("Import caps before capymoa in a fresh Python process.")

    moa = moa_jar()
    verify(moa.read_bytes(), MOA_HASH, "CapyMOA's MOA JAR")
    learner = BUILD / "caps.jar"
    agent = BUILD / "sizeof-agent.jar"
    if not learner.is_file() or not agent.is_file():
        raise FileNotFoundError("Run python build.py before importing caps.")

    arguments = shlex.split(os.environ.get(
        "CAPS_JVM_ARGS", "-Xms32m -Xmx8g -Xss4m -XX:ActiveProcessorCount=2 "
        "-XX:+DisableExplicitGC -Dweka.packageManager.loadPackages=false",
    ))
    jpype.startJVM(
        *arguments, f"-javaagent:{agent}", "--add-opens=java.base/java.util=ALL-UNNAMED",
        "--add-opens=java.base/java.lang=ALL-UNNAMED", "--enable-native-access=ALL-UNNAMED",
        classpath=[str(moa), str(learner)],
    )


_start_jvm()

from capymoa.base import MOAClassifier


class CAPS(MOAClassifier):
    """Candidate-Assessed Prequential Selection for imbalanced data streams."""

    def __init__(self, schema, random_seed=401):
        learner = jpype.JClass("org.caps.moa.CAPS")()
        super().__init__(moa_learner=learner, schema=schema, random_seed=random_seed)
