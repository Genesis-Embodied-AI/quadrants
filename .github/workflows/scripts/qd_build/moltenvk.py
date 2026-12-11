"""Build the bundled macOS Vulkan driver with the project's MSL 3.2 target."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .misc import get_cache_home

MOLTENVK_REVISION = "db66022459ffb663aa2b50f6b018bc2e124f5edf"
MSL_4_SELECTION = """#if MVK_XCODE_26
	if ( mvkOSVersionIsAtLeast(26.0) ) {
		_metalFeatures.mslVersionEnum = MTLLanguageVersion4_0;
		setMSLVersion(4, 0);
	} else
#endif
"""


def build_moltenvk() -> Path:
    """Return the directory containing the pinned MoltenVK dylib."""
    driver_dir = get_cache_home() / f"moltenvk-{MOLTENVK_REVISION}-msl32"
    driver = driver_dir / "libMoltenVK.dylib"
    if driver.is_file():
        return driver_dir

    driver_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=driver_dir) as temporary:
        source_dir = Path(temporary) / "source"
        build_dir = Path(temporary) / "build"
        subprocess.run(["git", "init", "--quiet", str(source_dir)], check=True)
        subprocess.run(
            ["git", "fetch", "--depth", "1", "https://github.com/KhronosGroup/MoltenVK.git", MOLTENVK_REVISION],
            cwd=source_dir,
            check=True,
        )
        subprocess.run(["git", "checkout", "--quiet", "--detach", "FETCH_HEAD"], cwd=source_dir, check=True)

        # MoltenVK uses the same version for SPIRV-Cross and the Metal runtime compiler. Keep both at
        # Quadrants' MSL 3.2 target even on newer macOS so the shipped path uses the baseline we validate.
        device_source = source_dir / "MoltenVK/MoltenVK/GPUObjects/MVKDevice.mm"
        original = device_source.read_text()
        if original.count(MSL_4_SELECTION) != 1:
            raise RuntimeError("Could not locate the pinned MoltenVK MSL version selection")

        device_source.write_text(original.replace(MSL_4_SELECTION, "", 1))
        subprocess.run(
            [
                "cmake",
                "-S",
                str(source_dir),
                "-B",
                str(build_dir),
                "-G",
                "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DCMAKE_OSX_ARCHITECTURES=arm64",
                "-DCMAKE_OSX_DEPLOYMENT_TARGET=15.0",
                "-DBUILD_SHARED_LIBS=ON",
            ],
            check=True,
        )
        subprocess.run(["cmake", "--build", str(build_dir), "--target", "MoltenVK"], check=True)
        staged_driver = Path(temporary) / driver.name
        shutil.copyfile(build_dir / "MoltenVK" / driver.name, staged_driver)
        os.replace(staged_driver, driver)
    return driver_dir
