"""Run with python -I in a fresh environment containing only the installed wheel and its dependencies."""
from importlib.metadata import distribution
from importlib.util import find_spec
from pathlib import Path
import unittest
from unittest.mock import Mock

from aiohttp.test_utils import TestClient, TestServer

import avatarrt
from avatarrt.__main__ import create_app

ROOT = Path(__file__).resolve().parents[1]


class InstalledGateway(unittest.IsolatedAsyncioTestCase):
    def test_package_contents(self):
        package = Path(avatarrt.__file__).resolve().parent
        source = ROOT / "avatarrt"
        self.assertNotEqual(package, source)
        for optional in ("torch", "cv2"):
            self.assertIsNone(find_spec(optional), "Use a clean gateway environment")
        for module in source.rglob("*.py"):
            path = module.relative_to(source)
            self.assertEqual((package / path).read_bytes(), module.read_bytes(), path)

        dist = distribution("avatarrt")
        metadata = next(path for path in dist.files if path.name == "METADATA")
        notices = dist.locate_file(metadata.parent / "licenses")
        for file in [ROOT / "LICENSE", ROOT / "THIRD_PARTY_NOTICES.md", *(ROOT / "licenses").glob("*.txt")]:
            path = file.relative_to(ROOT)
            self.assertEqual((notices / path).read_bytes(), file.read_bytes(), path)

    async def test_serves_embedded_browser(self):
        app = create_app(Mock(), Mock(), tts_url="http://tts.invalid/speech",
                         tts_model="fixture", tts_voice="fixture", avatar_url="http://avatar.invalid")
        async with TestClient(TestServer(app)) as client:
            for asset in (ROOT / "avatarrt/web").iterdir():
                if not asset.is_file() or asset.name.startswith("."):
                    continue
                route = "/" if asset.name == "index.html" else f"/assets/{asset.name}"
                async with client.get(route) as response:
                    self.assertEqual(response.status, 200, route)
                    self.assertEqual(await response.read(), asset.read_bytes(), route)


if __name__ == "__main__":
    unittest.main()
