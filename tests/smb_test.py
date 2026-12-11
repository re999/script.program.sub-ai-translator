import importlib
import io
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from core.retry import TranslationCancelled

SHARE = "smb://nas/share/Movies/"
MOVIE = SHARE + "Film 100% complete.mkv"
SUBTITLE = SHARE + "Film 日本語.SRT"


@pytest.fixture
def kodi(monkeypatch):
    files = {}
    reads = []
    writes = []
    dialogs = []
    dialog = Mock()
    dialog.yesno.return_value = True

    def progress():
        window = Mock()
        window.iscanceled.return_value = False
        dialogs.append(window)
        return window

    class File(io.BytesIO):
        def __init__(self, path, mode="r"):
            super().__init__(files[path] if mode == "r" else b"")
            self.path = path
            self.mode = mode

        def size(self):
            return len(self.getbuffer())

        def readBytes(self, count):
            reads.append((self.path, count))
            return self.read(count)

        def write(self, data):
            writes.append(len(data))
            return super().write(data) == len(data)

        def close(self):
            if not self.closed and self.mode == "w":
                files[self.path] = self.getvalue()
            super().close()

    def rename(source, destination):
        files[destination] = files.pop(source)
        return True

    vfs = SimpleNamespace(
        File=File,
        exists=files.__contains__,
        listdir=lambda directory: ([], [p[len(directory):] for p in files if p.startswith(directory)]),
        Stat=lambda path: SimpleNamespace(st_size=lambda: len(files[path])),
        rename=Mock(side_effect=rename),
        delete=lambda path: files.pop(path, None) is not None,
    )
    gui = SimpleNamespace(Dialog=lambda: dialog, DialogProgress=progress,
                          NOTIFICATION_INFO=0, NOTIFICATION_ERROR=1)
    monkeypatch.setitem(sys.modules, "xbmcgui", gui)
    monkeypatch.setitem(sys.modules, "xbmcvfs", vfs)
    xbmc = sys.modules["xbmc"]
    monkeypatch.setattr(xbmc, "Monitor", lambda: SimpleNamespace(abortRequested=lambda: False),
                        raising=False)
    monkeypatch.setattr(xbmc, "executebuiltin", Mock(), raising=False)

    smb = importlib.import_module("core.smb")
    monkeypatch.setattr(smb, "xbmcvfs", vfs)
    monkeypatch.setattr(smb, "xbmcgui", gui)
    return SimpleNamespace(smb=smb, vfs=vfs, files=files, reads=reads, writes=writes,
                           dialogs=dialogs, dialog=dialog, gui=gui, xbmc=xbmc)


@pytest.mark.parametrize("selection", ["external", "embedded", "cancel"])
def test_context_stages_video_and_hands_service_an_smb_path(kodi, monkeypatch, selection):
    context = importlib.import_module("context")
    monkeypatch.setattr(context, "xbmcgui", kodi.gui)
    monkeypatch.setattr(sys, "argv", ["context.py", MOVIE])
    mkv = b"m" * (4 * 1024 * 1024 + 17)
    kodi.files.update({MOVIE: mkv, SUBTITLE: b"original", SHARE + "poster.jpg": b"jpg"})
    workspaces = []

    def tracks(path):
        video = Path(path)
        workspaces.append(video.parent)
        assert video.name == "Film 100% complete.mkv"
        assert video.read_bytes() == mkv
        assert video.with_name("Film 日本語.SRT").read_bytes() == b"original"
        return [{"codec_id": "S_TEXT/UTF8", "language": "eng", "track_number": 2}]

    monkeypatch.setattr(context.subtitle_sources, "extract_subtitle_tracks", tracks)
    monkeypatch.setattr(context.subtitle_sources, "extract_subtitles_as_srt",
                        lambda path, index, report: "extracted")
    kodi.dialog.select.return_value = {"external": 0, "embedded": 1, "cancel": -1}[selection]

    context.main()

    assert kodi.reads == [(MOVIE, 4 * 1024 * 1024), (MOVIE, 17), (SUBTITLE, 8)]
    download = kodi.dialogs[0]
    # FakeAddon returns the localization ID as text.
    download.create.assert_called_once_with("Subtitle AI Translator", "30013")
    assert {call.args[1] for call in download.update.call_args_list} == {"30013"}
    assert download.update.call_args.args[0] == 100
    assert workspaces and all(not path.exists() for path in workspaces)
    assert all(window.close.call_count == 1 for window in kodi.dialogs)
    if selection == "embedded":
        extracted = SHARE + "Film 100% complete.eng.extracted.srt"
        assert kodi.files[extracted] == b"extracted"
        kodi.xbmc.executebuiltin.assert_called_once_with(
            f'RunScript(script.program.sub-ai-translator, "{extracted}")')
    else:
        assert not kodi.writes
        if selection == "external":
            kodi.xbmc.executebuiltin.assert_called_once_with(
                f'RunScript(script.program.sub-ai-translator, "{SUBTITLE}")')
        else:
            kodi.xbmc.executebuiltin.assert_not_called()


@pytest.mark.parametrize("result", ["success", "failure", "cancel", "declined", "publish_failure"])
def test_service_uses_local_staging_and_cleans_up(kodi, monkeypatch, result):
    service = importlib.import_module("service")
    monkeypatch.setattr(service, "xbmcgui", kodi.gui)
    monkeypatch.setattr(sys, "argv", ["service.py", SUBTITLE])
    cfg = {"lang": "PL", "price": object(), "parallel": 2, "provider": "Mock"}
    provider = object()
    monkeypatch.setattr(service.settings, "get", lambda: cfg)
    monkeypatch.setattr(service.settings, "get_provider", lambda cfg: provider)
    kodi.files[SUBTITLE] = b"original"
    destination = SHARE + "Film 日本語.pl.translated.srt"
    kodi.files[destination] = b"existing output"
    kodi.dialog.yesno.return_value = result != "declined"
    staged = []

    def estimate(path, lang, price):
        staged.append(Path(path))
        assert staged[0].name == "Film 日本語.SRT"
        assert staged[0].read_bytes() == b"original"
        assert (lang, price) == (cfg["lang"], cfg["price"])
        return {"tokens": 1, "usd": 0}

    def translate(path, lang, selected_provider, **kwargs):
        assert Path(path) == staged[0]
        assert selected_provider is provider
        if result == "failure":
            raise ValueError("translation failed")
        if result == "cancel":
            raise TranslationCancelled()
        output = staged[0].with_name("Film 日本語.pl.translated.srt")
        output.write_bytes(b"translated")
        return str(output)

    monkeypatch.setattr(service, "estimate_cost", estimate)
    translate_mock = Mock(side_effect=translate)
    monkeypatch.setattr(service, "translate_subtitles", translate_mock)
    if result == "publish_failure":
        rename = kodi.vfs.rename.side_effect
        kodi.vfs.rename.side_effect = lambda src, dst: (
            False if src.endswith(".tmp") else rename(src, dst))

    service.main()

    assert staged and not staged[0].parent.exists()
    assert translate_mock.call_count == (0 if result == "declined" else 1)
    assert kodi.files == {
        SUBTITLE: b"original",
        destination: b"translated" if result == "success" else b"existing output",
    }
    assert all(window.close.call_count == 1 for window in kodi.dialogs)
    expected_notification = {
        "success": "30004", "failure": "30006", "cancel": "30000",
        "declined": "30000", "publish_failure": "30006",
    }
    assert kodi.dialog.notification.call_args.args[0] == expected_notification[result]


def test_staging_checks_disk_space_before_reading(kodi, monkeypatch, tmp_path):
    kodi.files[SUBTITLE] = b"original"
    monkeypatch.setattr(kodi.smb.shutil, "disk_usage", lambda path: SimpleNamespace(free=7))

    with pytest.raises(OSError, match="Not enough local disk space"):
        kodi.smb.stage_subtitle(SUBTITLE, tmp_path)

    assert not kodi.reads
    assert not list(tmp_path.iterdir())
    kodi.dialogs[0].close.assert_called_once()


def test_cancelled_upload_removes_pending_file_and_keeps_existing(kodi, monkeypatch, tmp_path):
    output = tmp_path / "Film 日本語.pl.translated.srt"
    output.write_bytes(b"x" * (4 * 1024 * 1024 + 10))
    destination = SHARE + output.name
    kodi.files[destination] = b"existing output"
    progress = Mock()
    progress.iscanceled.side_effect = [False, True]
    monkeypatch.setattr(kodi.gui, "DialogProgress", lambda: progress)

    with pytest.raises(TranslationCancelled):
        kodi.smb.publish(output, SUBTITLE)

    assert kodi.writes == [4 * 1024 * 1024]
    assert kodi.files == {destination: b"existing output"}
    kodi.vfs.rename.assert_not_called()
    progress.create.assert_called_once_with("Subtitle AI Translator", "30014")
    progress.close.assert_called_once()


@pytest.mark.parametrize("download", ["cancel", "short_read"])
def test_context_cleans_up_an_interrupted_download(kodi, monkeypatch, tmp_path, download):
    context = importlib.import_module("context")
    monkeypatch.setattr(context, "xbmcgui", kodi.gui)
    monkeypatch.setattr(sys, "argv", ["context.py", MOVIE])
    original_workspace = context.TemporaryDirectory
    monkeypatch.setattr(context, "TemporaryDirectory", lambda: original_workspace(dir=tmp_path))
    kodi.files[MOVIE] = b"x" * (4 * 1024 * 1024 + 10)

    if download == "cancel":
        progress = Mock()
        progress.iscanceled.side_effect = [False, True]
        monkeypatch.setattr(kodi.gui, "DialogProgress", lambda: progress)
    else:
        original_read = kodi.vfs.File.readBytes
        monkeypatch.setattr(kodi.vfs.File, "readBytes", lambda file, count: (
            original_read(file, count) if not file.tell() else b""))

    context.main()

    assert kodi.reads == [(MOVIE, 4 * 1024 * 1024)]
    assert not list(tmp_path.iterdir())
    kodi.xbmc.executebuiltin.assert_not_called()
    if download == "short_read":
        assert kodi.dialog.notification.call_args.args[0:2] == ("30006", "30012")


def test_failed_rollback_keeps_the_remote_backup(kodi, tmp_path):
    output = tmp_path / "Film 日本語.pl.translated.srt"
    output.write_bytes(b"translated")
    destination = SHARE + output.name
    kodi.files[destination] = b"existing output"
    rename = kodi.vfs.rename.side_effect
    kodi.vfs.rename.side_effect = lambda src, dst: (
        False if dst == destination else rename(src, dst))

    with pytest.raises(OSError, match=r"original saved as \.subai-.*\.bak"):
        kodi.smb.publish(output, SUBTITLE)

    backup, = kodi.files
    assert backup.endswith(".bak")
    assert kodi.files[backup] == b"existing output"
