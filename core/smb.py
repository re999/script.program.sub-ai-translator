"""Stage Kodi SMB inputs locally and publish completed subtitle files."""
import os
import shutil
from contextlib import contextmanager
from uuid import uuid4

import xbmc
import xbmcaddon
import xbmcgui
import xbmcvfs

from core.retry import TranslationCancelled

CHUNK_SIZE = 4 * 1024 * 1024


def is_smb(path):
    return bool(path) and path[:6].lower() == "smb://"


def _split_path(path):
    # Keep Kodi URL options and credentials on sibling URLs.
    location, separator, options = path.partition("|")
    directory, name = location.rsplit("/", 1)
    return directory + "/", name, separator + options


def filename(path):
    name = _split_path(path)[1]
    if (
        name in ("", ".", "..")
        or os.path.splitdrive(name)[0]
        or any(char in name for char in ("/", "\\", "\0"))
    ):
        raise ValueError("Invalid SMB filename")
    return name


def _sibling(path, name):
    directory, _, options = _split_path(path)
    return directory + name + options


@contextmanager
def _transfer_progress(message_id):
    message = xbmcaddon.Addon().getLocalizedString(message_id)
    monitor = xbmc.Monitor()
    progress = xbmcgui.DialogProgress()
    progress.create("Subtitle AI Translator", message)

    def update(transferred=0, size=1):
        if monitor.abortRequested() or progress.iscanceled():
            raise TranslationCancelled()
        progress.update(int(100 * transferred / size) if size else 100, message)

    try:
        yield update
    finally:
        progress.close()


def _stage_file(source, workspace, update):
    name = filename(source)
    target = os.path.join(workspace, name)
    update()
    with xbmcvfs.File(source) as remote:
        if remote.tell() < 0:
            raise OSError(f"Could not open SMB file: {name}")
        size = remote.size()
        if size < 0:
            raise OSError(f"Could not determine SMB file size: {name}")
        if shutil.disk_usage(workspace).free < size:
            raise OSError(f"Not enough local disk space to stage {name}")
        transferred = 0
        with open(target, "xb") as local:
            while transferred < size:
                chunk = remote.readBytes(min(CHUNK_SIZE, size - transferred))
                if not chunk:
                    raise OSError(f"Incomplete SMB read: {name}")
                local.write(chunk)
                transferred += len(chunk)
                update(transferred, size)
        if not size:
            update(transferred, size)
    return target


def stage_subtitle(source, workspace):
    with _transfer_progress(30013) as update:
        return _stage_file(source, workspace, update)


def stage_video(source, workspace):
    with _transfer_progress(30013) as update:
        video = _stage_file(source, workspace, update)
        _, files = xbmcvfs.listdir(_sibling(source, ""))
        subtitles = {}
        for entry in files:
            # Kodi supplies SMB basenames in its own VFS path format.
            remote = _sibling(source, entry)
            if filename(remote).lower().endswith(".srt"):
                subtitles[_stage_file(remote, workspace, update)] = remote
        return video, subtitles


def publish(local_path, source):
    name = os.path.basename(local_path)
    destination = _sibling(source, name)
    transfer_id = uuid4().hex
    pending = _sibling(source, f".subai-{transfer_id}.tmp")
    backup = _sibling(source, f".subai-{transfer_id}.bak")
    size = os.path.getsize(local_path)

    try:
        with _transfer_progress(30014) as update:
            update()
            with open(local_path, "rb") as local, xbmcvfs.File(pending, "w") as remote:
                transferred = 0
                for chunk in iter(lambda: local.read(CHUNK_SIZE), b""):
                    if not remote.write(bytearray(chunk)):
                        raise OSError(f"Could not write SMB subtitle: {name}")
                    transferred += len(chunk)
                    update(transferred, size)
            if not xbmcvfs.exists(pending) or xbmcvfs.Stat(pending).st_size() != size:
                raise OSError(f"Incomplete SMB upload: {name}")
            update(size, size)

            # Some SMB backends delete an existing target before retrying a rename.
            backed_up = xbmcvfs.exists(destination)
            if backed_up and not xbmcvfs.rename(destination, backup):
                raise OSError(f"Could not back up SMB subtitle: {name}")
            try:
                if xbmcvfs.exists(destination):
                    raise OSError(f"SMB destination changed during publication: {name}")
                if not xbmcvfs.rename(pending, destination):
                    raise OSError(f"Could not publish SMB subtitle: {name}")
            except Exception:
                if backed_up and (
                    xbmcvfs.exists(destination) or not xbmcvfs.rename(backup, destination)
                ):
                    raise OSError(f"Could not restore {name}; original saved as .subai-{transfer_id}.bak")
                raise
            if backed_up:
                xbmcvfs.delete(backup)
    finally:
        if xbmcvfs.exists(pending):
            xbmcvfs.delete(pending)
    return destination
