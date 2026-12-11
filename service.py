import xbmc
import xbmcaddon
import xbmcgui
import os
import sys
from tempfile import TemporaryDirectory

addon_dir = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(addon_dir, "core"))
sys.path.insert(0, os.path.join(addon_dir, "api"))

from core.translation import translate_subtitles
from core.retry import TranslationCancelled
from core.estimation import estimate_cost
from core import settings, smb


def main():
    addon = xbmcaddon.Addon("script.program.sub-ai-translator")
    _ = addon.getLocalizedString
    cfg = settings.get()
    provider = settings.get_provider(cfg)

    if len(sys.argv) > 1 and (smb.is_smb(sys.argv[1]) or os.path.isfile(sys.argv[1])):
        srt_path = sys.argv[1]
    else:
        srt_path = xbmcgui.Dialog().browse(1, _(30000), "files", ".srt")
        if not srt_path:
            xbmcgui.Dialog().notification(_(30000), _(30001), xbmcgui.NOTIFICATION_INFO, 3000)
            return

    if not smb.is_smb(srt_path):
        translate(srt_path, cfg, provider, _)
        return

    try:
        with TemporaryDirectory() as workspace:
            local_path = smb.stage_subtitle(srt_path, workspace)
            translate(local_path, cfg, provider, _, smb_source=srt_path)
    except TranslationCancelled:
        xbmcgui.Dialog().notification(_(30000), _(30001), xbmcgui.NOTIFICATION_INFO, 3000)
    except Exception as error:
        notify_failure(_, error)


def translate(srt_path, cfg, provider, _, smb_source=None):
    est = estimate_cost(srt_path, cfg["lang"], cfg["price"])

    if not xbmcgui.Dialog().yesno(
        _(30002),
        _(30003).format(tokens=est["tokens"], usd=est["usd"]) + f" ({cfg['provider']})"
    ):
        xbmcgui.Dialog().notification(_(30000), _(30001), xbmcgui.NOTIFICATION_INFO, 3000)
        return

    progress = xbmcgui.DialogProgress()
    progress.create(f"{_(30000)} ({cfg['provider']})", "…")

    def report_progress(idx, total):
        percent = int(100 * idx / total)
        progress.update(percent, f"{_(30000)}: {percent}%")

    def check_cancelled():
        return progress.iscanceled()

    def log(message):
        xbmc.log(f"[Sub-AI Translator] {message}", level=xbmc.LOGINFO)

    try:
        try:
            out_path = translate_subtitles(
                srt_path,
                cfg["lang"],
                provider,
                report_progress=report_progress,
                check_cancelled=check_cancelled,
                parallel=cfg["parallel"],
                log=log
            )
        finally:
            progress.close()
        if smb_source:
            smb.publish(out_path, smb_source)
        xbmcgui.Dialog().notification(
            _(30004),
            _(30005).format(filename=os.path.basename(out_path)),
            xbmcgui.NOTIFICATION_INFO,
            5000
        )
    except TranslationCancelled:
        xbmcgui.Dialog().notification(_(30000), _(30001), xbmcgui.NOTIFICATION_INFO, 3000)
    except Exception as error:
        notify_failure(_, error)


def notify_failure(_, error):
    import traceback
    xbmc.log(f"[Sub-AI Translator] Exception: {error}", level=xbmc.LOGERROR)
    xbmc.log(traceback.format_exc(), level=xbmc.LOGERROR)
    xbmcgui.Dialog().notification(_(30006), str(error), xbmcgui.NOTIFICATION_ERROR, 5000)


if __name__ == "__main__":
    main()
