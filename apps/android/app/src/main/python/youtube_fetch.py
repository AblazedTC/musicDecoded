"""YouTube audio on the device (T-710), called from YouTubeAudioFetcher.kt through Chaquopy.

The phone's own IP avoids the datacenter bot check (PLAN.md R-8). YouTube only serves formats after its JS
challenges are solved, so yt-dlp runs them in QuickJS (qjs_path, bundled as libqjs.so). Same duration rule as the
worker (apps/worker/services/fetch.py).
"""
import os

import yt_dlp

MAX_DURATION_SEC = 600


class FetchError(Exception):
    """A failure whose message can be shown to the user."""


def fetch(video_id, out_dir, qjs_path):
    """Download the audio of video_id into out_dir. Returns the file path."""
    opts = {
        "format": "bestaudio[ext=m4a]/bestaudio",
        "noplaylist": True,
        "outtmpl": os.path.join(out_dir, "yt-" + video_id + ".%(ext)s"),
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "retries": 3,
        "js_runtimes": {"quickjs": {"path": qjs_path}},
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info("https://www.youtube.com/watch?v=" + video_id, download=False)
        if info.get("is_live"):
            raise FetchError("Live streams can't be analyzed")
        duration = info.get("duration")
        if duration and duration > MAX_DURATION_SEC:
            raise FetchError("This track is longer than %d minutes" % (MAX_DURATION_SEC // 60))
        info = ydl.process_ie_result(info, download=True)
        path = info["requested_downloads"][0]["filepath"]
    if not os.path.isfile(path):
        raise FetchError("Could not fetch the audio from YouTube.")
    return path
