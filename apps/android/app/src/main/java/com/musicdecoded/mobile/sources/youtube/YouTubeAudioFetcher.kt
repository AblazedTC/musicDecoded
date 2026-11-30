package com.musicdecoded.mobile.sources.youtube

import android.content.Context
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File

/** Downloads a YouTube video's audio on this device (T-710). An interface so tests can fake it. */
fun interface YouTubeAudioFetcher {
    /** Writes the audio into [dir] and returns the file. Throws on any failure. */
    suspend fun fetch(videoId: String, dir: File): File
}

/** yt-dlp through Chaquopy (`src/main/python/youtube_fetch.py`), with the bundled QuickJS (`libqjs.so`). */
class YtDlpAudioFetcher(private val context: Context) : YouTubeAudioFetcher {
    override suspend fun fetch(videoId: String, dir: File): File = withContext(Dispatchers.IO) {
        if (!Python.isStarted()) Python.start(AndroidPlatform(context.applicationContext))
        dir.mkdirs()
        val qjs = File(context.applicationInfo.nativeLibraryDir, "libqjs.so").absolutePath
        val path = Python.getInstance().getModule("youtube_fetch").callAttr("fetch", videoId, dir.absolutePath, qjs)
        File(path.toString())
    }
}
