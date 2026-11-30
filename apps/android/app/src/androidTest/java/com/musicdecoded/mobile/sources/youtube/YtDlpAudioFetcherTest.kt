package com.musicdecoded.mobile.sources.youtube

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * Real yt-dlp on the device (T-710). Needs network, so it isn't part of CI: run it on an emulator or
 * phone with `./gradlew connectedDebugAndroidTest` when bumping yt-dlp.
 */
@RunWith(AndroidJUnit4::class)
class YtDlpAudioFetcherTest {
    @Test fun fetchesAudioFromYouTube(): Unit = runBlocking {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val dir = File(context.cacheDir, "yt-test").apply { deleteRecursively() }
        // "Me at the zoo": 19 seconds, the first YouTube video, unlikely to disappear.
        val file = YtDlpAudioFetcher(context).fetch("jNQXAC9IVRw", dir)
        assertTrue("${file.name} is ${file.length()} bytes", file.isFile && file.length() > 50_000)
        dir.deleteRecursively()
    }
}
