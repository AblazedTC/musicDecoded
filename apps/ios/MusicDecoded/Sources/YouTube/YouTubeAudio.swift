import Foundation
import YouTubeKit

/// Downloads a YouTube video's audio into a folder and returns the file (T-710). The
/// `TranscriptionService` takes it as a closure so tests can fake it.
typealias YouTubeAudioFetch = @Sendable (_ videoId: String, _ directory: URL) async throws -> URL

/// YouTube audio fetched on this device, so YouTube sees the user's IP instead of our datacenter's
/// (PLAN.md R-8). The Android twin runs yt-dlp; iOS can't, so YouTubeKit extracts the streams.
enum YouTubeAudio {
    static let fetch: YouTubeAudioFetch = { videoId, directory in
        // Local only: YouTubeKit's `.remote` fallback sends the requests through its author's server.
        let audio = try await YouTube(videoID: videoId, methods: [.local]).streams.filterAudioOnly()
        // m4a first: AVFoundation and the worker both read it.
        guard let stream = audio.filter({ $0.fileExtension == .m4a }).highestAudioBitrateStream()
            ?? audio.highestAudioBitrateStream()
        else { throw URLError(.resourceUnavailable) }
        try await stream.waitUntilAvailable()

        let (download, response) = try await URLSession.shared.download(from: stream.url)
        guard (response as? HTTPURLResponse)?.statusCode == 200 else {
            try? FileManager.default.removeItem(at: download)
            throw URLError(.badServerResponse)
        }
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let file = directory.appending(path: "yt-\(videoId).\(stream.fileExtension.rawValue)", directoryHint: .notDirectory)
        try? FileManager.default.removeItem(at: file)
        try FileManager.default.moveItem(at: download, to: file)
        return file
    }
}
