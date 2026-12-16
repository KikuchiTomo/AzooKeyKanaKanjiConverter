import Foundation
@testable import KanaKanjiConverterModule
@testable import KanaKanjiConverterModuleWithDefaultDictionary
import XCTest

/// `experimentalBestWholeConversion` は，ふつうの変換の 1 番目の候補と，点と語の並びが 1 ビットも違わない
final class BestWholeConversionTests: XCTestCase {
    private func options(learningType: LearningType = .nothing) -> ConvertRequestOptions {
        ConvertRequestOptions(
            N_best: 1,
            requireJapanesePrediction: .disabled,
            requireEnglishPrediction: .disabled,
            keyboardLanguage: .ja_JP,
            learningType: learningType,
            memoryDirectoryURL: URL(fileURLWithPath: ""),
            sharedContainerURL: URL(fileURLWithPath: ""),
            textReplacer: .empty,
            specialCandidateProviders: [],
            typoCorrectionMode: .disabled,
            metadata: nil
        )
    }

    private func firstWholeCandidate(of reading: String, converter: KanaKanjiConverter, options: ConvertRequestOptions) -> Candidate? {
        var composing = ComposingText()
        composing.insertAtCursorPosition(reading, inputStyle: .direct)
        defer { converter.stopComposition() }
        return converter.requestCandidates(composing, options: options).mainResults.first { $0.rubyCount == reading.count }
    }

    private static let sentences = [
        "きょうはいいてんきですね", "あしたのかいぎはさんじからです", "しゃしんをとりにいく", "かれはせんせいになった",
        "ふんいきがいい", "みずらいもじ", "ふいんきがいい", "とうりにでる", "がくせいはべんきょうする", "らーめんをたべる",
        "いちまんさんぜんえん", "2026ねん12がつ", "A-1のせき", "えーっと、そうですね。", "んー", "ゔぁいおりん", "kのつぎ", "「はい」",
        "すもももももももものうち", "にわにはにわにわとりがいる", "とうきょうとちよだくちよだいちのいち"
    ]

    /// 打ち間違いの候補と同じに，文の一部の読みと，1 文字を変えた読みをたくさん比べる
    func testMatchesTheFirstCandidateExactly() {
        let reference = KanaKanjiConverter.withDefaultDictionary()
        let converter = KanaKanjiConverter.withDefaultDictionary()
        converter.maximumCachedDictionaryWordCount = 2_000
        var readings: [String] = Self.sentences
        for sentence in Self.sentences {
            let characters = Array(sentence)
            for start in characters.indices {
                let slice = Array(characters[start ..< min(characters.count, start + 7)])
                readings.append(String(slice))
                for replacement in ["か", "ん", "っ"] where slice.count > 2 {
                    readings.append(String(slice[..<2]) + replacement + String(slice[3...]))
                    readings.append(String(slice[..<2]) + String(slice[3...]))
                }
            }
        }
        var direct = 0
        for reading in readings {
            let expected = self.firstWholeCandidate(of: reading, converter: reference, options: self.options())
            guard let best = converter.experimentalBestWholeConversion(of: reading, options: self.options()) else {
                continue
            }
            XCTAssertEqual(best.value.bitPattern, expected?.value.bitPattern, reading)
            if let data = best.data {
                direct += 1
                XCTAssertEqual(data, expected?.data, reading)
            }
        }
        // ほとんどの読みは，この方法だけで求められる
        XCTAssertGreaterThan(direct, readings.count * 9 / 10)
    }

    func testFollowsTheDynamicUserDictionary() {
        let reference = KanaKanjiConverter.withDefaultDictionary()
        let converter = KanaKanjiConverter.withDefaultDictionary()
        converter.maximumCachedDictionaryWordCount = 2_000
        let reading = "はじめいめをつかう"
        let before = converter.experimentalBestWholeConversion(of: reading, options: self.options())
        let word = DicdataElement(word: "Hajime IME", ruby: "ハジメイメ", cid: CIDData.固有名詞.cid, mid: MIDData.一般.mid, value: -5)
        for target in [reference, converter] {
            target.importDynamicUserDictionary([word])
        }
        let after = converter.experimentalBestWholeConversion(of: reading, options: self.options())
        let expected = self.firstWholeCandidate(of: reading, converter: reference, options: self.options())
        XCTAssertNotEqual(before?.value, after?.value)
        XCTAssertEqual(after?.value.bitPattern, expected?.value.bitPattern)
        XCTAssertEqual(after?.data?.map(\.word).first, "Hajime IME")
    }

    func testReturnsNilForSettingsItDoesNotHandle() {
        let converter = KanaKanjiConverter.withDefaultDictionary()
        var options = self.options()
        options.candidateRescorer = { $0.map { _ in 0 } }
        XCTAssertNil(converter.experimentalBestWholeConversion(of: "きょう", options: options))
        XCTAssertNil(converter.experimentalBestWholeConversion(of: "", options: self.options()))
    }
}
