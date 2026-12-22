@testable import KanaKanjiConverterModule
import XCTest

/// 使っている変換器の辞書を入れ替えると、初めからその辞書で作った変換器と同じ結果になる
final class DictionaryReplacementTests: XCTestCase {
    private var root = URL(fileURLWithPath: "/")

    override func setUpWithError() throws {
        self.root = FileManager.default.temporaryDirectory.appendingPathComponent("dictionary-replacement-\(UUID().uuidString)", isDirectory: true)
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: self.root)
    }

    private func dictionary(_ name: String, characters: String = "\0アイウエオカシ", words: [(String, String)]) throws -> URL {
        let directory = self.root.appendingPathComponent(name, isDirectory: true)
        let louds = directory.appendingPathComponent("louds", isDirectory: true)
        try FileManager.default.createDirectory(at: louds, withIntermediateDirectories: true)
        let file = louds.appendingPathComponent("charID.chid")
        try characters.write(to: file, atomically: true, encoding: .utf8)
        try DictionaryBuilder.exportDictionary(
            entries: words.map { DicdataElement(word: $0.1, ruby: $0.0, lcid: 1285, rcid: 1285, mid: 501, value: -5) },
            to: louds, baseName: "", shardByFirstCharacter: true, charIDFileURL: file
        )
        return directory
    }

    private func candidates(_ converter: KanaKanjiConverter, _ reading: String) -> [String] {
        var text = ComposingText()
        text.insertAtCursorPosition(reading, inputStyle: .direct)
        let options = ConvertRequestOptions(
            requireJapanesePrediction: .disabled, requireEnglishPrediction: .disabled, keyboardLanguage: .ja_JP, learningType: .nothing,
            memoryDirectoryURL: self.root, sharedContainerURL: self.root, textReplacer: .empty, specialCandidateProviders: nil, metadata: nil
        )
        return converter.requestCandidates(text, options: options).mainResults.map(\.text)
    }

    func testReplacedDictionaryIsUsedInOpenSessions() throws {
        let first = try self.dictionary("first", words: [("アイ", "藍")])
        let second = try self.dictionary("second", words: [("アイ", "愛"), ("アイカ", "哀歌")])
        let converter = KanaKanjiConverter(dictionaryURL: first)
        let session = converter.createSession()
        // 入れ替える前に途中まで打っておく(前の辞書で作った状態が残っていないことを確かめる)
        XCTAssertTrue(try converter.withSession(session) { self.candidates(converter, "あい") }.contains("藍"))
        XCTAssertTrue(converter.replaceDictionary(with: DicdataStore(dictionaryURL: second)))
        let fresh = KanaKanjiConverter(dictionaryURL: second)
        for reading in ["あいか", "あい"] {
            let found = try converter.withSession(session) { self.candidates(converter, reading) }
            let expected = self.candidates(fresh, reading)
            XCTAssertEqual(found, expected, reading)
            fresh.stopComposition()
            try converter.withSession(session) { converter.stopComposition() }
        }
        XCTAssertTrue(self.candidates(converter, "あいか").contains("哀歌"))
        XCTAssertFalse(self.candidates(converter, "あい").contains("藍"))
    }

    /// 学習のファイルは文字の番号で書いてあるので、番号の違う辞書には入れ替えない
    func testDictionaryWithOtherCharacterIDsIsRefused() throws {
        let first = try self.dictionary("first", words: [("アイ", "藍")])
        let second = try self.dictionary("second", characters: "\0イアウエオカシ", words: [("アイ", "愛")])
        let converter = KanaKanjiConverter(dictionaryURL: first)
        XCTAssertFalse(converter.replaceDictionary(with: DicdataStore(dictionaryURL: second)))
        XCTAssertTrue(self.candidates(converter, "あい").contains("藍"))
    }

    /// 辞書を入れ替えても、値の低い長い固有名詞の条件はそのまま使う
    func testLongProperNounRuleIsKept() throws {
        let first = try self.dictionary("first", words: [("アイ", "藍")])
        let second = try self.dictionary("second", words: [("アイ", "愛")])
        let converter = KanaKanjiConverter(dictionaryURL: first)
        let rule = LongProperNounRule(minimumRubyCount: 5, minimumValue: -20)
        converter.longProperNounRule = rule
        XCTAssertTrue(converter.replaceDictionary(with: DicdataStore(dictionaryURL: second)))
        XCTAssertEqual(converter.longProperNounRule, rule)
    }
}
