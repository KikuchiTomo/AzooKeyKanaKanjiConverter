@testable import KanaKanjiConverterModule
import SwiftUtils
import XCTest

/// 1つのファイルにまとめた辞書は、元の辞書と同じ語を返す
final class DictionaryPackTests: XCTestCase {
    private static let mock = Bundle.module.resourceURL!.standardizedFileURL.appendingPathComponent("DictionaryMock", isDirectory: true)
    private static let characters = [Character: UInt8](uniqueKeysWithValues: "\0アイウタ゛ABe\u{301}".enumerated().map { ($0.element, UInt8($0.offset)) })
    private var directory = URL(fileURLWithPath: "/")

    override func setUpWithError() throws {
        self.directory = FileManager.default.temporaryDirectory.appendingPathComponent("dictionary-pack-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: self.directory.appendingPathComponent("louds"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: self.directory.appendingPathComponent("cb"), withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: self.directory.appendingPathComponent("p"), withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        try FileManager.default.removeItem(at: self.directory)
    }

    /// 255個以上の語を持つ読み、語の無い途中のノード、読みと同じ表記、同じ文字のくり返しを含む小さな辞書
    private func writeDictionary() throws -> [DicdataElement] {
        let louds = self.directory.appendingPathComponent("louds", isDirectory: true)
        try String(Self.characters.sorted { $0.value < $1.value }.map(\.key)).write(to: louds.appendingPathComponent("charID.chid"), atomically: true, encoding: .utf8)
        var entries: [DicdataElement] = (0 ..< 300).map {
            DicdataElement(word: "語\($0)", ruby: "アイ", lcid: $0 % 7, rcid: $0 % 5, mid: 501, value: -PValue($0) / 8)
        }
        entries.append(DicdataElement(word: "アイウアイウ", ruby: "アイウアイウ", lcid: 1, rcid: 2, mid: 3, value: -4.5))
        for first in "アイウタ" {
            for second in "アイウタAB" {
                entries.append(DicdataElement(word: "\(first)と\(second)", ruby: "\(first)゛\(second)", lcid: 1285, rcid: 1318, mid: 0, value: -20))
                entries.append(DicdataElement(word: "", ruby: "\(first)゛\(second)", lcid: 0, rcid: 0, mid: 0, value: -60))
            }
        }
        try DictionaryBuilder.exportDictionary(entries: entries, to: louds, baseName: "", shardByFirstCharacter: true, char2UInt8: Self.characters, shardShift: DictionaryBuilder.shardShift)
        var connection = Data()
        for (key, value) in [(Int32(-1), Float(-9)), (3, -1.5)] {
            withUnsafeBytes(of: key) { connection.append(contentsOf: $0) }
            withUnsafeBytes(of: value) { connection.append(contentsOf: $0) }
        }
        try connection.write(to: self.directory.appendingPathComponent("cb/12.binary"))
        try "ウ,宇,1,2,3,-5.0\n".write(to: self.directory.appendingPathComponent("p/pc_1318.csv"), atomically: true, encoding: .utf8)
        return entries
    }

    func testEveryNodeMatchesSourceDictionary() throws {
        let entries = try self.writeDictionary()
        let data = try DictionaryPackBuilder.build(directory: self.directory)
        XCTAssertEqual(try DictionaryPackBuilder.build(directory: self.directory), data)
        let checked = try DictionaryPackBuilder.verify(data, matches: self.directory)
        XCTAssertEqual(checked.words, entries.count)
    }

    func testStoreReadsPackWithoutSourceFiles() throws {
        _ = try self.writeDictionary()
        let original = DicdataStore(dictionaryURL: self.directory)
        let packed = self.directory.appendingPathComponent("packed", isDirectory: true)
        try FileManager.default.createDirectory(at: packed, withIntermediateDirectories: true)
        try DictionaryPackBuilder.build(directory: self.directory).write(to: packed.appendingPathComponent(DictionaryPackBuilder.fileName))
        for limit in [0, 1000] {
            let store = DicdataStore(dictionaryURL: packed)
            store.maximumCachedWordCount = limit
            for key in ["ア", "アイ", "アイウアイ", "タ゛", "ウ゛A", "B"] {
                let expected = original.getPredictionLOUDSDicdata(key: key, state: original.prepareState(), includeExactMatch: true)
                let found = store.getPredictionLOUDSDicdata(key: key, state: store.prepareState(), includeExactMatch: true)
                XCTAssertEqual(found, expected, key)
                XCTAssertEqual(found.map { $0.value() }, expected.map { $0.value() }, key)
            }
            XCTAssertEqual(store.getCCValue(12, 3), -1.5)
            XCTAssertEqual(store.getCCValue(12, 4), -9)
            XCTAssertEqual(store.getCCValue(13, 4), original.getCCValue(13, 4))
            XCTAssertEqual(store.getZeroHintPredictionDicdata(lastRcid: 1318), original.getZeroHintPredictionDicdata(lastRcid: 1318))
            XCTAssertEqual(store.getZeroHintPredictionDicdata(lastRcid: 1318).map(\.word), ["宇"])
            XCTAssertTrue(store.getZeroHintPredictionDicdata(lastRcid: 5).isEmpty)
            XCTAssertEqual(store.character2charId("ア"), 1)
        }
    }

    /// 更新でファイルが置き換わったり消えたりしても、開いてある辞書は、まだ引いていない読みも含めて元のまま引ける
    func testOpenedPackSurvivesReplacement() throws {
        _ = try self.writeDictionary()
        let original = DicdataStore(dictionaryURL: self.directory)
        let packed = self.directory.appendingPathComponent("packed", isDirectory: true)
        try FileManager.default.createDirectory(at: packed, withIntermediateDirectories: true)
        let file = packed.appendingPathComponent(DictionaryPackBuilder.fileName)
        try DictionaryPackBuilder.build(directory: self.directory).write(to: file)
        let store = DicdataStore(dictionaryURL: packed)
        #if !os(Windows)
        // 配布物の道具と同じく、別のファイルを作って名前を付け替える
        try Data("x".utf8).write(to: file, options: .atomic)
        for key in ["アイ", "ウ゛", "タ゛B"] {
            let found = store.getPredictionLOUDSDicdata(key: key, state: store.prepareState(), includeExactMatch: true)
            XCTAssertFalse(found.isEmpty, key)
            XCTAssertEqual(found, original.getPredictionLOUDSDicdata(key: key, state: original.prepareState(), includeExactMatch: true), key)
        }
        XCTAssertEqual(store.getCCValue(12, 3), -1.5)
        XCTAssertEqual(store.getZeroHintPredictionDicdata(lastRcid: 1318).map(\.word), ["宇"])
        XCTAssertEqual(store.prepareState().learningMemoryManager.char2UInt8["ア"], 1)
        #endif
        XCTAssertNotNil(store)
    }

    /// 同じファイルは1度だけ開いて使い回す。使うものが無くなれば閉じ、置き換わったファイルは別の辞書として開く
    func testSameFileIsOpenedOnce() throws {
        _ = try self.writeDictionary()
        let packed = self.directory.appendingPathComponent("packed", isDirectory: true)
        try FileManager.default.createDirectory(at: packed, withIntermediateDirectories: true)
        let file = packed.appendingPathComponent(DictionaryPackBuilder.fileName)
        let data = try DictionaryPackBuilder.build(directory: self.directory)
        try data.write(to: file)
        XCTAssertNil(DictionaryPack.shared(directory: self.directory))
        var first = DictionaryPack.shared(directory: packed)
        XCTAssertNotNil(first)
        XCTAssertTrue(first === DictionaryPack.shared(directory: packed))
        weak var closed = first
        #if !os(Windows)
        var other = data
        other.append(0)
        try other.write(to: file, options: .atomic)
        let second = DictionaryPack.shared(directory: packed)
        XCTAssertNotNil(second)
        XCTAssertFalse(first === second)
        #endif
        first = nil
        XCTAssertNil(closed)
    }

    /// 意味のつながりの値は、同じ辞書を使う変換器のあいだで1度だけ読み、まとめていない辞書と同じ値を返す
    func testMeaningValuesAreReadOnce() throws {
        _ = try self.writeDictionary()
        let values = (0 ..< 502 * 502).map { Float($0 % 97) / -4 }
        let packed = self.directory.appendingPathComponent("packed", isDirectory: true)
        try FileManager.default.createDirectory(at: packed, withIntermediateDirectories: true)
        try DictionaryPackBuilder.build(directory: self.directory).write(to: packed.appendingPathComponent(DictionaryPackBuilder.fileName))
        for directory in [self.directory, packed] {
            try values.withUnsafeBytes { try Data($0).write(to: directory.appendingPathComponent("mm.binary")) }
        }
        let original = DicdataStore(dictionaryURL: self.directory)
        let first = DicdataStore(dictionaryURL: packed)
        let second = DicdataStore(dictionaryURL: packed)
        for (former, latter) in [(0, 0), (0, 501), (3, 7), (499, 498), (501, 501), (500, 1)] {
            let expected = former == 500 ? 0 : PValue(values[former * 502 + latter])
            for store in [original, first, second] { XCTAssertEqual(store.getMMValue(former, latter), expected) }
        }
        let pack = try XCTUnwrap(DictionaryPack.shared(directory: packed))
        XCTAssertNotNil(pack.meaningValues { XCTFail("読み直した"); return nil })
    }

    /// 読みは木からたどるので、木の文字と違う読みを書いた辞書はまとめられない。照合で見つけて止める
    /// (モックの辞書には「シャン=ゼリゼ」の「=」が、木では別の文字になっているノードがある)
    func testDictionaryWithReadingOutsideTreeIsRejected() throws {
        let data = try DictionaryPackBuilder.build(directory: Self.mock)
        XCTAssertThrowsError(try DictionaryPackBuilder.verify(data, matches: Self.mock)) { error in
            XCTAssertEqual(error as? DictionaryPackBuilder.BuildError, .mismatch(tree: "シ", node: 22432))
        }
    }

    /// 途中で切れたファイルや、印の違うファイルは開かない
    func testBrokenFileIsNotOpened() throws {
        _ = try self.writeDictionary()
        let data = try DictionaryPackBuilder.build(directory: self.directory)
        XCTAssertNotNil(DictionaryPack(data: data))
        for count in [0, 7, 15, 300, data.count / 2, data.count - 1] {
            XCTAssertNil(DictionaryPack(data: Data(data.prefix(count))), "\(count)")
        }
        var other = data
        other[0] ^= 1
        XCTAssertNil(DictionaryPack(data: other))
    }

    func testParentOfEveryNode() throws {
        _ = try self.writeDictionary()
        let louds = try XCTUnwrap(LOUDS.load("[30A2]", dictionaryURL: self.directory))
        let count = try Data(contentsOf: self.directory.appendingPathComponent("louds/[30A2].loudschars2")).count
        XCTAssertEqual(louds.parentNodeIndex(of: 1), 0)
        var found = 1
        for parent in 1 ..< count {
            for child in louds.childNodeIndices(from: parent) {
                XCTAssertEqual(louds.parentNodeIndex(of: child), parent)
                found += 1
            }
        }
        XCTAssertEqual(found, count - 1)
    }
}
