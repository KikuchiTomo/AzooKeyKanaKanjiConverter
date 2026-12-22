//
//  LOUDSTests.swift
//  KanaKanjiConverterModuleTests
//
//  Created by ensan on 2023/02/02.
//  Copyright © 2023 ensan. All rights reserved.
//

@testable import KanaKanjiConverterModule
import SwiftUtils
import XCTest

final class LOUDSTests: XCTestCase {
    static let resourceURL = Bundle.module.resourceURL!.standardizedFileURL.appendingPathComponent("DictionaryMock", isDirectory: true)
    func requestOptions() -> ConvertRequestOptions {
        .default
    }

    func loadCharIDs() -> [Character: UInt8] {
        do {
            let string = try String(contentsOf: Self.resourceURL.appendingPathComponent("louds/charID.chid", isDirectory: false), encoding: String.Encoding.utf8)
            return [Character: UInt8](uniqueKeysWithValues: string.enumerated().map {($0.element, UInt8($0.offset))})
        } catch {
            print("ファイルが見つかりませんでした")
            return [:]
        }
    }

    func testSearchNodeIndex() throws {
        // データリソースの場所を指定する
        print("Options: ", requestOptions())
        let louds = LOUDS.load("シ", dictionaryURL: Self.resourceURL)
        XCTAssertNotNil(louds)
        guard let louds else { return }
        let charIDs = loadCharIDs()
        let key = "シカイ"
        let chars = key.map {charIDs[$0, default: .max]}
        let index = louds.searchNodeIndex(chars: chars)
        XCTAssertNotNil(index)
        guard let index else { return }

        let shard = index / DictionaryBuilder.entriesPerShard
        let local = index % DictionaryBuilder.entriesPerShard
        let dicdata: [DicdataElement] = LOUDS.getDataForLoudstxt3("シ" + "\(shard)", indices: [local], dictionaryURL: Self.resourceURL)
        XCTAssertTrue(dicdata.contains {$0.word == "司会"})
        XCTAssertTrue(dicdata.contains {$0.word == "視界"})
        XCTAssertTrue(dicdata.contains {$0.word == "死界"})
    }

    /// 本体の辞書は、ファイルのまま引いても、中身を読み込んで引いても、すべてのノードと文字で同じ結果になる
    func testMappedFileMatchesLoadedBytes() throws {
        try assertMappedFileMatchesLoadedBytes("シ", dictionaryURL: Self.resourceURL)
    }

    /// 環境変数`LOUDS_TEST_DICTIONARY`に辞書のディレクトリを渡すと、その辞書のすべてのファイルで確かめる
    func testMappedFilesOfGivenDictionaryMatchLoadedBytes() throws {
        guard let path = ProcessInfo.processInfo.environment["LOUDS_TEST_DICTIONARY"] else {
            throw XCTSkip("LOUDS_TEST_DICTIONARY is not set")
        }
        let dictionaryURL = URL(fileURLWithPath: path, isDirectory: true)
        let names = try FileManager.default.contentsOfDirectory(atPath: dictionaryURL.appendingPathComponent("louds").path)
            .filter { $0.hasSuffix(".louds") && !$0.hasPrefix("._") }.sorted()
        XCTAssertFalse(names.isEmpty)
        var nodeCount = 0
        for name in names {
            nodeCount += try assertMappedFileMatchesLoadedBytes(String(name.dropLast(".louds".count)), dictionaryURL: dictionaryURL)
        }
        print("checked \(names.count) files, \(nodeCount) nodes")
    }

    /// - Returns: 確かめたノードの数
    @discardableResult
    private func assertMappedFileMatchesLoadedBytes(_ identifier: String, dictionaryURL: URL) throws -> Int {
        let directory = dictionaryURL.appendingPathComponent("louds", isDirectory: true)
        let ids = try [UInt8](Data(contentsOf: directory.appendingPathComponent("\(identifier).loudschars2", isDirectory: false)))
        let words = try Data(contentsOf: directory.appendingPathComponent("\(identifier).louds", isDirectory: false)).toArray(of: UInt64.self)
        let loaded = LOUDS(bytes: words.map { UInt64(littleEndian: $0) }, nodeIndex2ID: ids)
        let mapped = try XCTUnwrap(LOUDS.load(identifier, dictionaryURL: dictionaryURL))
        // 木の形のファイルから、0で終わる1の並びを数えて、ノードごとの子の範囲を別に求める
        var children: [Range<Int>] = []
        var next = 0
        var start = 0
        for word in words {
            let bits = UInt64(littleEndian: word)
            for offset in 0 ..< 64 {
                if bits & (1 << (63 - UInt64(offset))) != 0 {
                    next += 1
                } else {
                    children.append(start + 1 ..< next + 1)
                    start = next
                }
            }
        }
        // children[0]は根の親。children[k]は番号がkのノードの子
        var mismatches = 0
        for parent in 1 ..< ids.count {
            guard parent < children.count, children[parent].upperBound <= ids.count else {
                mismatches += 1
                continue
            }
            let range = children[parent]
            if mapped.childNodeIndices(from: parent) != range || loaded.childNodeIndices(from: parent) != range {
                mismatches += 1
            }
            for char in Set(ids[range] + [0, .max]) {
                let expected = range.first { ids[$0] == char }
                if loaded.searchCharNodeIndex(from: parent, char: char) != expected || mapped.searchCharNodeIndex(from: parent, char: char) != expected {
                    mismatches += 1
                }
            }
        }
        XCTAssertEqual(mismatches, 0, identifier)
        return ids.count - 1
    }
}
