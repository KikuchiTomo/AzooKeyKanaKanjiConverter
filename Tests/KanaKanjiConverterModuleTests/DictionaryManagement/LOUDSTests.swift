//
//  LOUDSTests.swift
//  KanaKanjiConverterModuleTests
//
//  Created by ensan on 2023/02/02.
//  Copyright © 2023 ensan. All rights reserved.
//

@testable import KanaKanjiConverterModule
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
        let directory = Self.resourceURL.appendingPathComponent("louds", isDirectory: true)
        let ids = try [UInt8](Data(contentsOf: directory.appendingPathComponent("シ.loudschars2", isDirectory: false)))
        let words = try Data(contentsOf: directory.appendingPathComponent("シ.louds", isDirectory: false)).toArray(of: UInt64.self)
        let loaded = LOUDS(bytes: words.map { UInt64(littleEndian: $0) }, nodeIndex2ID: ids)
        let mapped = try XCTUnwrap(LOUDS.load("シ", dictionaryURL: Self.resourceURL))
        for parent in 1 ..< ids.count {
            let children = loaded.childNodeIndices(from: parent)
            XCTAssertEqual(mapped.childNodeIndices(from: parent), children)
            XCTAssertLessThanOrEqual(children.upperBound, ids.count)
            for char in Set(ids[children] + [0, .max]) {
                let expected = children.first { ids[$0] == char }
                XCTAssertEqual(loaded.searchCharNodeIndex(from: parent, char: char), expected)
                XCTAssertEqual(mapped.searchCharNodeIndex(from: parent, char: char), expected)
            }
        }
    }
}
