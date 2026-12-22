public import Foundation
import SwiftUtils

/// 辞書のディレクトリ(`louds/`・`cb/`・`p/`)から、`DictionaryPack`のファイルを作る
public enum DictionaryPackBuilder {
    public enum BuildError: Error, Equatable {
        case notDictionary
        /// 大きさや種類の数が、ファイルの形で書ける範囲を越えた
        case tooLarge
        case malformedEntry(file: String, node: Int)
        /// 書いたものを引いた結果が、元の辞書と違う
        case mismatch(tree: String, node: Int)
        case numberedFileMismatch(Int)
    }

    public static var fileName: String { DictionaryPack.fileName }
    private static let connectionCount = 1319

    private struct Row {
        var classID: UInt64
        var value: UInt32
    }

    private struct Entry {
        var rows: [Row]
        /// 読みの後ろの、タブで区切った表記
        var words: ArraySlice<UInt8>
    }

    /// 同じ辞書からは同じ中身になる
    public static func build(directory: URL) throws -> Data {
        let louds = directory.appendingPathComponent("louds", isDirectory: true)
        let characterList = try Data(contentsOf: louds.appendingPathComponent("charID.chid", isDirectory: false))
        let names = try treeNames(in: louds)
        guard !names.isEmpty else { throw BuildError.notDictionary }
        // 品詞の組と値の種類。番号は小さい順に付ける
        var classSet: Set<UInt64> = []
        var valueSet: Set<UInt32> = []
        for name in names {
            try forEachEntry(name, in: louds) { _, entry in
                for row in entry?.rows ?? [] {
                    classSet.insert(row.classID)
                    valueSet.insert(row.value)
                }
            }
        }
        let classes = classSet.sorted()
        let values = valueSet.sorted { (Float32(bitPattern: $0), $0) < (Float32(bitPattern: $1), $1) }
        guard classes.count <= 1 << 16, values.count <= 1 << 17 else { throw BuildError.tooLarge }
        let classIndex = Dictionary(uniqueKeysWithValues: classes.enumerated().map { ($0.element, $0.offset) })
        let valueIndex = Dictionary(uniqueKeysWithValues: values.enumerated().map { ($0.element, $0.offset) })

        var bodies: [DictionaryPack.Section: Data] = Dictionary(uniqueKeysWithValues: DictionaryPack.Section.allCases.map { ($0, Data()) })
        bodies[.characters] = characterList
        bodies[.treeNames] = Data(names.joined(separator: "\n").utf8)
        var trees = Data(), loudsBody = Data(), nodeCharacters = Data(), blockOffsets = Data(), longCounts = Data(), blocks = Data()
        var filled: [Bool] = []
        var filledCount = 0
        var block = Block()
        var nodeBase = 0
        for name in names {
            let bits = try Data(contentsOf: louds.appendingPathComponent("\(name).louds", isDirectory: false))
            let ids = try Data(contentsOf: louds.appendingPathComponent("\(name).loudschars2", isDirectory: false))
            for number in [nodeBase, ids.count, loudsBody.count, bits.count] { trees.append(number: UInt32(number)) }
            loudsBody.append(bits)
            nodeCharacters.append(ids)
            filled.append(contentsOf: repeatElement(false, count: ids.count))
            try forEachEntry(name, in: louds) { node, entry in
                guard let entry else { return }
                guard node < ids.count, entry.rows.count <= Int(UInt16.max) else { throw BuildError.malformedEntry(file: name, node: node) }
                filled[nodeBase + node] = true
                if entry.rows.count >= DictionaryPack.longCount {
                    longCounts.append(number: UInt32(filledCount))
                    longCounts.append(number: UInt32(entry.rows.count))
                }
                filledCount += 1
                for item in entry.rows {
                    guard let classID = classIndex[item.classID], let value = valueIndex[item.value] else { throw BuildError.notDictionary }
                    block.append(classID: classID, value: value)
                }
                block.counts.append(UInt8(min(entry.rows.count, DictionaryPack.longCount)))
                block.text.append(contentsOf: entry.words)
                block.text.append(UInt8(ascii: "\t"))
                if block.counts.count == DictionaryPack.blockSize { block.write(to: &blocks, offsets: &blockOffsets) }
            }
            nodeBase += ids.count
        }
        if !block.counts.isEmpty { block.write(to: &blocks, offsets: &blockOffsets) }
        guard nodeBase <= Int(UInt32.max), blocks.count <= Int(UInt32.max) else { throw BuildError.tooLarge }
        bodies[.filledCount]!.append(number: UInt64(filledCount))
        bodies[.presence] = presence(filled)
        bodies[.blockOffsets] = blockOffsets
        bodies[.blocks] = blocks
        bodies[.trees] = trees
        bodies[.louds] = loudsBody
        bodies[.nodeCharacters] = nodeCharacters
        bodies[.longCounts] = longCounts
        for item in classes { for shift in [0, 16, 32] { bodies[.classTable]!.append(number: UInt16(truncatingIfNeeded: item >> UInt64(shift))) } }
        for item in values { bodies[.valueTable]!.append(number: item) }
        (bodies[.connections], bodies[.connectionOffsets]) = try joined { connectionURL(directory, $0) }
        (bodies[.followers], bodies[.followerOffsets]) = try joined { followersURL(directory, $0) }
        return try assembled(bodies)
    }

    /// 語のあるノード`blockSize`個分のかたまり
    private struct Block {
        var counts: [UInt8] = []
        var text: [UInt8] = []
        private var classes = Data(), values = Data()
        private var highBits: [UInt8] = []
        private var rowCount = 0

        mutating func append(classID: Int, value: Int) {
            self.classes.append(number: UInt16(classID))
            self.values.append(number: UInt16(value & 0xffff))
            if self.rowCount & 7 == 0 { self.highBits.append(0) }
            self.highBits[self.rowCount >> 3] |= UInt8(value >> 16) << UInt8(self.rowCount & 7)
            self.rowCount += 1
        }

        /// 書いて空に戻す
        mutating func write(to blocks: inout Data, offsets: inout Data) {
            offsets.append(number: UInt32(truncatingIfNeeded: blocks.count))
            blocks.append(contentsOf: self.counts)
            blocks.append(self.classes)
            blocks.append(self.values)
            blocks.append(contentsOf: self.highBits)
            blocks.append(contentsOf: self.text)
            self = Block()
        }
    }

    private static func presence(_ filled: [Bool]) -> Data {
        var result = Data()
        var count = 0
        for start in stride(from: 0, to: filled.count, by: DictionaryPack.nodesPerPresence) {
            result.append(number: UInt64(count))
            for unit in stride(from: start, to: start + DictionaryPack.nodesPerPresence, by: 64) {
                var bits: UInt64 = 0
                for node in unit ..< max(unit, min(unit + 64, filled.count)) where filled[node] { bits |= 1 << UInt64(node - unit) }
                result.append(number: bits)
                count += bits.nonzeroBitCount
            }
        }
        return result
    }

    /// 書いたものを引いた結果を、元の辞書のすべてのノードと、`cb/`・`p/`のすべてのファイルで比べる
    /// - Returns: 比べたノードと語の数
    @discardableResult
    public static func verify(_ data: Data, matches directory: URL) throws -> (nodes: Int, words: Int) {
        guard let pack = DictionaryPack(data: data) else { throw BuildError.notDictionary }
        let loudsDirectory = directory.appendingPathComponent("louds", isDirectory: true)
        let names = try treeNames(in: loudsDirectory)
        guard pack.treeNames == names, try Data(pack.characterList.utf8) == Data(contentsOf: loudsDirectory.appendingPathComponent("charID.chid", isDirectory: false)) else {
            throw BuildError.notDictionary
        }
        var nodes = 0, words = 0
        for name in names {
            guard let louds = pack.louds(name) else { throw BuildError.mismatch(tree: name, node: 0) }
            let nodeCount = try Data(contentsOf: loudsDirectory.appendingPathComponent("\(name).loudschars2", isDirectory: false)).count
            for (shard, start) in stride(from: 0, to: nodeCount, by: DictionaryBuilder.entriesPerShard).enumerated() {
                let range = start ..< min(nodeCount, start + DictionaryBuilder.entriesPerShard)
                let binary = LOUDS.loudstxt3Data("\(name)\(shard)", dictionaryURL: directory)
                for node in range {
                    let expected = binary.map { LOUDS.parseLoudstxt3Binary(binary: $0, indices: [node - start]) } ?? []
                    var found: [DicdataElement] = []
                    pack.append([node], of: name, louds: louds, to: &found)
                    guard found.count == expected.count, zip(found, expected).allSatisfy(isIdentical) else {
                        throw BuildError.mismatch(tree: name, node: node)
                    }
                    nodes += 1
                    words += found.count
                }
            }
        }
        for index in 0 ..< connectionCount {
            guard try content(connectionURL(directory, index)) == pack.connection(index),
                  try content(followersURL(directory, index)) == pack.followers(index) else {
                throw BuildError.numberedFileMismatch(index)
            }
        }
        return (nodes, words)
    }

    /// `==`は値を比べないので、値はビットまで比べる
    private static func isIdentical(_ lhs: DicdataElement, _ rhs: DicdataElement) -> Bool {
        lhs == rhs && lhs.word.utf8.elementsEqual(rhs.word.utf8) && lhs.ruby.utf8.elementsEqual(rhs.ruby.utf8)
            && lhs.baseValue.bitPattern == rhs.baseValue.bitPattern && lhs.adjust.bitPattern == rhs.adjust.bitPattern
    }

    private static func treeNames(in louds: URL) throws -> [String] {
        try FileManager.default.contentsOfDirectory(atPath: louds.path)
            .filter { $0.hasSuffix(".louds") && !$0.hasPrefix("._") }.map { String($0.dropLast(".louds".count)) }.sorted()
    }

    private static func connectionURL(_ directory: URL, _ index: Int) -> URL {
        directory.appendingPathComponent("cb/\(index).binary", isDirectory: false)
    }

    private static func followersURL(_ directory: URL, _ index: Int) -> URL {
        directory.appendingPathComponent("p/pc_\(index).csv", isDirectory: false)
    }

    /// 無いか空のファイルは`nil`
    private static func content(_ url: URL) throws -> Data? {
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        let data = try Data(contentsOf: url)
        return data.isEmpty ? nil : data
    }

    private static func joined(_ url: (Int) -> URL) throws -> (body: Data, offsets: Data) {
        var body = Data(), offsets = Data()
        for index in 0 ..< connectionCount {
            offsets.append(number: UInt32(body.count))
            body.append(try content(url(index)) ?? Data())
        }
        offsets.append(number: UInt32(body.count))
        return (body, offsets)
    }

    private static func assembled(_ bodies: [DictionaryPack.Section: Data]) throws -> Data {
        let sections = DictionaryPack.Section.allCases
        // 節の後ろに、8バイトずつ読むための余りを必ず8バイト以上置く
        func padded(_ count: Int) -> Int { (count + 7) / 8 * 8 + 8 }
        var offset = 16 + sections.count * 16
        var header = Data(DictionaryPack.magic)
        header.append(number: UInt32(sections.count))
        header.append(number: UInt32(0))
        for section in sections {
            header.append(number: UInt64(offset))
            header.append(number: UInt64(bodies[section]!.count))
            offset += padded(bodies[section]!.count)
        }
        var result = Data(capacity: offset)
        result.append(header)
        for section in sections {
            let body = bodies[section]!
            result.append(body)
            result.append(Data(count: padded(body.count) - body.count))
        }
        return result
    }

    /// 木のすべてのノードを番号の順に渡す。語が無ければ`nil`を渡す
    private static func forEachEntry(_ name: String, in louds: URL, _ body: (Int, Entry?) throws -> Void) throws {
        let ids = try Data(contentsOf: louds.appendingPathComponent("\(name).loudschars2", isDirectory: false))
        for (shard, start) in stride(from: 0, to: ids.count, by: DictionaryBuilder.entriesPerShard).enumerated() {
            let file = "\(name)\(shard).loudstxt3"
            let url = louds.appendingPathComponent(file, isDirectory: false)
            guard FileManager.default.fileExists(atPath: url.path) else { continue }
            let bytes = [UInt8](try Data(contentsOf: url))
            try bytes.withUnsafeBytes { raw in
                guard raw.count >= 2, raw.count >= 2 + raw.number16(0) * 4 else { throw BuildError.malformedEntry(file: file, node: 0) }
                let count = raw.number16(0)
                for index in 0 ..< count {
                    let low = raw.number32(2 + index * 4)
                    let high = index + 1 == count ? raw.count : raw.number32(6 + index * 4)
                    guard low + 2 <= high, high <= raw.count else { throw BuildError.malformedEntry(file: file, node: start + index) }
                    let rowCount = raw.number16(low)
                    guard rowCount > 0 else {
                        try body(start + index, nil)
                        continue
                    }
                    let textStart = low + 2 + rowCount * 10
                    guard textStart < high, let tab = bytes[textStart ..< high].firstIndex(of: UInt8(ascii: "\t")),
                          bytes[textStart ..< high].reduce(0, { $0 + ($1 == UInt8(ascii: "\t") ? 1 : 0) }) == rowCount else {
                        throw BuildError.malformedEntry(file: file, node: start + index)
                    }
                    let rows = (0 ..< rowCount).map { row in
                        let base = low + 2 + row * 10
                        return Row(classID: UInt64(raw.number16(base)) | UInt64(raw.number16(base + 2)) << 16 | UInt64(raw.number16(base + 4)) << 32,
                                   value: UInt32(raw.number32(base + 6)))
                    }
                    try body(start + index, Entry(rows: rows, words: bytes[(tab + 1) ..< high]))
                }
            }
        }
    }
}

private extension Data {
    mutating func append(number: some FixedWidthInteger) {
        Swift.withUnsafeBytes(of: number.littleEndian) { self.append(contentsOf: $0) }
    }
}
