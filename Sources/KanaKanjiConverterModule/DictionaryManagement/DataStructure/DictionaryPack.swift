public import Foundation
import SwiftUtils
#if canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

/// 本体の辞書(`louds/`・`cb/`・`p/`)を1つにまとめたファイル。メモリに写さず、ファイルのまま引く。
///
/// `loudstxt3`との違いは持ち方だけで、引いた結果は同じになる。
/// - 読みは持たない。木の親をたどれば分かる
/// - 語の無いノードは1ビットだけ持つ
/// - 品詞の組(`lcid`・`rcid`・`mid`)と値は、種類の一覧の番号で持つ
///
/// ファイルの形(すべてリトルエンディアン): 印8バイト、節の数`UInt32`、空き`UInt32`、節ごとの位置と大きさ(`UInt64`が2つ)、節の本体(8バイト境界)。
/// 語のあるノードには、ファイルの先頭から順に番号を付ける。`blockSize`個ずつをかたまりにし、1つのノードを引くときに触る場所が
/// 離れないように、かたまりごとに、ノードごとの語の数・語ごとの品詞の組の番号・値の番号・表記を続けて置く。
package final class DictionaryPack: Sendable {
    /// 辞書のディレクトリの中でのファイル名
    package static let fileName = "dictionary.pack"
    static let magic = Array("HJDPACK1".utf8)
    /// 1つのかたまりに入れる、語のあるノードの数
    static let blockSize = 32
    /// 語の数がこれ以上のノードは`longCounts`に持つ
    static let longCount = 255
    /// 語の有無のビット列は、前にある語のあるノードの数(`UInt64`)と、続くノードのビットを64バイトずつにまとめる
    static let presenceStride = 64
    static let nodesPerPresence = (presenceStride - 8) * 8

    enum Section: Int, CaseIterable {
        /// `charID.chid`の中身
        case characters
        /// 語のあるノードの数(`UInt64`)
        case filledCount
        /// 木の名前(`[30B7]`など)を改行でつないだもの
        case treeNames
        /// 木ごとに、ノードの番号の始まり・ノードの数・`louds`の位置・大きさ(`UInt32`が4つ)
        case trees
        case louds, nodeCharacters
        /// 語のあるノードのビット列(`presenceStride`)
        case presence
        /// かたまりごとの始まりの位置(`UInt32`)と、かたまりの本体
        case blockOffsets, blocks
        /// 番号と語の数(`UInt32`が2つ)の組を、番号の順に並べたもの
        case longCounts
        /// 品詞の組(`UInt16`が3つ)と、値(`Float32`)の一覧
        case classTable, valueTable
        /// `cb/`と`p/`の中身と、番号ごとの始まりの位置
        case connections, connectionOffsets, followers, followerOffsets
    }

    struct Tree: Sendable {
        var firstNode: Int
        var nodeCount: Int
        var louds: Range<Int>
        var characters: Range<Int>
    }

    private let data: Data
    private let sections: [Range<Int>]
    private let trees: [String: Tree]
    /// 文字IDごとのUTF-8
    private let characterBytes: [[UInt8]]
    let characterList: String
    /// 語のあるノードの数
    private let filledCount: Int
    /// 読み込んだ木と、品詞のつながりの値の行と、意味のつながりの値。この辞書を使うすべての`DicdataStore`で使い回す
    private let loaded = Loaded()

    private final class Loaded: @unchecked Sendable {
        private let lock = NSLock()
        private var trees: [String: LOUDS] = [:]
        private var connectionLines: [Int: [PValue]] = [:]
        private var meaningValues: [PValue]?

        func tree(_ identifier: String, make: () -> LOUDS?) -> LOUDS? {
            self.lock.withLock {
                if let tree = self.trees[identifier] { return tree }
                let tree = make()
                self.trees[identifier] = tree
                return tree
            }
        }

        func connectionLine(_ former: Int, make: () -> [PValue]?) -> [PValue]? {
            self.lock.withLock {
                if let line = self.connectionLines[former] { return line }
                let line = make()
                self.connectionLines[former] = line
                return line
            }
        }

        func meaningValues(make: () -> [PValue]?) -> [PValue]? {
            self.lock.withLock {
                if let values = self.meaningValues { return values }
                let values = make()
                self.meaningValues = values
                return values
            }
        }
    }

    /// 開いている辞書。使うものが無くなれば閉じるので、弱い参照で持つ
    private final class Opened: @unchecked Sendable {
        static let shared = Opened()
        private struct File: Hashable {
            var path: String
            var size: UInt64
            var modified: Date
            var number: UInt64?
        }
        private struct Reference { weak var pack: DictionaryPack? }
        private let lock = NSLock()
        private var references: [File: Reference] = [:]

        func pack(directory: URL) -> DictionaryPack? {
            let path = directory.appendingPathComponent(DictionaryPack.fileName, isDirectory: false).path
            guard let attributes = try? FileManager.default.attributesOfItem(atPath: path),
                  let size = (attributes[.size] as? NSNumber)?.uint64Value, let modified = attributes[.modificationDate] as? Date else {
                return DictionaryPack(directory: directory)
            }
            // 同じ場所でも、置き換わった後のファイルは別の辞書として開く
            let file = File(path: path, size: size, modified: modified, number: (attributes[.systemFileNumber] as? NSNumber)?.uint64Value)
            return self.lock.withLock {
                if let pack = self.references[file]?.pack { return pack }
                self.references = self.references.filter { $0.value.pack != nil }
                let pack = DictionaryPack(directory: directory)
                if let pack { self.references[file] = Reference(pack: pack) }
                return pack
            }
        }
    }

    /// 辞書のディレクトリにまとめたファイルがあれば返す。同じファイルは1度だけ開いて使い回す。
    /// 変換器ごとに開くと、同じページがプロセスのメモリに重ねて数えられ、木を引くためのデータも変換器の数だけできる
    package static func shared(directory: URL) -> DictionaryPack? {
        Opened.shared.pack(directory: directory)
    }

    /// 辞書のディレクトリにまとめたファイルがあれば開く。無いか、形が合わなければ`nil`
    package convenience init?(directory: URL) {
        let url = directory.appendingPathComponent(Self.fileName, isDirectory: false)
        guard let data = try? Data(contentsOf: url, options: LOUDS.mappedReadingOptions) else {
            return nil
        }
        self.init(data: data)
        self.stopReadingAhead(.blocks)
    }

    init?(data: Data) {
        let headerSize = 16 + Section.allCases.count * 16
        guard data.startIndex == 0, data.count >= headerSize, data.prefix(Self.magic.count).elementsEqual(Self.magic) else {
            return nil
        }
        let sections: [Range<Int>]? = data.withUnsafeBytes { raw in
            guard raw.number32(8) == Section.allCases.count else { return nil }
            var result: [Range<Int>] = []
            for index in Section.allCases.indices {
                let start = UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: 16 + index * 16, as: UInt64.self))
                let count = UInt64(littleEndian: raw.loadUnaligned(fromByteOffset: 24 + index * 16, as: UInt64.self))
                // 節の後ろに、8バイトずつ読むための余りがある
                guard start >= UInt64(headerSize), start <= UInt64(raw.count), count + 8 <= UInt64(raw.count) - start else { return nil }
                result.append(Int(start) ..< Int(start + count))
            }
            return result
        }
        guard let sections else {
            return nil
        }
        func size(_ section: Section) -> Int { sections[section.rawValue].count }
        guard let characterList = String(data: data[sections[Section.characters.rawValue]], encoding: .utf8),
              let names = String(data: data[sections[Section.treeNames.rawValue]], encoding: .utf8) else {
            return nil
        }
        let treeNames = names.split(separator: "\n").map(String.init)
        let nodeCount = size(.nodeCharacters)
        guard treeNames.count * 16 == size(.trees), Set(treeNames).count == treeNames.count, size(.filledCount) == 8,
              size(.presence) >= (nodeCount + Self.nodesPerPresence - 1) / Self.nodesPerPresence * Self.presenceStride else {
            return nil
        }
        let filledCount = data.withUnsafeBytes { Int(truncatingIfNeeded: $0.number64(sections[Section.filledCount.rawValue].lowerBound)) }
        guard filledCount >= 0, size(.blockOffsets) == (filledCount + Self.blockSize - 1) / Self.blockSize * 4 else {
            return nil
        }
        var trees: [String: Tree] = [:]
        let loudsStart = sections[Section.louds.rawValue].lowerBound
        let charactersStart = sections[Section.nodeCharacters.rawValue].lowerBound
        let treeStart = sections[Section.trees.rawValue].lowerBound
        for (index, name) in treeNames.enumerated() {
            let (first, count, offset, length) = data.withUnsafeBytes { raw in
                let base = treeStart + index * 16
                return (raw.number32(base), raw.number32(base + 4), raw.number32(base + 8), raw.number32(base + 12))
            }
            guard first + count <= nodeCount, offset + length <= size(.louds) else {
                return nil
            }
            trees[name] = Tree(firstNode: first, nodeCount: count, louds: loudsStart + offset ..< loudsStart + offset + length,
                               characters: charactersStart + first ..< charactersStart + first + count)
        }
        self.data = data
        self.sections = sections
        self.filledCount = filledCount
        self.trees = trees
        self.characterList = characterList
        // 文字IDは1バイトなので、一覧に無い番号も空で埋めておく
        var characterBytes = characterList.map { Array(String($0).utf8) }
        if characterBytes.count <= Int(UInt8.max) {
            characterBytes.append(contentsOf: Array(repeating: [], count: Int(UInt8.max) + 1 - characterBytes.count))
        }
        self.characterBytes = characterBytes
    }

    /// 語は辞書の全体に散らばっていて、引いた場所の続きを読むことは少ない。OSが周りのページまで先に読み込まないようにして、使うメモリを抑える。
    /// 木の形と文字は小さく、続けて読むので、先に読み込むままにする
    private func stopReadingAhead(_ section: Section) {
        #if canImport(Darwin) || canImport(Glibc)
        let page = Int(getpagesize())
        let range = self.sections[section.rawValue]
        self.data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress, Int(bitPattern: base).isMultiple(of: page) else { return }
            let start = (range.lowerBound + page - 1) / page * page
            guard start < range.upperBound else { return }
            _ = madvise(UnsafeMutableRawPointer(mutating: base + start), range.upperBound - start, MADV_RANDOM)
        }
        #endif
    }

    func louds(_ identifier: String) -> LOUDS? {
        guard let tree = self.trees[identifier] else {
            return nil
        }
        return self.loaded.tree(identifier) {
            LOUDS(bits: self.data[tree.louds], nodeIndex2ID: self.data[tree.characters])
        }
    }

    func contains(_ identifier: String) -> Bool { self.trees[identifier] != nil }

    var treeNames: [String] { self.trees.keys.sorted() }

    /// `cb/<番号>.binary`の中身
    func connection(_ former: Int) -> Data? {
        self.numberedFile(former, body: .connections, offsets: .connectionOffsets)
    }

    /// `former`の行のつながりの値。先頭の組は、載っていない品詞の値。行が無ければ`nil`
    func connectionLine(_ former: Int, count: Int) -> [PValue]? {
        self.loaded.connectionLine(former) {
            self.connection(former).flatMap { DicdataStore.connectionLine($0.toArray(of: (Int32, Float).self), count: count) }
        }
    }

    /// 辞書のディレクトリにある、意味のつながりの値(`mm.binary`)。初めて使うときに`read`で読む。読めなければ`nil`
    func meaningValues(read: () -> [PValue]?) -> [PValue]? {
        self.loaded.meaningValues(make: read)
    }

    /// `p/pc_<番号>.csv`の中身
    func followers(_ lastRcid: Int) -> Data? {
        self.numberedFile(lastRcid, body: .followers, offsets: .followerOffsets)
    }

    private func numberedFile(_ index: Int, body: Section, offsets: Section) -> Data? {
        let table = self.sections[offsets.rawValue]
        guard index >= 0, (index + 2) * 4 <= table.count else {
            return nil
        }
        let (start, end) = self.data.withUnsafeBytes { raw in
            (raw.number32(table.lowerBound + index * 4), raw.number32(table.lowerBound + index * 4 + 4))
        }
        let whole = self.sections[body.rawValue]
        guard start < end, end <= whole.count else {
            return nil
        }
        return Data(self.data[whole.lowerBound + start ..< whole.lowerBound + end])
    }

    /// `nodes`(木の中のノードの番号)の語を、渡した順に`result`に足す
    func append(_ nodes: some Sequence<Int>, of identifier: String, louds: LOUDS, to result: inout [DicdataElement]) {
        guard let tree = self.trees[identifier] else {
            return
        }
        // 同じ親を持つノードは続けて来ることが多いので、親までの読みを使い回す
        var parent = -1
        var parentReading: [UInt8] = []
        self.data.withUnsafeBytes { raw in
            for node in nodes where node > 1 && node < tree.nodeCount {
                guard let words = self.locate(tree.firstNode + node, in: raw) else {
                    continue
                }
                let newParent = louds.parentNodeIndex(of: node)
                if newParent != parent {
                    parent = newParent
                    self.reading(of: parent, tree: tree, louds: louds, in: raw, into: &parentReading)
                }
                let last = self.characterBytes[Int(raw[tree.characters.lowerBound + node])]
                let count = parentReading.count
                let ruby = String(unsafeUninitializedCapacity: count + last.count) { buffer in
                    parentReading.withUnsafeBufferPointer { source in
                        for index in 0 ..< count { buffer.initializeElement(at: index, to: source[index]) }
                    }
                    for index in last.indices { buffer.initializeElement(at: count + index, to: last[index]) }
                    return count + last.count
                }
                self.appendWords(words, ruby: ruby, in: raw, to: &result)
            }
        }
    }

    /// 根から`node`までの読み
    private func reading(of node: Int, tree: Tree, louds: LOUDS, in raw: UnsafeRawBufferPointer, into reading: inout [UInt8]) {
        reading.removeAll(keepingCapacity: true)
        var node = node
        // 後ろの字から求まるので、字ごとに逆に入れて最後に全体を逆にする
        while node > 1 {
            guard node < tree.nodeCount else { return }
            for byte in self.characterBytes[Int(raw[tree.characters.lowerBound + node])].reversed() { reading.append(byte) }
            node = louds.parentNodeIndex(of: node)
        }
        reading.reverse()
    }

    /// 1つのノードの語の場所(ファイルの中の位置)
    private struct Words {
        var count: Int
        /// かたまりの中での、最初の語の番号
        var row: Int
        /// かたまりの中の、品詞の組の番号・値の番号・値の番号の上位1ビットの列の始まり
        var classes: Int, values: Int, highBits: Int
        var text: Int
    }

    /// ノード(全部の木を通した番号)の語の場所。語が無ければ`nil`
    @inline(__always)
    private func locate(_ node: Int, in raw: UnsafeRawBufferPointer) -> Words? {
        let (group, bit) = node.quotientAndRemainder(dividingBy: Self.nodesPerPresence)
        let presence = self.sections[Section.presence.rawValue].lowerBound + group * Self.presenceStride
        let unit = bit >> 6
        let bits = raw.number64(presence + 8 + unit * 8)
        let mask: UInt64 = 1 << UInt64(bit & 63)
        guard bits & mask != 0 else {
            return nil
        }
        var filled = Int(truncatingIfNeeded: raw.number64(presence))
        for index in 0 ..< unit { filled += raw.number64(presence + 8 + index * 8).nonzeroBitCount }
        filled += (bits & (mask - 1)).nonzeroBitCount

        let block = filled / Self.blockSize
        let first = block * Self.blockSize
        let start = self.sections[Section.blocks.rawValue].lowerBound + raw.number32(self.sections[Section.blockOffsets.rawValue].lowerBound + block * 4)
        let nodeCount = min(Self.blockSize, self.filledCount - first)
        var row = 0, count = 0, rowCount = 0
        for index in 0 ..< nodeCount {
            var number = Int(raw[start + index])
            if number == Self.longCount { number = self.longCount(first + index, in: raw) }
            if index == filled - first {
                row = rowCount
                count = number
            }
            rowCount += number
        }
        let classes = start + nodeCount
        let values = classes + rowCount * 2
        let highBits = values + rowCount * 2
        let text = Self.skipTabs(row, from: highBits + (rowCount + 7) / 8, in: raw)
        return Words(count: count, row: row, classes: classes, values: values, highBits: highBits, text: text)
    }

    private func longCount(_ filled: Int, in raw: UnsafeRawBufferPointer) -> Int {
        let table = self.sections[Section.longCounts.rawValue]
        var low = 0
        var high = table.count / 8
        while low < high {
            let middle = (low + high) / 2
            if raw.number32(table.lowerBound + middle * 8) < filled { low = middle + 1 } else { high = middle }
        }
        return raw.number32(table.lowerBound + low * 8 + 4)
    }

    private static let ones: UInt64 = 0x0101_0101_0101_0101
    /// 8バイトのうちタブのバイトの最上位ビットだけを立てたもの
    @inline(__always)
    private static func tabs(_ word: UInt64) -> UInt64 {
        let difference = word ^ (ones &* 0x09)
        let low = ones &* 0x7f
        return ~(((difference & low) &+ low) | difference | low)
    }

    /// `position`から先のタブを`count`個とばした、次の位置
    @inline(__always)
    private static func skipTabs(_ count: Int, from position: Int, in raw: UnsafeRawBufferPointer) -> Int {
        var remaining = count
        var position = position
        guard remaining > 0 else { return position }
        while position + 8 <= raw.count {
            var found = self.tabs(raw.number64(position))
            let number = found.nonzeroBitCount
            if number >= remaining {
                for _ in 1 ..< remaining { found &= found &- 1 }
                return position + found.trailingZeroBitCount / 8 + 1
            }
            remaining -= number
            position += 8
        }
        return raw.count
    }

    @inline(__always)
    private func appendWords(_ words: Words, ruby: String, in raw: UnsafeRawBufferPointer, to result: inout [DicdataElement]) {
        let classTable = self.sections[Section.classTable.rawValue].lowerBound
        let valueTable = self.sections[Section.valueTable.rawValue].lowerBound
        var start = words.text
        for row in words.row ..< words.row + words.count {
            let next = Self.skipTabs(1, from: start, in: raw)
            let field = UnsafeRawBufferPointer(rebasing: raw[start ..< max(start, next - 1)])
            start = next
            let entry = classTable + raw.number16(words.classes + row * 2) * 6
            let high = Int(raw[words.highBits + row >> 3] >> UInt8(row & 7)) & 1
            let value = valueTable + (raw.number16(words.values + row * 2) | high << 16) * 4
            result.append(DicdataElement(
                // swiftlint:disable:next optional_data_string_conversion
                word: field.isEmpty ? ruby : String(decoding: field, as: UTF8.self),
                ruby: ruby,
                lcid: raw.number16(entry),
                rcid: raw.number16(entry + 2),
                mid: raw.number16(entry + 4),
                value: PValue(Float32(bitPattern: UInt32(raw.number32(value))))
            ))
        }
    }
}

extension UnsafeRawBufferPointer {
    @inline(__always)
    func number16(_ offset: Int) -> Int { Int(UInt16(littleEndian: self.loadUnaligned(fromByteOffset: offset, as: UInt16.self))) }
    @inline(__always)
    func number32(_ offset: Int) -> Int { Int(UInt32(littleEndian: self.loadUnaligned(fromByteOffset: offset, as: UInt32.self))) }
    @inline(__always)
    func number64(_ offset: Int) -> UInt64 { UInt64(littleEndian: self.loadUnaligned(fromByteOffset: offset, as: UInt64.self)) }
}
