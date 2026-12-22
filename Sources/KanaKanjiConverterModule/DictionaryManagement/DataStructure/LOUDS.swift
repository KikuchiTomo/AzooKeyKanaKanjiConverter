//
//  LOUDS.swift
//  Keyboard
//
//  Created by ensan on 2020/09/30.
//  Copyright © 2020 ensan. All rights reserved.
//

import Foundation

/// LOUDS
package struct LOUDS: Sendable {
    private typealias Unit = UInt64
    private static let unit = 64
    private static let uExp = 6

    /// 木の形。リトルエンディアンの`Unit`が並ぶ、`.louds`ファイルの中身そのもの。
    private let bits: Data
    /// ノードの番号ごとの文字ID。`.loudschars2`ファイルの中身そのもの。
    ///
    /// 文字IDからノードの番号を引く配列を作ると、1ノードあたり4バイトのメモリを専有する。
    /// 1つのノードの子は番号が連続していて、平均1個、最大でも100個ほどなので、子の範囲だけを先頭から見る。
    private let nodeIndex2ID: Data
    /// 0の数（1の数ではない）
    ///
    /// LOUDSのサイズが4GBまでは`UInt32`で十分
    private let rankLarge: [UInt32]

    /// - Parameters:
    ///   - bits: `.louds`ファイルの中身。ファイルのまま引く（写し取らない）`Data`でもよい
    ///   - nodeIndex2ID: `.loudschars2`ファイルの中身。同上
    init(bits: Data, nodeIndex2ID: Data) {
        self.bits = bits
        self.nodeIndex2ID = nodeIndex2ID

        let unitCount = bits.count / MemoryLayout<Unit>.stride
        var rankLarge: [UInt32] = .init(repeating: 0, count: unitCount + 1)
        rankLarge.withUnsafeMutableBufferPointer { buffer in
            bits.withUnsafeBytes { units in
                for i in 0 ..< unitCount {
                    buffer[i + 1] = buffer[i] &+ UInt32(Self.unit &- Self.loadUnit(units, i).nonzeroBitCount)
                }
            }
        }
        self.rankLarge = rankLarge
    }

    /// メモリの上で作った木から作る
    init(bytes: [UInt64], nodeIndex2ID: [UInt8]) {
        self.init(
            bits: bytes.map(\.littleEndian).withUnsafeBytes { Data($0) },
            nodeIndex2ID: Data(nodeIndex2ID)
        )
    }

    /// 番号が末尾を越えたら`0`を返す（ファイルのまま引くので、末尾の先は読めない領域かもしれない）
    @inline(__always)
    private static func loadUnit(_ units: UnsafeRawBufferPointer, _ index: Int) -> Unit {
        guard index &* MemoryLayout<Unit>.stride &+ MemoryLayout<Unit>.stride <= units.count else {
            return 0
        }
        return Unit(littleEndian: units.loadUnaligned(fromByteOffset: index &* MemoryLayout<Unit>.stride, as: Unit.self))
    }

    /// parentNodeIndex個の0を探索し、その次から1個増えるまでのIndexを返す。
    func childNodeIndices(from parentNodeIndex: Int) -> Range<Int> {
        // 求めるのは、
        // startIndex == 自身の左側にparentNodeIndex個の0があるような最小のindex
        // endIndex == 自身の左側にparentNodeIndex+1個の0があるような最小のindex
        // すなわち、childNodeIndicesである。
        // まずstartIndexを発見し、そこから0が現れる点を探すことでendIndexを見つける方針で実装している。

        // 探索パート①
        // rankLargeは左側の0の数を示すので、difを取っている
        // まず最低限の絞り込みを行う。leftを探索する。
        // 探しているのは、startIndexが含まれるbitsのindex `i`
        var left = parentNodeIndex >> Self.uExp
        var right = self.rankLarge.endIndex - 1
        while left <= right {
            let mid = (left + right) / 2
            if self.rankLarge[mid] >= parentNodeIndex {
                right = mid - 1
            } else {
                left = mid + 1
            }
        }
        guard left != self.rankLarge.endIndex else {
            return 0 ..< 0
        }
        let i = left - 1
        return self.bits.withUnsafeBytes { (units: UnsafeRawBufferPointer) -> Range<Int> in
            // 探索パート②
            // 目標はparentNodeIndex番目の0の位置である`k`の発見
            let byte = Self.loadUnit(units, i)
            var k = 0
            for _ in  0 ..< parentNodeIndex - Int(self.rankLarge[i]) {
                k = (~(byte << k)).leadingZeroBitCount &+ k &+ 1
            }
            let start = (i << Self.uExp) &+ k &- parentNodeIndex &+ 1
            // ちょうどparentNodeIndex個の0がi番目にあるかどうか
            if self.rankLarge[i &+ 1] == parentNodeIndex {
                var j = i &+ 1
                while Self.loadUnit(units, j) == Unit.max {
                    j &+= 1
                }
                // 最初の0を探す作業
                // 反転して、先頭から0の数を数えると最初の0の位置が出てくる
                // Ex. 1110_0000 => [000]1_1111 => 3
                let byte2 = Self.loadUnit(units, j)
                let a = (~byte2).leadingZeroBitCount % Self.unit
                return start ..< (j << Self.uExp) &+ a &- parentNodeIndex &+ 1
            } else {
                // difが0以上の場合、k番目以降の初めての0を発見したい
                // 例えばk=1の場合
                // Ex. 1011_1101 => 0111_1010 => 1000_0101 => 1 => 2
                let a = ((~(byte << k)).leadingZeroBitCount &+ k) % Self.unit
                return start ..< (i << Self.uExp) &+ a &- parentNodeIndex &+ 1
            }
        }
    }

    /// 親のノードの番号。根の親は`0`
    ///
    /// `nodeIndex`番目の1の位置`p`の左には、`p - (nodeIndex - 1)`個の0がある。その数が親の番号になる。
    func parentNodeIndex(of nodeIndex: Int) -> Int {
        // 左側の1の数が`nodeIndex`より少ない、最後の`Unit`を探す。0は1より多くならないので、位置は`nodeIndex`の2倍を越えない
        var low = (nodeIndex - 1) >> Self.uExp
        var high = min((nodeIndex * 2) >> Self.uExp, self.rankLarge.count - 2)
        while low < high {
            let middle = (low + high + 1) >> 1
            if middle << Self.uExp - Int(self.rankLarge[middle]) < nodeIndex {
                low = middle
            } else {
                high = middle - 1
            }
        }
        var remaining = nodeIndex - (low << Self.uExp - Int(self.rankLarge[low]))
        var unit = self.bits.withUnsafeBytes { Self.loadUnit($0, low) }
        // 上位から`remaining`番目の1の位置
        var position = 0
        var width = Self.unit / 2
        while width > 0 {
            let count = (unit >> Unit(Self.unit - width)).nonzeroBitCount
            if count < remaining {
                remaining -= count
                position += width
                unit <<= Unit(width)
            }
            width /= 2
        }
        return low << Self.uExp + position - (nodeIndex - 1)
    }

    /// 子のうち、文字IDが`char`のノードの番号を取得する。なければ`nil`
    func searchCharNodeIndex(from parentNodeIndex: Int, char: UInt8) -> Int? {
        let childNodeIndices = self.childNodeIndices(from: parentNodeIndex)
        return self.nodeIndex2ID.withUnsafeBytes { ids in
            let end = min(childNodeIndices.upperBound, ids.count)
            var index = childNodeIndices.lowerBound
            while index < end {
                if ids[index] == char {
                    return index
                }
                index &+= 1
            }
            return nil
        }
    }

    /// 完全一致検索を実行する
    /// - Parameter chars: CharIDに変換した文字列
    /// - Returns: 対応するloudstxt3ファイル内のインデックス
    func searchNodeIndex(chars: [UInt8]) -> Int? {
        var index = 1
        for char in chars {
            if let nodeIndex = self.searchCharNodeIndex(from: index, char: char) {
                index = nodeIndex
            } else {
                return nil
            }
        }
        return index
    }

    func prefixNodeIndices(nodeIndex: Int, depth: Int = 0, maxDepth: Int, maxCount: Int) -> [Int] {
        var childNodeIndices = Array(self.childNodeIndices(from: nodeIndex))
        if depth == maxDepth {
            return childNodeIndices
        }
        for index in childNodeIndices {
            if childNodeIndices.count > maxCount {
                break
            }
            childNodeIndices.append(
                contentsOf: self.prefixNodeIndices(
                    nodeIndex: index,
                    depth: depth + 1,
                    maxDepth: maxDepth,
                    maxCount: maxCount - childNodeIndices.count
                )
            )
        }
        return childNodeIndices
    }

    /// 各位置で許容する文字IDを指定して検索する。存在する枝だけを辿る。
    func prefixNodeIndices(charOptions: [[UInt8]], maxCount: Int) -> [Int] {
        guard maxCount > 0 else { return [] }
        var matchingNodes = [1]
        for options in charOptions {
            matchingNodes = matchingNodes.flatMap { parent in
                options.compactMap { self.searchCharNodeIndex(from: parent, char: $0) }
            }
            if matchingNodes.isEmpty { return [] }
        }
        // 完全一致するノードを優先して確保した上で、その子孫も返す。
        var result = Array(matchingNodes.prefix(maxCount))
        for node in matchingNodes {
            guard result.count < maxCount else { break }
            result.append(contentsOf: self.prefixNodeIndices(
                nodeIndex: node, maxDepth: .max, maxCount: maxCount - result.count
            ).prefix(maxCount - result.count))
        }
        return result
    }

    /// 前方一致検索を実行する
    ///
    /// 「しかい」を入力した場合、そこから先の「しかいし」「しかいしゃ」「しかいいん」なども探す。
    /// - Parameter chars: CharIDに変換した文字列
    /// - Parameter maxDepth: 先に進む深さの最大値
    /// - Returns: 対応するloudstxt3ファイル内のインデックスのリスト
    package func prefixNodeIndices(chars: [UInt8], maxDepth: Int, maxCount: Int) -> [Int] {
        guard let nodeIndex = self.searchNodeIndex(chars: chars) else {
            return []
        }
        return self.prefixNodeIndices(nodeIndex: nodeIndex, maxDepth: maxDepth, maxCount: maxCount)
    }

    struct MovingTowardPrefixSearchHelper {
        init(louds: LOUDS) {
            self.louds = louds
        }
        let louds: LOUDS
        // 最終出力となる
        var indices: [(depth: Int, index: Int)] = []
        // 現在の探索結果を保存しておく
        var stack: [(nodeIndex: Int, char: UInt8)] = []

        func indicesInDepth(depth: Range<Int>) -> [Int] {
            self.indices
                .lazy
                .filter { depth.contains($0.depth) }
                .map { $0.index }
        }

        /// `target`を用いて更新する
        /// - Parameter target: 検索対象の`CharID`の列
        /// - Returns: `updated`はこれによって`indices`の更新があったかどうか。`availableMaxIndex`はアクセスに成功した最大インデックス
        mutating func update(target: [UInt8]) -> (updated: Bool, availableMaxIndex: Int) {
            var updated = false
            var availableMaxIndex = 0
            // iがupperBoundを超えない範囲で検索を行う
            for (i, char) in target.enumerated() {
                if i < self.stack.count, self.stack[i].char == char {
                    // すでに探索済み
                    availableMaxIndex = i
                    continue
                } else if i < self.stack.count, self.stack[i].char != char {
                    // 異なる文字が見つかったら、その時点でそこから先のstackを破棄
                    self.stack = Array(self.stack[..<i])
                }
                // ここに到達する場合、stack[i]は存在しない。
                assert(i >= self.stack.count, "stack[\(i)] must not exist for logical reason.")
                // このケースでは、探索を行う
                // 直前のstackを取り出し、そのnodeIndexから次のcharを探索する
                if let nodeIndex = self.louds.searchCharNodeIndex(from: self.stack.last?.nodeIndex ?? 1, char: char) {
                    self.indices.append((i, nodeIndex))
                    updated = true
                    availableMaxIndex = i
                    self.stack.append((nodeIndex, char))
                } else {
                    // 見つからなかった場合、打ち切る
                    break
                }
            }
            return (updated, availableMaxIndex)
        }
    }
}
