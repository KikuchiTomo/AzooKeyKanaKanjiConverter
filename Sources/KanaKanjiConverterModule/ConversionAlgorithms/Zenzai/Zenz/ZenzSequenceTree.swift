import Foundation

/// 先頭を共有するたくさんのトークン列を，1 つの KV の上で使い回しながらまとめて評価するための計画を立てる。
///
/// 打ち間違いの訂正の探索は，少しずつ違うトークン列の「次のトークンの確率」を何百回も求める。1 本の系列だけを使い回すと，
/// 枝を移るたびに食い違う続きを評価し直すので，列ごとに系列 ID を割り当てて KV のセルを木の形で共有し，
/// まだ評価していないトークンだけを 1 回の推論にまとめる。
///
/// セルは使い終わっても空けず，いっぱいになったら全部を捨ててやり直す(`Plan.resets`)。空いたセルに後の位置のトークンを置くと，
/// 同じ列でもセルの並びが変わって，注意の足し算の順番が変わり，浮動小数点の結果の最後の桁が変わりうるため。
/// 足した順に並ぶセルだけを使えば，どの順番で・どうまとめて評価しても，1 本ずつ評価したときと同じ並びで足される。
///
/// llama.cpp には触らず，系列の写し方とバッチに並べるトークンだけを決める(モデルが無くても確かめられる)。
final class ZenzSequenceTree {
    /// バッチに並べるトークン。親は必ず子より前に来る
    struct Token: Equatable {
        var token: Int
        var position: Int
        /// このトークンを含む列の系列の番号(0 から)
        var sequences: [Int]
        /// このトークンのあとの確率が要る列の番号(`plan(paths:)` に渡した並び)
        var outputs: [Int]
    }

    /// 系列に，別の系列の先頭の count 個のセルを写す。source が nil なら空にするだけ
    struct Copy: Equatable {
        var source: Int?
        var destination: Int
        var count: Int
    }

    struct Plan: Equatable {
        /// 今までのセルを全部捨ててから始める
        var resets: Bool
        /// 推論の前に行う系列の写し
        var copies: [Copy]
        var tokens: [Token]
    }

    private final class Node {
        init(token: Int, parent: Node?) {
            self.token = token
            self.parent = parent
            self.depth = (parent?.depth ?? -1) + 1
        }

        let token: Int
        /// 木の根(トークンを持たない)の子なら，親は根
        /// (子は親の children が持つので，循環しないように弱く指す。節を外すときは，必ず親がまだ木にある)
        unowned let parent: Node?
        /// 根からの深さ(根は 0)。先頭から depth 個のトークンの列を表す
        let depth: Int
        var children: [Int: Node] = [:]
        /// この節を含む系列
        var sequences: Set<Int> = []
    }

    /// - Parameters:
    ///   - sequenceCount: 使える系列の数
    ///   - cellCapacity: 使えるセルの数
    init(sequenceCount: Int, cellCapacity: Int) {
        self.sequenceCount = sequenceCount
        self.cellCapacity = cellCapacity
        self.leaves = Array(repeating: nil, count: sequenceCount)
        self.lastUsed = Array(repeating: 0, count: sequenceCount)
    }

    let sequenceCount: Int
    /// 使えるセルの数。ほかの系列がセルを使っているときは，空のあいだに減らす
    var cellCapacity: Int
    private var root = Node(token: -1, parent: nil)
    /// 系列ごとの，列の終わりの節(使っていなければ nil)
    private var leaves: [Node?]
    private var lastUsed: [Int]
    private var clock = 0
    /// 使ったセルの数(捨てた列のセルも含む)
    private(set) var usedCellCount = 0

    /// 1 回の計画に入れられる，ほかの列の先頭でない列の数の上限。写す元の系列を残したまま，列の数だけ新しい系列を取れる数にする
    var maximumLeafCount: Int { self.sequenceCount / 2 }

    /// 覚えているセルが無いか
    var isEmpty: Bool { self.usedCellCount == 0 }

    /// 全部忘れる。呼んだ側は KV の系列も空にする
    func removeAll() {
        self.root = Node(token: -1, parent: nil)
        self.leaves = Array(repeating: nil, count: self.sequenceCount)
        self.usedCellCount = 0
    }

    /// paths の列ごとに，最後のトークンのあとの確率を求める計画を立て，評価したものとして覚える。
    /// 推論に失敗したら，呼んだ側は `removeAll` する。空の列，長すぎる列，多すぎる列があって計画できなければ nil(何も変えない)
    func plan(paths: [[Int]]) -> Plan? {
        guard !paths.isEmpty, paths.allSatisfy({ !$0.isEmpty }) else {
            return nil
        }
        // ほかの列の先頭になっていない列だけに系列を割り当てる(先頭になっている列の確率は，途中のトークンで求まる)
        var leafPaths: [[Int]] = []
        for path in paths.sorted(by: { $0.count > $1.count }) where !leafPaths.contains(where: { $0.starts(with: path) }) {
            leafPaths.append(path)
        }
        guard leafPaths.count <= self.maximumLeafCount else {
            return nil
        }
        // 確率だけをもう一度求めたい列(トークンは KV にある)があると，最後のトークンを評価し直せないので，全部をやり直す
        let resets = paths.contains { self.cachedPrefix(of: $0).depth == $0.count }
            || self.usedCellCount + self.missingTokenCount(of: leafPaths) > self.cellCapacity
        if resets {
            self.removeAll()
            guard self.missingTokenCount(of: leafPaths) <= self.cellCapacity else {
                return nil
            }
        }
        self.clock += 1

        // 先に，写す元になる系列を決めて残す
        let prefixes = leafPaths.map { self.cachedPrefix(of: $0) }
        var reserved: Set<Int> = []
        var sources: [Int?] = []
        for prefix in prefixes {
            let source = prefix.depth == 0 ? nil : prefix.sequences.min()
            sources.append(source)
            if let source {
                reserved.insert(source)
            }
        }
        // 列の終わりがちょうど共通の先頭で終わっている系列は，写さずにそのまま伸ばす。そうでなければ，いちばん長く使っていない系列に写す
        var extended: Set<Int> = []
        var copies: [Copy] = []
        var assigned: [Int] = []
        for (prefix, source) in zip(prefixes, sources) {
            if prefix.depth > 0, let sequence = prefix.sequences.sorted().first(where: { self.leaves[$0] === prefix && !extended.contains($0) && !assigned.contains($0) }) {
                extended.insert(sequence)
                assigned.append(sequence)
                continue
            }
            guard let sequence = (0 ..< self.sequenceCount)
                .filter({ !reserved.contains($0) && !extended.contains($0) && !assigned.contains($0) })
                .min(by: { (self.leaves[$0] == nil ? -1 : self.lastUsed[$0], $0) < (self.leaves[$1] == nil ? -1 : self.lastUsed[$1], $1) }) else {
                // 系列の数の半分までしか受け付けないので，ここには来ない
                self.removeAll()
                return nil
            }
            assigned.append(sequence)
            copies.append(Copy(source: source, destination: sequence, count: prefix.depth))
        }
        for copy in copies {
            self.release(copy.destination)
        }
        for source in reserved {
            self.lastUsed[source] = self.clock
        }

        // 足りないトークンを木に足しながらバッチに並べる
        var tokens: [Token] = []
        var tokenIndices: [ObjectIdentifier: Int] = [:]
        for (path, sequence) in zip(leafPaths, assigned) {
            var node = self.root
            for (position, token) in path.enumerated() {
                if let child = node.children[token] {
                    node = child
                } else {
                    let child = Node(token: token, parent: node)
                    node.children[token] = child
                    node = child
                    tokenIndices[ObjectIdentifier(child)] = tokens.count
                    tokens.append(Token(token: token, position: position, sequences: [], outputs: []))
                }
                node.sequences.insert(sequence)
                if let index = tokenIndices[ObjectIdentifier(node)] {
                    tokens[index].sequences.append(sequence)
                }
            }
            self.leaves[sequence] = node
            self.lastUsed[sequence] = self.clock
        }
        for (index, path) in paths.enumerated() {
            if let tokenIndex = tokenIndices[ObjectIdentifier(self.cachedPrefix(of: path))] {
                tokens[tokenIndex].outputs.append(index)
            }
        }
        self.usedCellCount += tokens.count
        return Plan(resets: resets, copies: copies, tokens: tokens)
    }

    /// path の先頭のうち，KV にある最も長い部分の節
    private func cachedPrefix(of path: [Int]) -> Node {
        var node = self.root
        for token in path {
            guard let child = node.children[token] else {
                break
            }
            node = child
        }
        return node
    }

    /// paths のトークンのうち，KV に無いものの数(列どうしで共通の先頭は 1 回だけ数える)
    private func missingTokenCount(of paths: [[Int]]) -> Int {
        var missing: Set<[Int]> = []
        for path in paths {
            let depth = self.cachedPrefix(of: path).depth
            for count in (depth + 1) ..< (path.count + 1) {
                missing.insert(Array(path.prefix(count)))
            }
        }
        return missing.count
    }

    /// 系列を手放す。どの系列にも含まれなくなった節は，セルが残っていても指せないので木から外す
    private func release(_ sequence: Int) {
        var node = self.leaves[sequence]
        self.leaves[sequence] = nil
        while let current = node, current.depth > 0 {
            current.sequences.remove(sequence)
            if current.sequences.isEmpty {
                current.parent?.children[current.token] = nil
            }
            node = current.parent
        }
    }
}
