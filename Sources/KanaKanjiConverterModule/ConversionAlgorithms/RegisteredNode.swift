import Foundation

/// N-bestの複数経路で共通する辞書データと入力範囲を1回だけ保持する。
final class RegisteredNodePayload {
    init(data: consuming DicdataElement, range: Lattice.LatticeRange) {
        self.data = data
        self.range = range
    }

    let data: DicdataElement
    let range: Lattice.LatticeRange
    /// 読みの文字数
    private(set) lazy var rubyCount = self.data.ruby.count
    /// 語のすべての文字が`isPlain`か
    private(set) lazy var isPlainWord = self.data.word.unicodeScalars.allSatisfy(RegisteredNodePayload.isPlain)
}

/// 始点からあるノードまでの経路のうち，次にどのノードへつながるかに依らない部分。
/// 同じ経路を複数の後続ノードに登録するとき，1つのインスタンスを共有する。
final class RegisteredPath {
    let payload: RegisteredNodePayload
    let prev: RegisteredNode?
    let candidateUTF8Count: UInt16
    let constraintMatchedUTF8Count: UInt16
    let surfaceHash: UInt64
    let history: ConvertRequestOptions.PathHistory
    /// `summary(_:)`で求めたもの
    var cachedSummary: PathSummary?

    init(
        payload: RegisteredNodePayload,
        prev: RegisteredNode?,
        constraintState: (matched: Int, total: Int)? = nil,
        history: ConvertRequestOptions.PathHistory? = nil
    ) {
        let word = payload.data.word
        self.payload = payload
        self.prev = prev
        self.candidateUTF8Count = UInt16(clamping: constraintState?.total ?? ((prev.map { Int($0.candidateUTF8Count) } ?? 0) + word.utf8.count))
        self.constraintMatchedUTF8Count = UInt16(clamping: constraintState?.matched ?? 0)
        self.surfaceHash = RegisteredNode.surfaceHash(prev?.surfaceHash ?? RegisteredNode.emptySurfaceHash, appending: word)
        self.history = history ?? (prev?.history ?? .init()).appending(word)
    }
}

/// 経路と，後続ノードにつないだときの値の組。再帰的なノード構造は`RegisteredPath`が持つ。
/// 値と表記のハッシュはN-bestの計算で何度も読むので，参照をたどらずに読めるように直接持つ。
struct RegisteredNode {
    let path: RegisteredPath
    /// 始点からこのノードまでのコスト
    let totalValue: PValue
    /// 始点からこのノードまでの表記のハッシュ。語の区切りが違っても，同じ表記なら同じ値になる
    let surfaceHash: UInt64

    init(path: RegisteredPath, totalValue: PValue) {
        self.path = path
        self.totalValue = totalValue
        self.surfaceHash = path.surfaceHash
    }

    init(data: DicdataElement, registered: RegisteredNode?, totalValue: PValue, range: Lattice.LatticeRange, history: ConvertRequestOptions.PathHistory? = nil) {
        self.init(path: RegisteredPath(payload: RegisteredNodePayload(data: data, range: range), prev: registered, history: history), totalValue: totalValue)
    }

    /// 表記のハッシュの始めの値(FNV-1a)
    static let emptySurfaceHash: UInt64 = 0xcbf2_9ce4_8422_2325

    /// 表記のハッシュに，続く語の文字を順に混ぜる
    static func surfaceHash(_ previous: UInt64, appending word: String) -> UInt64 {
        var hash = previous
        for byte in word.utf8 {
            hash = (hash ^ UInt64(byte)) &* 0x0000_0100_0000_01b3
        }
        return hash
    }

    /// 始点からこのノードまでの表記の，終わりの文字
    var history: ConvertRequestOptions.PathHistory {
        self.path.history
    }

    /// このノードが保持する辞書データ
    var data: DicdataElement {
        _read {
            yield self.path.payload.data
        }
    }

    /// 1つ前のノードのデータ
    var prev: RegisteredNode? {
        _read {
            yield self.path.prev
        }
    }

    var candidateUTF8Count: UInt16 {
        self.path.candidateUTF8Count
    }

    var constraintMatchedUTF8Count: UInt16 {
        self.path.constraintMatchedUTF8Count
    }

    /// `composingText`の`input`で対応する範囲
    var range: Lattice.LatticeRange {
        self.path.payload.range
    }

    /// 始点ノードを生成する関数
    /// - Returns: 始点ノードのデータ
    static func BOSNode() -> RegisteredNode {
        RegisteredNode(data: DicdataElement.BOSData, registered: nil, totalValue: 0, range: .zero)
    }

    /// 入力中、確定した部分を考慮した始点ノードを生成する関数
    /// - Returns: 始点ノードのデータ
    static func fromLastCandidate(_ candidate: Candidate) -> RegisteredNode {
        RegisteredNode(
            data: DicdataElement(word: "", ruby: "", lcid: CIDData.BOS.cid, rcid: candidate.data.last?.rcid ?? CIDData.BOS.cid, mid: candidate.lastMid, value: 0),
            registered: nil,
            totalValue: 0,
            range: .zero,
            // 確定した部分の表記を，続きの経路の履歴にする(pathScorer に，確定した文字に続く並びとして渡る)
            history: ConvertRequestOptions.PathHistory().appending(candidate.text)
        )
    }
}

extension RegisteredNode {
    /// 再帰的にノードを遡り、`CandidateData`を構築する関数
    /// - Returns: 文節単位の区切り情報を持った変換候補データ
    func getCandidateData() -> CandidateData {
        // 再帰を避けて、prevを起点まで辿ってから前方向に一度だけ処理する
        // 1) チェーンを収集（BOSまで）しつつ、非空ワード数を数える
        var chain: [RegisteredNode] = []
        chain.reserveCapacity(8)
        var nonEmptyCount = 0
        var cursor: RegisteredNode? = self
        while let node = cursor {
            chain.append(node)
            if !node.data.word.isEmpty { nonEmptyCount += 1 }
            cursor = node.prev
        }
        // 逆順にして起点->現在の順番にする
        chain.reverse()

        // 3) ローカル配列で構築して最後にCandidateDataへ格納
        let head = chain[0]
        var clauses: [(clause: ClauseDataUnit, value: PValue)] = []
        clauses.reserveCapacity(nonEmptyCount + 1)
        var data: [DicdataElement] = []
        data.reserveCapacity(nonEmptyCount)
        var unit = ClauseDataUnit()
        unit.mid = head.data.mid
        unit.ranges = [head.range]
        clauses.append((clause: unit, value: .zero))
        var lastClause = unit
        var lastClauseIndex = 0

        // 4) 前方向に一度だけ処理
        for i in 1 ..< chain.count {
            let node = chain[i]
            // もとの実装と同じく、空語はスキップ
            if node.data.word.isEmpty {
                continue
            }

            let prevNode = chain[i - 1]
            if lastClause.text.isEmpty || !DicdataStore.isClause(prevNode.data.rcid, node.data.lcid) {
                // 文節継続（structなので配列へ書き戻す）
                lastClause.text.append(node.data.word)
                lastClause.ranges.append(node.range)
                if (lastClause.mid == 500 && node.data.mid != 500) || DicdataStore.includeMMValueCalculation(node.data) {
                    lastClause.mid = node.data.mid
                }
                data.append(node.data)
                lastClause.dataEndIndex = data.count - 1
                clauses[lastClauseIndex].clause = lastClause
                clauses[lastClauseIndex].value = node.totalValue
            } else {
                // 文節境界
                var newUnit = ClauseDataUnit()
                newUnit.text = node.data.word
                newUnit.ranges.append(node.range)
                if DicdataStore.includeMMValueCalculation(node.data) {
                    newUnit.mid = node.data.mid
                }
                lastClause.nextLcid = node.data.lcid
                clauses[lastClauseIndex].clause = lastClause
                data.append(node.data)
                newUnit.dataEndIndex = data.count - 1
                clauses.append((clause: newUnit, value: node.totalValue))
                lastClause = newUnit
                lastClauseIndex = clauses.count - 1
            }
        }
        return CandidateData(clauses: clauses, data: data)
    }
}
