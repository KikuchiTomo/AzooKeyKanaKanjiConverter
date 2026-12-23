import Foundation

/// 文節のまとまりと意味の連接の値を，経路を1語ずつ伸ばしながら求めたもの。
/// `RegisteredNode.getCandidateData()`と`Kana2Kanji.processClauseCandidate(_:)`が経路ごとに始めから数える値と同じになる。
/// 途中までの経路は多くの候補が共有するので，`RegisteredPath`ごとに1回だけ求めて覚えておく。
struct PathSummary {
    /// 閉じた文節までの意味の連接の値の合計と，最後に閉じた文節のmid
    var closedConnection: PValue = .zero
    var closedMid: Int = MIDData.EOS.mid
    /// まだ閉じていない文節のmid
    var currentMid: Int
    /// 1語も足していないか
    var isEmpty = true
    /// 読みの文字数
    var rubyCount = 0
    /// 表記のハッシュが同じことを，文字列が同じことの代わりに使えるか(空の語や，別の文字と同じとみなされる文字を含まない)
    var isComparableByHash = true
    /// 最初の文節の最後のノード。最初の文節がまだ続いていれば nil
    var firstClauseEnd: RegisteredNode?
}

extension RegisteredNodePayload {
    /// 見た目の違う別の文字と同じとみなされることが無い文字(文字列の比較では，互換漢字や合成用の濁点が別の書き方と同じになる)
    static func isPlain(_ scalar: Unicode.Scalar) -> Bool {
        switch scalar.value {
        case 0x3000...0x3098, 0x309B...0x30FF, 0x3400...0x9FFF, 0x20...0x7E, 0xFF00...0xFFEF, 0x2010...0x2027, 0x2030...0x205E, 0x2190...0x2327:
            true
        default:
            false
        }
    }
}

extension RegisteredPath {
    func summary(_ dicdataStore: DicdataStore) -> PathSummary {
        if let cachedSummary {
            return cachedSummary
        }
        let data = self.payload.data
        let summary: PathSummary
        if let prev = self.prev {
            var result = prev.path.summary(dicdataStore)
            if data.word.isEmpty || !self.payload.isPlainWord {
                result.isComparableByHash = false
            }
            if result.isEmpty || !DicdataStore.isClause(prev.data.rcid, data.lcid) {
                if (result.currentMid == 500 && data.mid != 500) || DicdataStore.includeMMValueCalculation(data) {
                    result.currentMid = data.mid
                }
            } else {
                result.closedConnection += dicdataStore.getMMValue(result.closedMid, result.currentMid)
                result.closedMid = result.currentMid
                result.currentMid = DicdataStore.includeMMValueCalculation(data) ? data.mid : MIDData.EOS.mid
                if result.firstClauseEnd == nil {
                    result.firstClauseEnd = prev
                }
            }
            result.isEmpty = false
            result.rubyCount += self.payload.rubyCount
            summary = result
        } else {
            summary = PathSummary(currentMid: data.mid)
        }
        self.cachedSummary = summary
        return summary
    }
}

/// 文末に届いた経路から，文全体の上位の候補と最初の文節の候補を作る。
/// 経路は1000〜2000本になることがあるので，文字列を組み立てるのは残すものだけにする。
/// すべての経路を候補にしてから重複を除いて上位を選んだときと，同じ候補が同じ順で並ぶ。
struct ResultPaths {
    private let nodes: [RegisteredNode]
    private let summaries: [PathSummary]
    private let converter: Kana2Kanji

    /// 表記のハッシュだけで重複を見分けられないとき，読みの長さが揃っていないときは nil(すべての経路を候補にする)
    init?(_ nodes: [RegisteredNode], converter: Kana2Kanji) {
        let summaries = nodes.map { $0.path.summary(converter.dicdataStore) }
        guard let first = summaries.first, summaries.allSatisfy({ $0.isComparableByHash && !$0.isEmpty && $0.rubyCount == first.rubyCount }) else {
            return nil
        }
        self.nodes = nodes
        self.summaries = summaries
        self.converter = converter
    }

    /// 表記の重複を除いた，値の大きい順の候補(limit 件まで)。同じ値なら，その表記が先に出てきた順
    func topCandidates(limit: Int) -> [Candidate] {
        let values = zip(self.nodes, self.summaries).map { node, summary in
            node.totalValue + (summary.closedConnection + self.converter.dicdataStore.getMMValue(summary.closedMid, summary.currentMid))
        }
        let order = values.indices.sorted { values[$0] == values[$1] ? $0 < $1 : values[$0] > values[$1] }
        var seen: Set<UInt64> = []
        var chosen: [Int] = []
        var hasTie = false
        for index in order {
            // 最後の値と同じ値のものは，どちらを残すかを後で決めるので先まで見る
            if chosen.count >= limit, let last = chosen.last, values[last] > values[index] {
                break
            }
            guard seen.insert(self.nodes[index].surfaceHash).inserted else {
                continue
            }
            if let last = chosen.last, values[last] == values[index] {
                hasTie = true
            }
            chosen.append(index)
        }
        if hasTie {
            var firstIndex: [UInt64: Int] = [:]
            for (index, node) in self.nodes.enumerated() where seen.contains(node.surfaceHash) && firstIndex[node.surfaceHash] == nil {
                firstIndex[node.surfaceHash] = index
            }
            let positions = chosen.map { firstIndex[self.nodes[$0].surfaceHash] ?? $0 }
            chosen = zip(chosen, positions).sorted {
                values[$0.0] == values[$1.0] ? $0.1 < $1.1 : values[$0.0] > values[$1.0]
            }.map(\.0)
        }
        return chosen.prefix(limit).map { self.converter.processClauseCandidate(self.nodes[$0].getCandidateData()) }
    }

    /// 最初の文節の候補(出てきた順)。同じ経路が同じ値で続くものは，1回だけ組み立てる。
    /// - Parameter keepsRepeats: 2回目からも並びに残すか(中身は共有する)。重複を除くときの選び方は，値が大きいか読みが長いほうに替えるので，
    ///   同じ表記に，値が大きく読みの短い候補と，値が小さく読みの長い候補があると，くり返しの有無でどちらが残るかが変わる。
    ///   すべての経路を候補にしたときと同じ結果にするなら true
    func firstClauseData(keepsRepeats: Bool) -> [CandidateData] {
        struct Key: Hashable {
            var path: ObjectIdentifier
            var value: PValue
        }
        var built: [Key: CandidateData] = [:]
        var result: [CandidateData] = []
        for (node, summary) in zip(self.nodes, self.summaries) {
            let end = summary.firstClauseEnd ?? node
            let key = Key(path: ObjectIdentifier(end.path), value: end.totalValue)
            if let data = built[key] {
                if keepsRepeats { result.append(data) }
            } else {
                let data = end.getCandidateData()
                built[key] = data
                result.append(data)
            }
        }
        return result
    }
}
