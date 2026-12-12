import Foundation
import SwiftUtils

/// 読みの続き(ある位置から読みの終わりまで)ごとに、そこから始まる辞書の語を覚えておく入れ物。
///
/// 1か所だけ違う読みをたくさん変換すると、違うところより後ろから始まる語は、どの読みでも同じになる。
/// 辞書の状態(ユーザ辞書・学習)で引ける語が変わるときは使わない。
final class BestPathLookupCache {
    struct Key: Hashable {
        /// 位置から読みの終わりまでの文字
        var suffix: [Character]
        /// 位置の前の文字が数字か(数字の語を作るかどうかが変わる)
        var followsNumber: Bool
        /// 英単語の語を作るかどうかが変わる
        var keyboardLanguage: KeyboardLanguage
    }

    /// 覚えておく語の数の上限。超えたら全部を捨てる。0なら覚えない
    var maximumWordCount = 0 {
        didSet { self.removeAll() }
    }

    fileprivate private(set) var lookups: [Key: BestPathLookup] = [:]
    private var wordCount = 0

    fileprivate func store(_ lookup: BestPathLookup, for key: Key) {
        if self.wordCount >= self.maximumWordCount {
            self.removeAll()
        }
        self.lookups[key] = lookup
        self.wordCount += max(lookup.nodes.count, 1)
    }

    private func removeAll() {
        self.lookups = [:]
        self.wordCount = 0
    }
}

/// ある位置から始まる語
private final class BestPathLookup {
    /// 語と、経路の計算に使う値。lookupDicdata が返した順に並べ、計算で無視する語(shouldBeRemoved)は除く
    struct Node {
        var element: DicdataElement
        /// 読みの文字数
        var length: Int
        var value: PValue
        var lcid: Int
        var rcid: Int
        var includesMMValue: Bool
        /// distinctLcids の中の位置
        var lcidIndex: Int
    }

    let nodes: [Node]
    /// 語の左の品詞を、重なりを除いて並べたもの。前の語とのつながりの点は、左の品詞だけで決まる
    let distinctLcids: [Int]

    init(nodes: [Node], distinctLcids: [Int]) {
        self.nodes = nodes
        self.distinctLcids = distinctLcids
    }
}

/// 読みの全体を変換した、いちばん点の高い候補
struct BestPathResult {
    /// 候補の点。`requestCandidates` の候補の value と同じ値
    var value: PValue
    /// 候補の語の並び。同じ点の候補がほかにもあって、どれを1番目にするかがここでは決まらないときは nil
    var data: [DicdataElement]?
}

extension Kana2Kanji {
    /// 読みの全体を変換したときの、いちばん点の高い候補の点と語の並びだけを求める。
    ///
    /// `kana2lattice_all` を N_best = 1 で動かし、`processClauseCandidate` で候補にしたときの最大の点と、まったく同じ値を返す。
    /// 足し算の順番と、同じ点の経路のどちらを残すか(先に見つけた方)もそろえてある。格子のノードと候補の文字列を作らないぶん速い。
    /// この方法で求められない入力(ローマ字入力、ユーザショートカットに当たる読みなど)は nil。
    func bestPath(
        _ inputData: ComposingText,
        lookupCache: BestPathLookupCache,
        dicdataStoreState: DicdataStoreState
    ) -> BestPathResult? {
        guard inputData.hasIdentityInputSurfaceIndexMapping, !inputData.convertTarget.isEmpty else {
            return nil
        }
        let reading = Array(inputData.convertTarget)
        guard self.dicdataStore.getPerfectMatchedUserShortcutsDicdata(ruby: inputData.convertTarget.toKatakana(), state: dicdataStoreState).isEmpty else {
            return nil
        }
        var lookups: [BestPathLookup] = []
        lookups.reserveCapacity(reading.count)
        for index in reading.indices {
            guard let lookup = self.bestPathLookup(inputData, reading: reading, index: index, cache: lookupCache, dicdataStoreState: dicdataStoreState) else {
                return nil
            }
            lookups.append(lookup)
        }

        /// 経路の途中の語
        struct Step {
            var start: Int
            var node: Int
            /// 1つ前の語(steps の添字)。先頭の語なら -1
            var previous: Int
            /// 先頭からこの語までの点(次の語とのつながりの点を含まない)
            var value: PValue
        }
        var steps: [Step] = []
        /// 位置ごとの、そこで終わる語(steps の添字)。見つけた順に並べる
        var endings: [[Int]] = Array(repeating: [], count: reading.count + 1)
        for start in reading.indices {
            let lookup = lookups[start]
            // 前の語とのつながりは左の品詞ごとに1回だけ計算する。点が同じなら、先に見つけた経路を残す
            var best: [(previous: Int, value: PValue)?] = Array(repeating: nil, count: lookup.distinctLcids.count)
            if start > 0 {
                for ending in endings[start] {
                    let step = steps[ending]
                    let ccLatter = self.dicdataStore.getCCLatter(lookups[step.start].nodes[step.node].rcid)
                    for (index, lcid) in lookup.distinctLcids.enumerated() {
                        let value: PValue = ccLatter.get(lcid) + step.value
                        if let current = best[index], current.value >= value {
                            continue
                        }
                        best[index] = (ending, value)
                    }
                }
            }
            for (index, node) in lookup.nodes.enumerated() {
                let value: PValue
                let previous: Int
                if start == 0 {
                    value = 0 + node.value + self.dicdataStore.getCCValue(CIDData.BOS.cid, node.lcid)
                    previous = -1
                } else if let reached = best[node.lcidIndex] {
                    value = reached.value + node.value
                    previous = reached.previous
                } else {
                    continue
                }
                endings[start + node.length].append(steps.count)
                steps.append(Step(start: start, node: index, previous: previous, value: value))
            }
        }

        // 読みの終わりに着いた経路ごとに、文節の意味のつながりの点を足す(getCandidateData と processClauseCandidate と同じ計算)
        var bestValue: PValue?
        var bestEnding = 0
        var bestCount = 0
        var chain: [Int] = []
        for ending in endings[reading.count] {
            chain.removeAll(keepingCapacity: true)
            var cursor = ending
            while cursor >= 0 {
                chain.append(cursor)
                cursor = steps[cursor].previous
            }
            var mmValue: PValue = .zero
            var lastMid = MIDData.EOS.mid
            var clauseMid = MIDData.BOS.mid
            var previousRcid = CIDData.BOS.cid
            for (order, index) in chain.reversed().enumerated() {
                let step = steps[index]
                let node = lookups[step.start].nodes[step.node]
                if order == 0 || !DicdataStore.isClause(previousRcid, node.lcid) {
                    if (clauseMid == 500 && node.element.mid != 500) || node.includesMMValue {
                        clauseMid = node.element.mid
                    }
                } else {
                    mmValue += self.dicdataStore.getMMValue(lastMid, clauseMid)
                    lastMid = clauseMid
                    clauseMid = node.includesMMValue ? node.element.mid : MIDData.EOS.mid
                }
                previousRcid = node.rcid
            }
            mmValue += self.dicdataStore.getMMValue(lastMid, clauseMid)
            let value = steps[ending].value + mmValue
            if let current = bestValue, current >= value {
                if current == value {
                    bestCount += 1
                }
                continue
            }
            bestValue = value
            bestEnding = ending
            bestCount = 1
        }
        guard let bestValue else {
            return nil
        }
        guard bestCount == 1 else {
            return BestPathResult(value: bestValue, data: nil)
        }
        var data: [DicdataElement] = []
        var cursor = bestEnding
        while cursor >= 0 {
            data.append(lookups[steps[cursor].start].nodes[steps[cursor].node].element)
            cursor = steps[cursor].previous
        }
        return BestPathResult(value: bestValue, data: data.reversed())
    }

    private func bestPathLookup(
        _ inputData: ComposingText,
        reading: [Character],
        index: Int,
        cache: BestPathLookupCache,
        dicdataStoreState: DicdataStoreState
    ) -> BestPathLookup? {
        let usesCache = cache.maximumWordCount > 0 && dicdataStoreState.canShareStaticConversionResults()
        let key = BestPathLookupCache.Key(
            suffix: usesCache ? Array(reading[index...]) : [],
            followsNumber: index > 0 && reading[index - 1].isNumber,
            keyboardLanguage: dicdataStoreState.keyboardLanguage
        )
        if usesCache, let lookup = cache.lookups[key] {
            return lookup
        }
        let latticeNodes = self.dicdataStore.lookupDicdata(
            composingText: inputData,
            inputRange: (index, nil),
            surfaceRange: (index, nil),
            needTypoCorrection: false,
            state: dicdataStoreState
        )
        var nodes: [BestPathLookup.Node] = []
        nodes.reserveCapacity(latticeNodes.count)
        var distinctLcids: [Int] = []
        var lcidIndices: [Int: Int] = [:]
        for latticeNode in latticeNodes {
            let element = latticeNode.data
            // 読みの長さが範囲と違う語や、表記が空の語があると、候補の重なりの除き方が変わるので、この方法では求めない
            guard case .surface(let endIndex) = latticeNode.range.endIndex, element.ruby.count == endIndex - index, !element.word.isEmpty else {
                return nil
            }
            if self.dicdataStore.shouldBeRemoved(data: element) {
                continue
            }
            let lcidIndex: Int
            if let known = lcidIndices[element.lcid] {
                lcidIndex = known
            } else {
                lcidIndex = distinctLcids.count
                lcidIndices[element.lcid] = lcidIndex
                distinctLcids.append(element.lcid)
            }
            nodes.append(.init(
                element: element,
                length: endIndex - index,
                value: element.value(),
                lcid: element.lcid,
                rcid: element.rcid,
                includesMMValue: DicdataStore.includeMMValueCalculation(element),
                lcidIndex: lcidIndex
            ))
        }
        let lookup = BestPathLookup(nodes: nodes, distinctLcids: distinctLcids)
        if usesCache {
            cache.store(lookup, for: key)
        }
        return lookup
    }
}
