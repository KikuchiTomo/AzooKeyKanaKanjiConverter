@testable import KanaKanjiConverterModule
import Algorithms
import XCTest

/// 上位の候補だけを組み立てる道筋が，すべての経路を候補にしてから重複を除いて選ぶのと同じ結果になることを確かめる
final class ResultPathsTests: XCTestCase {
    private let converter = Kana2Kanji(dicdataStore: DicdataStore(dictionaryURL: URL(fileURLWithPath: "")))

    private struct Generator: RandomNumberGenerator {
        var state: UInt64
        mutating func next() -> UInt64 {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return state ^ (state >> 31)
        }
    }

    /// 語の区切りと品詞と値を乱数で変えた経路。値は粗く刻み，同じ値の経路をたくさん作る
    private func paths(count: Int, words: [String], using generator: inout Generator) -> [RegisteredNode] {
        let classes = [CIDData.一般名詞.cid, CIDData.係助詞ハ.cid, CIDData.助動詞デス基本形.cid, 700, 900]
        var heads: [RegisteredNode] = [.BOSNode()]
        for step in 0 ..< 4 {
            heads = (0 ..< 40).map { _ in
                let data = DicdataElement(word: words.randomElement(using: &generator)!, ruby: "アイ", lcid: classes.randomElement(using: &generator)!,
                                          rcid: classes.randomElement(using: &generator)!, mid: [1, 2, 500].randomElement(using: &generator)!, value: -1)
                return RegisteredNode(data: data, registered: heads.randomElement(using: &generator)!,
                                      totalValue: PValue(Int.random(in: -8 ... 0, using: &generator)), range: .surface(from: step * 2, to: step * 2 + 2))
            }
        }
        return (0 ..< count).map { _ in
            let node = heads.randomElement(using: &generator)!
            return RegisteredNode(path: node.path, totalValue: PValue(Int.random(in: -8 ... 0, using: &generator)))
        }
    }

    private func unique(_ candidates: [Candidate]) -> [Candidate] {
        var result: [Candidate] = []
        for candidate in candidates where !candidate.text.isEmpty {
            if let index = result.firstIndex(where: { $0.text == candidate.text }) {
                if result[index].value < candidate.value || result[index].rubyCount < candidate.rubyCount {
                    result[index] = candidate
                }
            } else {
                result.append(candidate)
            }
        }
        return result
    }

    func testMatchesBuildingEveryCandidate() throws {
        var generator = Generator(state: 20_261_212)
        for limit in [2, 16, 64] {
            for count in [1, 7, 300] {
                let nodes = paths(count: count, words: ["亜", "阿", "は", "です", "蚊"], using: &generator)
                let result = try XCTUnwrap(ResultPaths(nodes, converter: converter))
                let all = nodes.map { $0.getCandidateData() }
                let expected = unique(all.map { converter.processClauseCandidate($0) }).min(count: limit, sortedBy: { $0.value > $1.value })
                XCTAssertEqual(result.topCandidates(limit: limit), expected)

                func firstClauses(_ data: [CandidateData]) -> [Candidate] {
                    unique(data.map { item in
                        let first = item.clauses[0]
                        return Candidate(text: first.clause.text, value: first.value, composingCount: .surfaceCount(0), lastMid: first.clause.mid,
                                         data: Array(item.data[0 ... max(0, first.clause.dataEndIndex)]))
                    })
                }
                for keepsRepeats in [true, false] { XCTAssertEqual(firstClauses(result.firstClauseData(keepsRepeats: keepsRepeats)), firstClauses(all)) }
            }
        }
    }

    /// 同じ表記に，値が大きく読みの短い候補と，値が小さく読みの長い候補があるとき，どちらが残るかは経路のくり返しで変わる
    func testRepeatedFirstClausesAreKept() throws {
        func clause(_ ruby: String, _ value: PValue) -> RegisteredNode {
            let data = DicdataElement(word: "亜", ruby: ruby, cid: CIDData.一般名詞.cid, mid: 1, value: value)
            return RegisteredNode(data: data, registered: .BOSNode(), totalValue: value, range: .surface(from: 0, to: ruby.count))
        }
        func path(_ first: RegisteredNode, _ ruby: String) -> RegisteredNode {
            let data = DicdataElement(word: "阿", ruby: ruby, cid: CIDData.一般名詞.cid, mid: 1, value: -1)
            return RegisteredNode(data: data, registered: first, totalValue: -5, range: .surface(from: 0, to: ruby.count))
        }
        let long = clause("アイウ", -3), short = clause("アイ", -2)
        let nodes = [path(long, "ア"), path(short, "アイ"), path(long, "ア")]
        let result = try XCTUnwrap(ResultPaths(nodes, converter: converter))
        func remaining(_ data: [CandidateData]) -> Int? {
            unique(data.map { Candidate(text: $0.clauses[0].clause.text, value: $0.clauses[0].value, composingCount: .surfaceCount(0), lastMid: 1, data: [$0.data[0]]) }).first?.rubyCount
        }
        XCTAssertEqual(remaining(nodes.map { $0.getCandidateData() }), 3)
        XCTAssertEqual(remaining(result.firstClauseData(keepsRepeats: true)), 3)
    }

    /// 文字列の比較では同じになる別の文字(互換漢字，合成用の濁点)を含む経路は，ハッシュで見分けない
    func testLeavesEquivalentCharactersToStringComparison() {
        var generator = Generator(state: 7)
        XCTAssertNil(ResultPaths(paths(count: 50, words: ["\u{FA19}"], using: &generator), converter: converter))
        XCTAssertNil(ResultPaths(paths(count: 50, words: ["か\u{3099}"], using: &generator), converter: converter))
        XCTAssertNil(ResultPaths([.BOSNode()], converter: converter))
    }
}
