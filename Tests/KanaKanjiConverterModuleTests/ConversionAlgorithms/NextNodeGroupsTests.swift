@testable import KanaKanjiConverterModule
import XCTest

/// 経路の一覧を共有しても，ノードごとに持っていたときと同じ一覧になることを確かめる
final class NextNodeGroupsTests: XCTestCase {
    private let converter = Kana2Kanji(dicdataStore: DicdataStore(dictionaryURL: URL(fileURLWithPath: "")))

    private func node(_ word: String, lcid: Int, value: PValue = -5, from start: Int = 1, to end: Int = 2) -> LatticeNode {
        LatticeNode(data: DicdataElement(word: word, ruby: "ア", lcid: lcid, rcid: lcid, mid: 1, value: value), range: .surface(from: start, to: end))
    }

    private func source(_ word: String, values: [PValue]) -> LatticeNode {
        let node = self.node(word, lcid: 1, from: 0, to: 1)
        node.prevs = values.map { _ in .BOSNode() }
        node.values = values
        return node
    }

    private func lattice(_ nodes: [LatticeNode]) -> Lattice {
        Lattice(inputCount: 2, surfaceCount: 2, rawNodes: [nodes])
    }

    private let index = LatticeDualIndexMap.DualIndex.bothIndex(inputIndex: 1, surfaceIndex: 1)

    func testSharesPathsPerClass() {
        let nodes = [node("亜", lcid: 5), node("阿", lcid: 5), node("ア", lcid: 7)]
        var groups = NextNodeGroups(lattice(nodes), dicdataStore: converter.dicdataStore)
        converter.updateNextNodes(with: source("蚊", values: [-3, -4]), nextNodes: groups.groups(at: index), nBest: 3)
        converter.updateNextNodes(with: source("科", values: [-3.5, -9]), nextNodes: groups.groups(at: index), nBest: 3)
        for node in nodes {
            XCTAssertEqual(node.prevs.map { $0.data.word }, ["蚊", "科", "蚊"])
            XCTAssertEqual(node.prevs.map(\.totalValue), node.prevs.map(\.totalValue).sorted(by: >))
        }
        XCTAssertTrue(nodes[0].registeredPrevs === nodes[1].registeredPrevs)
        XCTAssertFalse(nodes[0].registeredPrevs === nodes[2].registeredPrevs)
    }

    func testMergesSameSurfaceKeepingTheBetterPath() {
        let next = node("亜", lcid: 5)
        var groups = NextNodeGroups(lattice([next]), dicdataStore: converter.dicdataStore)
        converter.updateNextNodes(with: source("蚊", values: [-6]), nextNodes: groups.groups(at: index), nBest: 3, mergesSameSurface: true)
        let before = next.prevs.map(\.totalValue)
        converter.updateNextNodes(with: source("蚊", values: [-8]), nextNodes: groups.groups(at: index), nBest: 3, mergesSameSurface: true)
        XCTAssertEqual(next.prevs.map(\.totalValue), before)
        converter.updateNextNodes(with: source("蚊", values: [-2]), nextNodes: groups.groups(at: index), nBest: 3, mergesSameSurface: true)
        XCTAssertEqual(next.prevs.count, 1)
        XCTAssertGreaterThan(next.prevs[0].totalValue, before[0])
    }

    /// 前の探索で共有した一覧を，その一部のノードだけで使い続けても，残りのノードは変わらない
    func testSeparatesWhenOnlyPartOfTheNodesContinue() {
        let kept = node("亜", lcid: 5), left = node("阿", lcid: 5)
        var groups = NextNodeGroups(lattice([kept, left]), dicdataStore: converter.dicdataStore)
        converter.updateNextNodes(with: source("蚊", values: [-3]), nextNodes: groups.groups(at: index), nBest: 3)
        var later = NextNodeGroups(lattice([kept]), dicdataStore: converter.dicdataStore)
        converter.updateNextNodes(with: source("科", values: [-2]), nextNodes: later.groups(at: index), nBest: 3)
        XCTAssertEqual(kept.prevs.map { $0.data.word }, ["科", "蚊"])
        XCTAssertEqual(left.prevs.map { $0.data.word }, ["蚊"])
    }

    func testChangingOneNodeDoesNotAffectTheOthers() {
        let first = node("亜", lcid: 5), second = node("阿", lcid: 5)
        var groups = NextNodeGroups(lattice([first, second]), dicdataStore: converter.dicdataStore)
        converter.updateNextNodes(with: source("蚊", values: [-3]), nextNodes: groups.groups(at: index), nBest: 3)
        first.prevs.append(.BOSNode())
        XCTAssertEqual(first.prevs.count, 2)
        XCTAssertEqual(second.prevs.count, 1)
        XCTAssertEqual(first.registeredPrevs?.histories.count, 2)
    }
}
